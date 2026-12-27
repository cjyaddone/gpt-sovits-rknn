"""Run S1 and the offline V5 Turbo PCM pipeline on RK3588 with per-request timings."""

import argparse
import ctypes
import json
import resource
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from v5turbo_reference import (
    FRAMES, SAMPLE_RATE, SOVITS_RATE, V5_TEMPERATURE, conditioning, load_s1, load_sovits,
    mel_spectrogram_torch, phonemes, read_reference, resample, spectrogram_torch, write_wav,
)
from AR.models import t2s_model
from transformers import HubertModel

TEXTS = {
    "short": "ここから始めましょう。",
    "long": "準備ができたら、窓を開けて、外の空気を吸いましょう。",
}
PREFILL_TIMINGS = ("submit_ms", "run_ms", "readback_ms", "kv_cast_pack_ms", "kv_sync_ms", "release_ms")


def elapsed_ms(start):
    return (perf_counter() - start) * 1000


def check(status, stage):
    if status:
        raise RuntimeError(f"{stage} failed with RKNN status {status}")


def pointer(array):
    assert array.dtype == np.float32 and array.flags.c_contiguous
    return ctypes.c_void_p(array.ctypes.data)


class NativeS1:
    def __init__(self, directory, case, prefix):
        self.lib = ctypes.CDLL(str(directory.resolve() / "libs1-native.so"))
        void = ctypes.c_void_p
        self.lib.s1_native_open.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t)
        self.lib.s1_native_open.restype = void
        self.lib.s1_native_close.argtypes = (void,)
        self.lib.s1_native_close.restype = None
        self.lib.s1_native_prefill.argtypes = (void, void, void, ctypes.POINTER(ctypes.c_double))
        self.lib.s1_native_step.argtypes = (void, void, void)
        self.prefix = prefix
        self.ctx = self.lib.s1_native_open(bytes(directory / f"{case}-prefill.rknn"),
                                          bytes(directory / f"{case}-decode.rknn"), prefix)
        if not self.ctx:
            raise RuntimeError(f"Cannot open prefill and decode for {case} with {prefix} positions")
        self.hidden = np.empty((1, 1, 512), dtype=np.float32)
        self.prefill = {}

    def process_prompt(self, embedded, _mask, _padding):
        if embedded.shape != (1, self.prefix, 512):
            raise ValueError("Input does not match the compiled prefill")
        source = embedded.contiguous().numpy()
        stages = (ctypes.c_double * len(PREFILL_TIMINGS))()
        check(self.lib.s1_native_prefill(self.ctx, pointer(source),
                                        pointer(self.hidden), stages), "S1 prefill")
        self.prefill = dict(zip(PREFILL_TIMINGS, stages))
        return torch.from_numpy(self.hidden), [], []

    def decode_next_token(self, embedding, keys, values):
        source = embedding.contiguous().numpy()
        check(self.lib.s1_native_step(self.ctx, pointer(source),
                                     pointer(self.hidden)), "S1 decode")
        return torch.from_numpy(self.hidden), keys, values

    def close(self):
        self.lib.s1_native_close(self.ctx)


class TimedTransformer:
    def __init__(self, engine):
        self.engine = engine
        self.decode = []
        self.prefill_ms = None

    def process_prompt(self, *args):
        start = perf_counter()
        result = self.engine.process_prompt(*args)
        self.prefill_ms = elapsed_ms(start)
        return result

    def decode_next_token(self, *args):
        start = perf_counter()
        result = self.engine.decode_next_token(*args)
        self.decode.append(elapsed_ms(start))
        return result


class StudentS1:
    def __init__(self, args):
        from v5turbo_s1_student_run import loaded_student

        self.model = loaded_student(args.student_checkpoint, torch.device("cpu"))
        self.steps = 1 if self.model.mode == "onepass" else args.student_rounds
        self.decoder = None
        if args.student_rknn:
            from v5turbo_s1_student_rknn import RKNNDecoder

            self.decoder = RKNNDecoder(
                args.student_library, args.student_rknn, self.model, args.student_frames, args.student_text_frames)

    def run(self, phones, ref_codes):
        start = perf_counter()
        codes, lengths = self.model.generate(phones, ref_codes.reshape(1, -1), self.steps, decoder=self.decoder)
        count = int(lengths[0])
        target = codes[:, :count].unsqueeze(0)
        return target, {"s1_ms": elapsed_ms(start), "student_mode": self.model.mode,
                        "student_rounds": self.steps, "student_decoder": "rknn" if self.decoder else "cpu",
                        "stop_reason": "predicted_length", "token_count": count, "tokens": target.flatten().tolist()}

    def close(self):
        if self.decoder is not None:
            self.decoder.close()


class Acoustics:
    def __init__(self, directory, frames=FRAMES, steps=4, library=None, model=None):
        self.directory = directory
        self.frames = frames
        self.steps = steps
        self.lib = ctypes.CDLL(str((library or directory / "libv5-acoustic.so").resolve()))
        context, void, uint = ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32
        self.lib.v5_acoustic_open.argtypes = (ctypes.c_char_p, ctypes.POINTER(context))
        self.lib.v5_acoustic_close.argtypes = (context,)
        self.lib.v5_dit_sample.argtypes = (context, void, void, void, uint, void)
        if steps in (1, 2):
            self.lib.v5_dit_sample_steps.argtypes = (context, void, void, void, uint, uint, void, void)
        self.lib.v5_vocoder_run.argtypes = (context, void, uint, void)
        self.dit = self.open(model or directory / "dit.rknn")
        self.vocoders = {}

    def open(self, path):
        context = ctypes.c_uint64()
        check(self.lib.v5_acoustic_open(bytes(path), ctypes.byref(context)), f"open {path.name}")
        return context

    def prepare(self, frames):
        if frames not in self.vocoders:
            self.vocoders[frames] = self.open(self.directory / "models" / f"vocoder-{frames}.rknn")

    def run(self, condition, times, reference, seed):
        start = perf_counter()
        x = np.random.default_rng(seed).standard_normal((1, 100, FRAMES), dtype=np.float32)
        if self.frames != FRAMES:
            # Keep target noise identical to the 512-frame run for the same seed.
            x = np.ascontiguousarray(x[..., -self.frames:])
        x *= V5_TEMPERATURE
        x[..., :reference] = 0
        frames = self.frames - reference
        mel = np.empty((1, 100, frames), dtype=np.float32)
        pcm = np.empty(frames * 480, dtype=np.float32)
        if self.steps == 2:
            times = np.ascontiguousarray(times[::2])
        stages = {"acoustic_buffer_and_noise_ms": elapsed_ms(start)}
        start = perf_counter()
        inputs = (self.dit, pointer(x), pointer(condition), pointer(times), reference)
        if self.steps == 2:
            check(self.lib.v5_dit_sample_steps(*inputs, self.steps, pointer(mel), None), "DiT")
        else:
            check(self.lib.v5_dit_sample(*inputs, pointer(mel)), "DiT")
        stages["dit_ms"] = elapsed_ms(start)
        start = perf_counter()
        mel += 1
        mel *= 7
        mel -= 12
        check(self.lib.v5_vocoder_run(self.vocoders[frames], pointer(mel), frames, pointer(pcm)), "vocoder")
        stages["de_normalize_and_vocoder_ms"] = elapsed_ms(start)
        return pcm, stages

    def close_model(self, context):
        check(self.lib.v5_acoustic_close(context), "close acoustic context")

    def close(self):
        for handle in (self.dit, *self.vocoders.values()):
            self.close_model(handle)


def load_reference_encoder(weights):
    return HubertModel.from_pretrained(weights / "chinese-hubert-base", local_files_only=True,
                                       dtype=torch.float32).eval()


def encode_reference(model, hubert, wav, transcript, ref_phones=None):
    if ref_phones is None:
        ref_phones = phonemes(transcript)
    pcm, rate = read_reference(wav)
    speech = resample(pcm, rate, 16000)
    audio = resample(pcm, rate, SOVITS_RATE).unsqueeze(0)
    speech = torch.cat([speech, speech.new_zeros(int(SOVITS_RATE * 0.3))])
    features = hubert(speech.unsqueeze(0)).last_hidden_state.transpose(1, 2)
    ref_codes = model.extract_latent(features)
    del features
    spec = spectrogram_torch(audio, 2048, SOVITS_RATE, 640, 2048)
    mel = mel_spectrogram_torch(audio, 1280, 100, SOVITS_RATE, 320, 1280, 0, None)
    mel = (mel + 12) / 14 * 2 - 1
    ref_feature, speaker = model.decode_encp(ref_codes, ref_phones, spec)
    return ref_phones, ref_codes, (ref_feature, mel, spec, speaker)


def reference_audio(args, model):
    return encode_reference(model, load_reference_encoder(args.weights), args.reference_wav,
                            args.reference_text.read_text(encoding="utf-8"))


def sample_request(s1, decoder, maximum, phones, ref_codes, seed, request_start):
    original = s1.t2s_transformer
    profiler = TimedTransformer(decoder)
    sample = t2s_model.sample
    draws = []

    def sample_step(logits, *args, **kwargs):
        result = sample(logits, *args, **kwargs)
        draws.append((elapsed_ms(request_start), result[0][0, 0].item(), logits[0].argmax().item()))
        return result

    torch.manual_seed(seed)
    start = perf_counter()
    s1.t2s_transformer = profiler
    try:
        with patch.object(t2s_model, "sample", sample_step):
            generated, count = s1.infer_panel(
                phones, torch.tensor([phones.shape[1]]), ref_codes[0], torch.zeros((1, 1024, phones.shape[1])),
                top_k=15, top_p=1, temperature=1, early_stop_num=maximum,
            )
    finally:
        s1.t2s_transformer = original
    s1_ms = elapsed_ms(start)
    if not 0 < count <= generated.shape[-1] - ref_codes.shape[-1]:
        raise RuntimeError(f"Invalid target token count {count}")
    tokens = generated[:, -count:].unsqueeze(0)
    _, last_sample, last_argmax = draws[-1]
    return tokens, {
        "s1_ms": s1_ms, "prefill_ms": profiler.prefill_ms, "ttft_ms": draws[0][0],
        "decode_p50_ms": float(np.median(profiler.decode)) if profiler.decode else None,
        "decode_total_ms": sum(profiler.decode), "decode_steps": len(profiler.decode),
        "eos": s1.EOS in (last_sample, last_argmax),
        "last_sample": last_sample, "last_argmax": last_argmax,
        "token_count": count, "tokens": tokens.flatten().tolist(),
        "handoff": dict(decoder.prefill) if isinstance(decoder, NativeS1) else None,
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    setup_start = perf_counter()
    if args.backend != "student":
        s1, maximum = load_s1(args.weights / "s1v3.ckpt")
    if args.s1_only:
        with np.load(args.fixture, allow_pickle=False) as data:
            ref_phones = torch.from_numpy(data["reference_phones"])
            ref_codes = torch.from_numpy(data["reference_tokens"])
            expected_target_phones = torch.from_numpy(data["target_phones"])
        acoustic = None
    else:
        model = load_sovits(args.weights, torch.device("cpu"), torch.float32)
        ref_phones, ref_codes, reference = reference_audio(args, model)
        acoustic = Acoustics(args.models, args.dit_frames, args.dit_steps, args.acoustic_library, args.dit_model)
        for frames in args.preload_frames:
            acoustic.prepare(frames)
    check_phones = phonemes(TEXTS[args.case])
    if args.s1_only and not torch.equal(check_phones, expected_target_phones):
        raise ValueError("Target phones do not match the prefill fixture")
    if not args.s1_only and args.backend == "npu":
        with np.load(args.fixture, allow_pickle=False) as data:
            for name, actual in (("reference_phones", ref_phones), ("reference_tokens", ref_codes),
                                 ("target_phones", check_phones)):
                if not np.array_equal(data[name], actual.numpy()):
                    raise ValueError(f"Live request differs from the compiled prefill fixture at {name}")
    prefix = ref_codes.numel() + ref_phones.numel() + check_phones.numel()
    if args.backend == "student":
        decoder = StudentS1(args)
    else:
        decoder = NativeS1(args.models, args.case, prefix) if args.backend == "npu" else s1.t2s_transformer
    setup_ms = elapsed_ms(setup_start)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for trial in range(args.repeats + args.warmups):
            for seed in args.seeds:
                start = perf_counter()
                target_phones = phonemes(TEXTS[args.case])
                if isinstance(decoder, StudentS1):
                    tokens, report = decoder.run(target_phones, ref_codes)
                else:
                    phones = torch.cat([ref_phones, target_phones], dim=-1)
                    tokens, report = sample_request(s1, decoder, maximum, phones, ref_codes, seed, start)
                    report["prefix_positions"] = prefix
                if acoustic is not None:
                    cond_start = perf_counter()
                    _, _, _, cache, times, ref_frames = conditioning(
                        model, tokens, target_phones, *reference, frames=acoustic.frames)
                    frame_count = acoustic.frames - ref_frames
                    report.update(dit_frames=acoustic.frames, dit_steps=acoustic.steps, acoustic_reference_frames=ref_frames)
                    report["acoustic_condition_ms"] = elapsed_ms(cond_start)
                    if frame_count not in acoustic.vocoders:
                        raise RuntimeError(f"Vocoder for {frame_count} frames is not preloaded")
                    waveform, stages = acoustic.run(cache["condition"].numpy(), times.numpy(), ref_frames, seed)
                    report["first_pcm_ms"] = elapsed_ms(start)
                    report["duration_s"] = waveform.size / SAMPLE_RATE
                    report["rtf"] = report["first_pcm_ms"] / (1000 * report["duration_s"])
                    report.update(stages)
                    if trial == args.warmups:
                        write_wav(args.output / f"seed-{seed}.wav", waveform)
                else:
                    report["request_ms"] = elapsed_ms(start)
                report.update(seed=seed, trial=trial, warmup=trial < args.warmups,
                              process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                results.append(report)
                print(json.dumps(report), flush=True)
    finally:
        (args.output / "report.json").write_text(json.dumps(
            {"case": args.case, "text": TEXTS[args.case], "backend": args.backend,
             "setup_ms": setup_ms, "requests": results}, ensure_ascii=False, indent=2) + "\n")
        if acoustic is not None:
            acoustic.close()
        if isinstance(decoder, (NativeS1, StudentS1)):
            decoder.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "npu", "student"), required=True)
    p.add_argument("--case", choices=TEXTS, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-wav", type=Path)
    p.add_argument("--reference-text", type=Path)
    p.add_argument("--s1-only", action="store_true")
    p.add_argument("--fixture", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[875, 876])
    p.add_argument("--warmups", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--preload-frames", type=int, nargs="*", default=[])
    p.add_argument("--dit-frames", type=int, choices=(256, 384, 512), default=FRAMES)
    p.add_argument("--dit-steps", type=int, choices=(2, 4), default=4)
    p.add_argument("--dit-model", type=Path)
    p.add_argument("--acoustic-library", type=Path)
    p.add_argument("--student-checkpoint", type=Path)
    p.add_argument("--student-rounds", type=int, default=4)
    p.add_argument("--student-rknn", type=Path)
    p.add_argument("--student-library", type=Path)
    p.add_argument("--student-frames", type=int, choices=(64, 128), default=128)
    p.add_argument("--student-text-frames", type=int, choices=(64, 128), default=64)
    args = p.parse_args()
    if (args.s1_only or args.backend == "npu") and not args.fixture:
        p.error("S1 probes and compiled NPU prefill require --fixture")
    if (args.backend == "student") != bool(args.student_checkpoint):
        p.error("Use --student-checkpoint with --backend student")
    if bool(args.student_rknn) != bool(args.student_library) or (args.student_rknn and args.backend != "student"):
        p.error("Use matching --student-rknn and --student-library with --backend student")
    if args.student_rounds < 1:
        p.error("Student rounds must be positive")
    if not args.s1_only and (not args.reference_wav or not args.reference_text or not args.preload_frames):
        p.error("Choose a reference WAV, transcript, and preloaded vocoder frame counts")
    if not args.s1_only and args.dit_frames != FRAMES and (not args.dit_model or not args.acoustic_library):
        p.error("A smaller DiT bucket requires matching --dit-model and --acoustic-library")
    if not args.s1_only and args.dit_steps == 2 and not args.acoustic_library:
        p.error("Two steps require a library with v5_dit_sample_steps")
    if args.warmups < 0 or args.repeats < 1:
        p.error("Invalid run count")
    run(args)


if __name__ == "__main__":
    main()
