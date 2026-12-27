"""Time one long sentence with the regulated Masked S1 on CUDA and RK3588S."""

import argparse
import ctypes
import gc
import hashlib
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from v5turbo_baseline import load_sovits, load_vocoder, vocoder_input
from v5turbo_integrated import Acoustics, check, encode_reference, load_reference_encoder, pointer
from v5turbo_reference import SAMPLE_RATE, V5_TEMPERATURE, phonemes, write_wav
from v5turbo_s1_student import PHONE_PAD
from v5turbo_s1_student_rknn import RKNNDecoder
from v5turbo_s1_student_run import loaded_student


DIT_FRAMES = 512
TARGET_CAP = 408
VOCODER_FRAMES = 408
VOCODER_OVERLAP = 48
ROLLING_FRAMES = 32
HOP = 480
S1_ROUNDS = 4
DIT_STEPS = 2


def split_at_s1_commas(clauses):
    return [part for text in clauses for part in re.findall(r"[、，]*[^、，]+[、，]*|[、，]+", text)]


def s1_phrase_texts(clauses, split_punctuation, preserve_punctuation=False):
    segments = split_at_s1_commas(clauses) if split_punctuation else clauses
    trailing = "、，" if split_punctuation else "、"
    phrases = [segment.strip() if preserve_punctuation else segment.rstrip(trailing).strip() for segment in segments]
    if any(not phrase.strip(trailing).strip() for phrase in phrases):
        raise ValueError("Each S1 segment must contain text")
    return phrases


def vocoder_windows(frames, overlap=VOCODER_OVERLAP):
    if frames < 1:
        raise ValueError("Vocoder requires at least one target frame")
    if not 0 <= overlap < VOCODER_FRAMES:
        raise ValueError("Vocoder overlap must be smaller than its input window")
    if frames <= VOCODER_FRAMES:
        return [(0, 0, frames)]
    extra = frames - VOCODER_FRAMES
    stride = VOCODER_FRAMES - overlap
    gaps = (extra + stride - 1) // stride
    starts = [round(i * extra / gaps) for i in range(gaps + 1)] if gaps else [0]
    cuts = [0, *((a + VOCODER_FRAMES + b) // 2 for a, b in zip(starts, starts[1:])), frames]
    return list(zip(starts, cuts[:-1], cuts[1:]))


def mixed_vocoder_windows(frames, buckets, overlap):
    """Choose the least processed frames with a fixed per-window cost and valid seams."""
    if frames < 1 or not buckets or any(len_ <= overlap for len_ in buckets) or overlap < 0:
        raise ValueError("Invalid vocoder buckets or overlap")
    # Coverage before alignment is sum(width - overlap) + overlap.
    limit = max(1, frames - overlap)
    dispatch_cost_frames = 24
    best = {0: (0, ())}
    for coverage in range(limit):
        if coverage not in best:
            continue
        cost, shape = best[coverage]
        for width in buckets:
            reach = coverage + width - overlap
            candidate = (cost + width + dispatch_cost_frames, (*shape, width))
            if reach not in best or candidate < best[reach]:
                best[reach] = candidate
    _, widths = min(value for reach, value in best.items() if reach >= limit)
    widths = sorted(widths, reverse=True)
    if len(widths) == 1:
        return [(0, 0, frames, widths[0])]
    natural = sum(width - overlap for width in widths[:-1])
    starts = [0]
    for width in widths[:-1]:
        starts.append(starts[-1] + width - overlap)
    starts = [round(start * (frames - widths[-1]) / natural) for start in starts]
    cuts = [0, *((start + width + next_start) // 2
                  for start, width, next_start in zip(starts, widths, starts[1:])), frames]
    return list(zip(starts, cuts[:-1], cuts[1:], widths))


class Pipeline:
    def __init__(self, args):
        self.device = torch.device("cuda" if args.backend == "cuda" else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = load_sovits(args.weights, torch.device("cpu"), torch.float32, rknn=args.backend == "rk3588")
        self.reference_encoder = load_reference_encoder(args.speech_weights or args.weights)
        self.reference_wavenet = self.model.wns1 if getattr(args, "dynamic_references", False) else None
        self.allow_reference_padding = False
        self.reference_phones = getattr(args, "reference_phones", None)
        sources = {None: (args.reference_wav, args.reference_text), **getattr(args, "extra_references", {})}
        self._references = {name: self.prepare_reference(wav, text.read_text(encoding="utf-8"))
                            for name, (wav, text) in sources.items()}
        if self.reference_wavenet is None:
            self.reference_encoder = None
            # Reclaim cycles from the reference encoder before allocating the NPU graph.
            gc.collect()
        self.fixed_semantics = None
        self.select_reference(None)
        self.clause_s2 = args.clause_s2
        self.audit = args.audit
        self.vocoder_overlap = args.vocoder_overlap
        self.denorm_once = args.denorm_once
        self.vocoder_buckets = getattr(args, "vocoder_buckets", None)
        self.dit_steps = getattr(args, "dit_steps", DIT_STEPS)
        self.wavenet = None
        self.split_punctuation = args.split_punctuation
        self.preserve_punctuation = getattr(args, "preserve_punctuation", False)
        self.duration_scale = getattr(args, "duration_scale", None)
        self.duration_prior = None
        self.duration_prior_weight = args.duration_prior_weight
        if args.duration_prior:
            info = json.loads(args.duration_prior.read_text(encoding="utf-8"))
            values = torch.full((PHONE_PAD + 1,), info["default"], device=self.device)
            for phone, value in info["phones"].items():
                phone_id = int(phone)
                if not 0 <= phone_id < PHONE_PAD:
                    raise ValueError(f"Invalid duration prior phone ID: {phone_id}")
                values[phone_id] = value
            if not torch.isfinite(values).all() or (values <= 0).any():
                raise ValueError("Phone duration priors must be positive and finite")
            self.duration_prior = (values, self.duration_prior_weight)
        if args.fixed_semantics:
            self.fixed_semantics = json.loads(args.fixed_semantics.read_text(encoding="utf-8"))
            if self.fixed_semantics["reference_tokens_sha256"] != self.ref_digest:
                raise ValueError("Fixed codes and live reference prompt use different reference tokens")
        self.model.to(self.device)
        self.dit = self.model.cfm.estimator.to(dtype=self.dtype)
        checkpoint = getattr(args, "dit_checkpoint", None)
        if checkpoint:
            from v5turbo_dit_distill import restore_dit

            self.dit = restore_dit(self.dit, checkpoint, self.dit_steps)
        self.student = None
        if self.fixed_semantics is None and not getattr(args, "stream_only", False):
            self.student = loaded_student(args.checkpoint, self.device)
            if self.student.mode != "masked":
                raise ValueError("This bench expects the regulated Masked student")
        self.decoder = None
        self.acoustic = None
        if self.device.type == "cuda":
            self.vocoder = load_vocoder(args.weights).to(device=self.device, dtype=self.dtype)
        else:
            if self.student is not None:
                self.decoder = RKNNDecoder(args.student_library, args.student_model, self.student, 128)
            try:
                self.acoustic = Acoustics(args.models, getattr(args, "dit_frames", DIT_FRAMES), self.dit_steps, args.acoustic_library, args.dit_model)
                for bucket in self.vocoder_buckets or (VOCODER_FRAMES,):
                    self.acoustic.prepare(bucket)
                if self.audit:
                    void = ctypes.c_void_p
                    self.acoustic.lib.v5_vocoder_run_timed.argtypes = (
                        ctypes.c_uint64, void, ctypes.c_uint32, void, void)
                if getattr(args, "wavenet_model", None):
                    from v5turbo_wavenet import RKNNWaveNet

                    self.wavenet = RKNNWaveNet(args.wavenet_model, args.acoustic_library)
                    self.model.wns1 = self.wavenet
            except BaseException:
                self.close()
                raise
        self.lengths = torch.tensor([DIT_FRAMES], device=self.device)
        self.times = torch.arange(self.dit_steps, device=self.device, dtype=self.dtype) / self.dit_steps
        self.time_embed = self.dit.time_embed(self.times).contiguous()
        self.sync()

    def prepare_reference(self, wav, transcript):
        wavenet = self.model.wns1
        if self.reference_wavenet is not None:
            self.model.wns1 = self.reference_wavenet
        try:
            _, codes, inputs = encode_reference(self.model, self.reference_encoder, wav, transcript, self.reference_phones)
        finally:
            self.model.wns1 = wavenet
        digest = hashlib.sha256(codes.numpy().tobytes()).hexdigest()
        return (codes.reshape(1, -1).to(self.device), *(tensor.to(self.device) for tensor in inputs), digest)

    def activate_reference(self, values, allow_padding=False):
        if self.fixed_semantics is not None and values[-1] != self.ref_digest:
            raise ValueError("Fixed semantic codes require the original reference")
        self.ref_codes, self.ref_feature, self.ref_mel, self.spec, self.speaker, self.ref_digest = values
        self.allow_reference_padding = allow_padding

    def select_reference(self, name):
        self.activate_reference(self._references[name])

    def close(self):
        if self.wavenet:
            self.wavenet.close()
        if self.acoustic:
            self.acoustic.close()
        if self.decoder:
            self.decoder.close()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def sample_chunk(self, noise, ref_mel, ref_feature, target, trace):
        reference = ref_mel.shape[-1]
        prompt = torch.zeros((1, 100, DIT_FRAMES), device=self.device, dtype=self.dtype)
        prompt[..., :reference] = ref_mel
        text = torch.cat((ref_feature, target), dim=-1).to(dtype=self.dtype)
        cache = self.dit.prepare_static_cache(prompt, self.lengths, text)
        x = torch.zeros_like(prompt)
        x[..., reference:] = noise
        if self.audit:
            trace.update(x_shape=list(x.shape), condition_shape=list(cache["condition"].shape),
                         valid_frames=int(cache["mask"].sum()), padding_frames=DIT_FRAMES-int(cache["mask"].sum()))
        if self.acoustic is None:
            for t in self.times:
                velocity, _, _ = self.dit(x, prompt, self.lengths, t[None],
                                          text0=text, infer=True, static_cache=cache)
                x[..., reference:] += velocity.transpose(2, 1)[..., reference:] / self.dit_steps
            return x[..., reference:].contiguous()

        output = np.empty((1, 100, target.shape[-1]), dtype=np.float32)
        lib = self.acoustic.lib
        context = self.acoustic.dit
        time_embed = self.time_embed
        steps = self.dit_steps
        run_ms = (ctypes.c_double * steps)() if self.audit else None
        check(lib.v5_dit_sample_steps(
            context, pointer(x.numpy()), pointer(cache["condition"].numpy()),
            pointer(time_embed.numpy()), reference, steps, pointer(output), run_ms), "DiT")
        if self.audit:
            trace["rknn_run_ms"] = list(run_ms)
        return torch.from_numpy(output)

    def vocode(self, mel, *, on_window=None, vocoders=None):
        keep, windows = [], []
        start_denorm = perf_counter()
        if self.denorm_once:
            mel = vocoder_input(mel)
            if self.audit:
                self.sync()
        denorm_ms = (perf_counter() - start_denorm) * 1000
        plan = mixed_vocoder_windows(mel.shape[-1], self.vocoder_buckets, self.vocoder_overlap) if self.vocoder_buckets else [
            (*window, VOCODER_FRAMES) for window in vocoder_windows(mel.shape[-1], self.vocoder_overlap)]
        for start, lo, hi, bucket in plan:
            start_pack = perf_counter()
            window = mel[..., start:start + bucket]
            if not self.denorm_once:
                window = vocoder_input(window)
            padding = bucket - window.shape[-1]
            window = torch.nn.functional.pad(window, (0, padding), value=-12) if padding else window.contiguous()
            if self.audit:
                self.sync()
            detail = {"input": [start, start + bucket - padding], "kept": [lo, hi], "bucket": bucket,
                      "padding_frames": padding, "denorm_and_pack_ms": (perf_counter() - start_pack) * 1000}
            if self.acoustic is None:
                pcm = self.vocoder(window)[0, 0]
            else:
                samples = np.empty(bucket * HOP, dtype=np.float32)
                contexts = self.acoustic.vocoders if vocoders is None else vocoders
                inputs = (contexts[bucket], pointer(window.numpy()), bucket, pointer(samples))
                if self.audit:
                    ms = (ctypes.c_double * 4)()
                    check(self.acoustic.lib.v5_vocoder_run_timed(*inputs, ms), "vocoder")
                    detail.update(dict(zip(("submit_ms", "run_ms", "readback_ms", "copy_release_ms"), ms)))
                else:
                    check(self.acoustic.lib.v5_vocoder_run(*inputs), "vocoder")
                pcm = torch.from_numpy(samples)
            keep.append(pcm[(lo - start) * HOP:(hi - start) * HOP])
            if on_window is not None:
                on_window(keep[-1].float().cpu().numpy(), lo, hi)
            windows.append(detail)
        return torch.cat(keep).float().cpu().numpy(), windows, denorm_ms

    def synthesize(self, clauses, seed):
        def mark():
            self.sync()
            return perf_counter()

        start = mark()
        full_phones = phonemes("".join(clauses)).to(self.device)
        s1_clauses = clauses
        if self.duration_scale is not None:
            s1_clauses = [part for clause in clauses for part in re.split(r"(?<=[。！？!?；;])", clause) if part.strip()]
        phoneme_options = {"preserve_terminal": True} if self.preserve_punctuation else {}
        segmented = [phonemes(phrase, **phoneme_options).to(self.device)
                     for phrase in s1_phrase_texts(s1_clauses, self.split_punctuation, self.preserve_punctuation)]
        after_phones = mark()
        codes = []
        if self.fixed_semantics is not None:
            if self.fixed_semantics["text"] != "".join(clauses):
                raise ValueError("Fixed codes belong to a different target text")
            for chunk in self.fixed_semantics["chunks"]:
                if not chunk or min(chunk) < 0 or max(chunk) >= 1024:
                    raise ValueError("Fixed semantic IDs must be in [0, 1023]")
                codes.append(torch.tensor([chunk], device=self.device, dtype=torch.long))
        else:
            duration_options = {"duration_scale": self.duration_scale} if self.duration_scale is not None else {}
            for phones in segmented:
                tokens, lengths = self.student.generate(phones, self.ref_codes, S1_ROUNDS, decoder=self.decoder,
                                                        duration_prior=self.duration_prior, **duration_options)
                length = int(lengths[0])
                codes.append(tokens[:, :length])
        after_s1 = mark()
        codes_combined = torch.cat(codes, dim=1).unsqueeze(0)
        if self.clause_s2:
            features = torch.cat([
                self.model.decode_encp(chunk.unsqueeze(0), phones, self.spec, self.speaker)[0]
                for chunk, phones in zip(codes, segmented, strict=True)
            ], dim=-1)
        else:
            features, _ = self.model.decode_encp(codes_combined, full_phones, self.spec, self.speaker)
        if features.shape[-1] != codes_combined.shape[-1] * 4:
            raise ValueError("Expected four acoustic frames per S1 code")
        after_s2 = mark()

        frames = features.shape[-1]
        noise = np.random.default_rng(seed).standard_normal((1, 100, frames), dtype=np.float32)
        noise *= V5_TEMPERATURE
        noise = torch.from_numpy(noise).to(self.device, self.dtype)
        aligned = min(self.ref_mel.shape[-1], self.ref_feature.shape[-1])
        target_cap = TARGET_CAP
        blocks = (frames + target_cap - 1) // target_cap
        total_codes = codes_combined.shape[-1]
        edges = [4 * (i * total_codes // blocks) for i in range(blocks + 1)]
        steps = self.dit_steps
        rolling_mel, rolling_feature = None, None
        acoustics, block_times, dit_trace = [], [], []
        for lo, hi in zip(edges, edges[1:]):
            chunk_start = mark()
            reference = DIT_FRAMES - (hi - lo)
            if reference > aligned and frames >= VOCODER_FRAMES and not self.allow_reference_padding:
                raise ValueError("Reference is too short for the selected DiT bucket")
            available = min(reference, aligned)
            prompt_mel = self.ref_mel[..., aligned - available:aligned]
            prompt_feature = self.ref_feature[..., aligned - available:aligned]
            if available < reference:
                prompt_mel = torch.nn.functional.pad(prompt_mel, (reference - available, 0), value=-1)
                prompt_feature = torch.nn.functional.pad(prompt_feature, (reference - available, 0))
            tail = 0
            if rolling_mel is not None:
                tail = min(reference, rolling_mel.shape[-1], ROLLING_FRAMES)
                prompt_mel = torch.cat((prompt_mel[..., :-tail], rolling_mel[..., -tail:].to(prompt_mel.dtype)), dim=-1)
                prompt_feature = torch.cat((prompt_feature[..., :-tail], rolling_feature[..., -tail:]), dim=-1)
            rolling_feature = features[..., lo:hi]
            trace = {"target": [lo, hi], "target_frames": hi-lo, "reference_frames": reference,
                     "original_reference_frames": available-tail, "rolling_reference_frames": tail,
                     "reference_padding_frames": reference-available,
                     "rolling_target": [lo-tail, lo] if tail else None, "euler_calls": steps}
            sample_args = (noise[..., lo:hi], prompt_mel, prompt_feature, rolling_feature, trace)
            rolling_mel = self.sample_chunk(*sample_args)
            acoustics.append(rolling_mel)
            dit_trace.append(trace)
            block_times.append((mark() - chunk_start) * 1000)
        mel = torch.cat(acoustics, dim=-1)
        after_dit = mark()
        pcm, windows, denorm_ms = self.vocode(mel)
        end = mark()
        if pcm.size != frames * HOP or not np.isfinite(pcm).all():
            raise RuntimeError("PCM duration or values differ from the acoustic frame plan")
        duration = pcm.size / SAMPLE_RATE
        result = {
            "front_ms": (after_phones - start) * 1000,
            "s1_ms": (after_s1 - after_phones) * 1000 if self.fixed_semantics is None else 0.0,
            "semantic_replay_ms": (after_s1 - after_phones) * 1000 if self.fixed_semantics is not None else 0.0,
            "s2_ms": (after_s2 - after_s1) * 1000, "dit_ms": (after_dit - after_s2) * 1000,
            "vocoder_ms": (end - after_dit) * 1000, "total_ms": (end - start) * 1000,
            "chunk_ms": block_times, "target_mel_frames": frames,
            "dit_target_frames": [hi - lo for lo, hi in zip(edges, edges[1:])],
            "vocoder_windows": len(windows),
            "vocoder_buckets": [window["bucket"] for window in windows], "dit_steps": steps,
            "semantic_counts": [c.shape[-1] for c in codes], "codes": codes_combined.flatten().tolist(),
            "duration_s": duration, "rtf": (end - start) / duration,
            "clipped_samples": int(np.count_nonzero(np.abs(pcm) > 1)),
        }
        if self.audit:
            result.update(dit_trace=dit_trace, vocoder_trace=windows, denorm_once_ms=denorm_ms)
        return pcm, result, mel


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    clauses = [line.strip() for line in args.clauses.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not clauses or args.warmups < 0 or args.repeats < 1:
        raise ValueError("Provide text and at least one timed repeat")
    start = perf_counter()
    pipeline = Pipeline(args)
    setup_ms = (perf_counter() - start) * 1000
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        samples = []
        for index in range(args.warmups + args.repeats):
            pcm, result, mel = pipeline.synthesize(clauses, args.seed)
            brief = {key: value for key, value in result.items() if key not in ("codes", "dit_trace", "vocoder_trace")}
            print(json.dumps({"warmup": index < args.warmups, **brief}), flush=True)
            if index == args.warmups:
                write_wav(args.output / f"seed-{args.seed}.wav", pcm)
                if args.dump_mel:
                    np.save(args.output / "mel.npy", mel.float().cpu().numpy())
                    np.save(args.output / "pcm.npy", pcm)
            if index >= args.warmups:
                samples.append(result)
        if any(row["codes"] != samples[0]["codes"] for row in samples):
            raise RuntimeError("Semantic output changed between timed repetitions")
        metrics = ("front_ms", "s1_ms", "s2_ms", "dit_ms", "vocoder_ms", "total_ms", "duration_s", "rtf")
        report = {
            "backend": args.backend, "text": "".join(clauses), "clauses": clauses, "seed": args.seed,
            "s2_scope": "clause" if args.clause_s2 else "sentence",
            "semantic_source": pipeline.fixed_semantics["source"] if pipeline.fixed_semantics else "live Masked Student",
            "split_punctuation": pipeline.split_punctuation,
            "duration_prior_weight": pipeline.duration_prior_weight if pipeline.duration_prior is not None else 0.0,
            "vocoder_overlap_requested": args.vocoder_overlap,
            "denorm_once": args.denorm_once,
            "reference_tokens_sha256": pipeline.ref_digest, "setup_ms": setup_ms,
            "warmups": args.warmups, "runs": samples,
            "median": {name: median(row[name] for row in samples) for name in metrics},
        }
        (args.output / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        pipeline.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cuda", "rk3588"), required=True)
    for name in ("clauses", "weights", "reference-wav", "reference-text", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    semantics = p.add_mutually_exclusive_group(required=True)
    semantics.add_argument("--checkpoint", type=Path)
    semantics.add_argument("--fixed-semantics", type=Path)
    for name in ("models", "student-model", "student-library", "dit-model", "acoustic-library"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--speech-weights", type=Path)
    p.add_argument("--clause-s2", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--dump-mel", action="store_true")
    p.add_argument("--vocoder-overlap", type=int, default=VOCODER_OVERLAP)
    p.add_argument("--vocoder-buckets", type=int, nargs="+", help="Use compatible static vocoder graphs for mixed windows")
    p.add_argument("--wavenet-model", type=Path, help="Offload target S2 WaveNet to a 512-frame RKNN graph")
    p.add_argument("--dit-checkpoint", type=Path, help="Load merged-for-inference DiT adapters on CUDA")
    p.add_argument("--dit-steps", type=int, choices=(1, 2), default=DIT_STEPS)
    p.add_argument("--denorm-once", action="store_true")
    p.add_argument("--split-punctuation", action="store_true", help="Split S1 inputs at Japanese phrase commas")
    p.add_argument("--preserve-punctuation", action="store_true", help="Keep trailing commas in each S1 input")
    p.add_argument("--duration-scale", type=float, help="Scale predicted per-phone duration before S1 expansion")
    p.add_argument("--duration-prior", type=Path, help="Per-phone training means used for duration smoothing")
    p.add_argument("--duration-prior-weight", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=876)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.fixed_semantics and args.clause_s2:
        p.error("Fixed semantics replay uses sentence-level S2")
    if args.fixed_semantics and (args.split_punctuation or args.duration_prior):
        p.error("S1 segmentation and duration priors apply to live S1 inference")
    if args.fixed_semantics and (args.duration_scale is not None or args.preserve_punctuation):
        p.error("Duration scaling and punctuation preservation apply to live S1 inference")
    if not 0 <= args.duration_prior_weight <= 1:
        p.error("Duration prior weight must be between 0 and 1")
    board_assets = (args.models, args.dit_model, args.acoustic_library)
    if args.checkpoint:
        board_assets += (args.student_model, args.student_library)
    if args.backend == "rk3588" and not all(board_assets):
        p.error("RK3588 requires the precompiled student, DiT and vocoder assets")
    if (args.backend == "cuda" and args.wavenet_model) or (args.backend == "rk3588" and args.dit_checkpoint):
        p.error("Use an RKNN WaveNet on RK3588 and a DiT adapter checkpoint on CUDA")
    run(args)


if __name__ == "__main__":
    main()
