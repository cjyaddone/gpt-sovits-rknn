"""Run the multilingual V5 Turbo frontend and prepare a fixed-length RK3588 comparison."""

import argparse
import hashlib
import json
import math
import sys
import wave
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.v5turbo_languages import Frontend, LANGUAGES
from tools.v5turbo_baseline import (
    SAMPLE_RATE, STEPS, V5_TEMPERATURE, load_sovits, load_vocoder, vocoder_input,
)
from AR.models.t2s_model import Text2SemanticDecoder
from module.mel_processing import mel_spectrogram_torch, spectrogram_torch
from text import cleaned_text_to_sequence
from text.cleaner import clean_text
from transformers import HubertModel

FRAMES = 512
SOVITS_RATE = 32000


def read_reference(path):
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError("Expected a PCM16 reference WAV")
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        return pcm.reshape(-1, source.getnchannels()).mean(axis=1).astype(np.float32) / 32768, source.getframerate()


def resample(pcm, source_rate, target_rate):
    divisor = math.gcd(source_rate, target_rate)
    return torch.from_numpy(resample_poly(pcm, target_rate // divisor, source_rate // divisor))


def write_wav(path, audio):
    if not np.isfinite(audio).all():
        raise ValueError("Non-finite PCM")
    pcm = (audio.clip(-1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as destination:
        destination.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        destination.writeframes(pcm.tobytes())


def phonemes(text, preserve_terminal=False):
    text = text.strip()
    if text[-1] not in ("。！？!?.,，…、" if preserve_terminal else "。！？!?.,，…"):
        text += "。"
    phones, _, _ = clean_text(text, "ja", "v5turbo")
    return torch.tensor([cleaned_text_to_sequence(phones, "v5turbo")])


def load_s1(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    decoder = Text2SemanticDecoder(state["config"], norm_first=False)
    decoder.load_state_dict({key.removeprefix("model."): value for key, value in state["weight"].items()})
    return decoder.eval(), 50 * state["config"]["data"]["max_sec"]


def conditioning(model, target_codes, target_phones, reference_feature, reference_mel, spec, speaker, frames=FRAMES):
    feature, _ = model.decode_encp(target_codes, target_phones, spec, speaker)
    aligned = min(reference_mel.shape[-1], reference_feature.shape[-1])
    reference_frames = frames - feature.shape[-1]
    if not 0 < reference_frames <= min(aligned, 500):
        raise ValueError(f"Cannot fit {feature.shape[-1]} target and {aligned} available reference frames into {frames}")
    start = aligned - reference_frames
    prompt = reference_mel.new_zeros(1, reference_mel.shape[1], frames)
    prompt[..., :reference_frames] = reference_mel[..., start:aligned]
    text = torch.cat([reference_feature[..., start:aligned], feature], dim=-1)
    dit = model.cfm.estimator
    lengths = torch.tensor([frames], device=prompt.device)
    cache = dit.prepare_static_cache(prompt, lengths, text)
    time_embedding = dit.time_embed(torch.arange(STEPS, dtype=torch.float32, device=prompt.device) / STEPS)
    return prompt, text, lengths, cache, time_embedding, reference_frames


def finish_host(dit, vocoder, x, prompt, text, lengths, cache, reference_frames, device, output):
    start = perf_counter()
    dit.to(device)
    vocoder.to(device)
    x, prompt, text, lengths = [value.to(device) for value in (x, prompt, text, lengths)]
    cache = {key: cache[key].to(device) for key in ("condition", "negative_condition", "mask")}
    cache["rope"] = dit.rotary_embed.forward_from_seq_len(FRAMES)
    times = torch.arange(STEPS, dtype=torch.float32, device=device) / STEPS
    torch.cuda.synchronize(device)
    setup_ms = (perf_counter() - start) * 1000
    states, velocities = [], []
    start = perf_counter()
    for step in range(STEPS):
        states.append(x)
        velocity, _, _ = dit(x, prompt, lengths, times[step : step + 1], text0=text, infer=True, static_cache=cache)
        velocity = velocity.transpose(2, 1)
        velocities.append(velocity)
        x = x + velocity / STEPS
        x[..., :reference_frames] = 0
    torch.cuda.synchronize(device)
    dit_ms = (perf_counter() - start) * 1000
    target = x[..., reference_frames:].contiguous()
    mel = vocoder_input(target)
    start = perf_counter()
    pcm = vocoder(mel)
    torch.cuda.synchronize(device)
    vocoder_ms = (perf_counter() - start) * 1000
    for name, value in (("x", torch.stack(states)), ("velocity", torch.stack(velocities)), ("target_mel", target)):
        value.cpu().numpy().astype("<f4", copy=False).tofile(output / f"{name}.f32")
    waveform = pcm.cpu().numpy()
    np.savez(output / "vocoder.npz", vocoder_mel=mel.cpu().numpy(), waveform=waveform, sample_rate=SAMPLE_RATE)
    write_wav(output / "local.wav", waveform)
    return {"gpu_setup_ms": setup_ms, "dit_ms": dit_ms, "vocoder_ms": vocoder_ms}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda") if args.vocoder_weights else None
    start = perf_counter()
    model = load_sovits(args.sovits_weights, torch.device("cpu"), torch.float32)
    hubert = HubertModel.from_pretrained(
        args.speech_weights / "chinese-hubert-base", local_files_only=True, dtype=torch.float32
    ).eval()
    s1, max_tokens = load_s1(args.speech_weights / "s1v3.ckpt")
    vocoder = load_vocoder(args.vocoder_weights) if device else None
    load_ms = (perf_counter() - start) * 1000
    print(f"Loaded model weights in {load_ms:.0f} ms", flush=True)

    start = perf_counter()
    frontend = Frontend(args.speech_weights)
    ref_phones, ref_bert = frontend.encode(args.reference_text.read_text(encoding="utf-8"), args.reference_language)
    target_phones, target_bert = frontend.encode(args.text, args.language)
    pcm, rate = read_reference(args.reference_wav)
    speech = resample(pcm, rate, 16000)
    audio = resample(pcm, rate, SOVITS_RATE).unsqueeze(0)
    prepare_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    speech = torch.cat([speech, speech.new_zeros(int(SOVITS_RATE * 0.3))])
    features = hubert(speech.unsqueeze(0)).last_hidden_state.transpose(1, 2)
    ref_codes = model.extract_latent(features)
    hubert_ms = (perf_counter() - start) * 1000
    del hubert, features
    start = perf_counter()
    spec = spectrogram_torch(audio, 2048, SOVITS_RATE, 640, 2048)
    reference_mel = mel_spectrogram_torch(audio, 1280, 100, SOVITS_RATE, 320, 1280, 0, None)
    reference_mel = (reference_mel + 12) / 14 * 2 - 1
    ref_feature, speaker = model.decode_encp(ref_codes, ref_phones, spec)
    style_ms = (perf_counter() - start) * 1000
    print(f"Prepared {ref_codes.shape[-1]} reference semantic tokens", flush=True)
    phones = torch.cat([ref_phones, target_phones], dim=-1)
    bert = torch.cat((ref_bert, target_bert), dim=-1)
    for seed in args.seeds:
        output = args.output / f"seed-{seed}"
        output.mkdir(parents=True, exist_ok=True)
        start = perf_counter()
        torch.manual_seed(seed)
        generated, count = s1.infer_panel(
            phones, torch.tensor([phones.shape[-1]]), ref_codes[0], bert,
            top_k=15, top_p=1, temperature=1, early_stop_num=max_tokens,
        )
        if not 0 < count <= generated.shape[-1] - ref_codes.shape[-1]:
            raise RuntimeError(f"S1 reported an invalid target token count of {count}")
        target_codes = generated[:, -count:].unsqueeze(0)
        s1_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        prompt, text, lengths, cache, time, ref_frames = conditioning(
            model, target_codes, target_phones, ref_feature, reference_mel, spec, speaker)
        rng = np.random.default_rng(seed)
        initial = rng.standard_normal(prompt.shape, dtype=np.float32) * V5_TEMPERATURE
        initial[..., :ref_frames] = 0
        condition_ms = (perf_counter() - start) * 1000
        time.numpy().astype("<f4", copy=False).tofile(output / "time_embedding.f32")
        cache["condition"].numpy().astype("<f4", copy=False).tofile(output / "condition.f32")
        np.tile(initial[None], (STEPS, 1, 1, 1)).astype("<f4", copy=False).tofile(output / "x.f32")
        np.savez(output / "tokens.npz", reference_phones=ref_phones.numpy(), target_phones=target_phones.numpy(),
                 reference_tokens=ref_codes.numpy(), target_tokens=target_codes.numpy())
        report = {
            "language": args.language, "reference_language": args.reference_language,
            "seed": seed, "text": args.text, "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "threads": args.threads, "reference_audio": args.reference_wav.name, "reference_audio_seconds": len(pcm) / rate,
            "reference_frames": ref_frames, "target_frames": FRAMES - ref_frames,
            "reference_tokens": ref_codes.shape[-1], "target_tokens": count,
            "initial_noise_sha256": hashlib.sha256(initial.astype("<f4", copy=False).tobytes()).hexdigest(),
            "timing_ms": {"load": load_ms, "preprocess": prepare_ms, "hubert_and_vq": hubert_ms,
                          "reference_style_and_mel": style_ms, "s1": s1_ms, "target_condition": condition_ms},
        }
        if device:
            report["timing_ms"].update(finish_host(
                model.cfm.estimator, vocoder, torch.from_numpy(initial), prompt, text, lengths, cache, ref_frames, device, output))
            model.cfm.estimator.cpu()
        (output / "frontend.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=LANGUAGES, default="ja")
    parser.add_argument("--reference-language", choices=LANGUAGES, default="ja")
    parser.add_argument("--reference-wav", type=Path, required=True)
    parser.add_argument("--reference-text", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--speech-weights", type=Path, required=True)
    parser.add_argument("--sovits-weights", type=Path, required=True)
    parser.add_argument("--vocoder-weights", type=Path, help="Run acoustic inference and the vocoder on the host CUDA GPU.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
