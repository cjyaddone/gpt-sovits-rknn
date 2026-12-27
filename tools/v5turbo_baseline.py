"""Capture and replay V5 Turbo acoustic tensors for backend comparisons."""

import argparse
from contextlib import nullcontext
from unittest.mock import patch
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "GPT_SoVITS")]

from module import models
from module.models import Generator, SynthesizerTrnV3
from module.models_v5 import V5_TEMPERATURE, synthesize_v5_mel


CASES = {
    "fixed512": (312, 200),
    "short": (312, 48),
    "long": (400, 600),
    "cross_chunk": (500, 600),
}
STEPS = 4
SAMPLE_RATE = 48000
SAMPLES_PER_MEL_FRAME = 480
PRECISIONS = {"fp16": torch.float16, "fp32": torch.float32}


def load_sovits(weights_dir, device, dtype, *, rknn=False):
    checkpoint = torch.load(
        weights_dir / "s2Gv5turbo.pth", map_location="cpu", weights_only=True, mmap=True
    )
    config = checkpoint["config"]
    data = config["data"]
    # The upstream constructor hardcodes 22 blocks. Construct the CPU
    # conditioning modules only, before the single worker starts inference.
    dit_type = models.DiT
    def conditioning_only(**kwargs):
        if kwargs["depth"] != 22:
            raise ValueError("Expected the V5 Turbo architecture")
        kwargs["depth"] = 0
        return dit_type(**kwargs)

    with patch.object(models, "DiT", conditioning_only) if rknn else nullcontext():
        model = SynthesizerTrnV3(
            data["filter_length"] // 2 + 1,
            config["train"]["segment_size"] // data["hop_length"],
            n_speakers=data["n_speakers"],
            version="v5turbo",
            **config["model"],
        )
    state = checkpoint["weight"]
    if rknn:
        state = {k: v for k, v in state.items() if not k.startswith("cfm.estimator.transformer_blocks.")}
    model.load_state_dict(state)
    del state
    del checkpoint
    model.cfm.use_static_cache = True
    model.cfm.set_dbcache(cache_dit="off")

    return model.eval().to(device=device, dtype=dtype)


def load_models(weights_dir, device, dtype):
    return load_sovits(weights_dir, device, dtype), load_vocoder(weights_dir).to(device=device, dtype=dtype)


def load_vocoder(weights_dir):
    # Use the V5 inference configuration without importing the full TTS stack.
    vocoder = Generator(
        initial_channel=100,
        resblock="1",
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5]] * 3,
        upsample_rates=[10, 6, 2, 2, 2],
        upsample_initial_channel=512,
        upsample_kernel_sizes=[20, 12, 4, 4, 4],
        gin_channels=0,
        is_bias=True,
    )
    vocoder.remove_weight_norm()
    vocoder.load_state_dict(
        torch.load(weights_dir / "vocoder.pth", map_location="cpu", weights_only=True, mmap=True)
    )
    return vocoder.eval()


def synthetic_inputs(model, reference_frames, target_frames, seed, device, dtype):
    rng = torch.Generator(device=device).manual_seed(seed)
    return {
        "reference_tokens": torch.randint(1024, (1, 1, reference_frames // 4), device=device, generator=rng),
        "target_tokens": torch.randint(1024, (1, 1, target_frames // 4), device=device, generator=rng),
        "reference_phones": torch.randint(200, (1, reference_frames // 8), device=device, generator=rng),
        "target_phones": torch.randint(200, (1, target_frames // 8), device=device, generator=rng),
        "reference_spec": torch.rand(
            (1, model.spec_channels, reference_frames // 2), device=device, dtype=dtype, generator=rng
        ),
        "reference_mel": torch.rand((1, 100, reference_frames), device=device, dtype=dtype, generator=rng) * 0.5 - 0.5,
    }


def vocoder_input(mel):
    # Same inverse normalization as TTS.denorm_spec.
    return (mel + 1) / 2 * 14 - 12


def measure(work, device, repeats):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    work()
    synchronize()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        work()
        synchronize()
        samples.append((perf_counter() - start) * 1000)
    return {"p50": float(np.median(samples)), "p95": float(np.percentile(samples, 95)), "samples": samples}


def capture_trajectory(model, synthesize, arrays):
    calls = 0

    def capture(_module, args, kwargs, output):
        nonlocal calls
        chunk, step = divmod(calls, STEPS)
        x, prompt_x, lengths, t = args
        prefix = f"chunk_{chunk}"
        if step == 0:
            arrays[f"{prefix}_prompt_x"] = prompt_x.cpu().numpy()
            arrays[f"{prefix}_lengths"] = lengths.cpu().numpy()
            arrays[f"{prefix}_mu"] = kwargs["text0"].cpu().numpy()
        arrays[f"{prefix}_step_{step}_x"] = x.cpu().numpy().copy()
        arrays[f"{prefix}_step_{step}_t"] = t.cpu().numpy()
        arrays[f"{prefix}_step_{step}_v"] = output[0].transpose(2, 1).contiguous().cpu().numpy()
        calls += 1

    with model.cfm.estimator.register_forward_hook(capture, with_kwargs=True):
        mel = synthesize()
    if calls == 0 or calls % STEPS:
        raise RuntimeError(f"Expected {STEPS} DiT calls per chunk, captured {calls} calls")
    arrays["chunk_count"] = np.array(calls // STEPS)
    return mel


def replay(model, vocoder, arrays, device):
    """Replay each chunk from its recorded prompt and effective initial noise."""
    def tensor(key):
        return torch.from_numpy(arrays[key]).to(device=device, copy=True)

    def compare(actual, key):
        expected = tensor(key)
        torch.testing.assert_close(actual, expected, msg=lambda message: f"{key}: {message}")
        return (actual.float() - expected.float()).abs().max().item()

    reference_frames = arrays["reference_mel"].shape[-1]
    mel_chunks = []
    errors = {"state": 0.0, "velocity": 0.0}
    for chunk in range(int(arrays["chunk_count"])):
        prefix = f"chunk_{chunk}"
        prompt_x = tensor(f"{prefix}_prompt_x")
        lengths = tensor(f"{prefix}_lengths")
        mu = tensor(f"{prefix}_mu")
        dit = model.cfm.estimator
        condition = dit.prepare_static_cache(prompt_x, lengths, mu)
        x = tensor(f"{prefix}_step_0_x")
        for step in range(STEPS):
            step_key = f"{prefix}_step_{step}"
            errors["state"] = max(errors["state"], compare(x, f"{step_key}_x"))
            t = tensor(f"{step_key}_t")
            v = dit(x, prompt_x, lengths, t, text0=mu, static_cache=condition).transpose(2, 1)
            errors["velocity"] = max(errors["velocity"], compare(v, f"{step_key}_v"))
            x = x + v / STEPS
            x[..., :reference_frames] = 0
        mel_chunks.append(x[..., reference_frames:])

    mel = torch.cat(mel_chunks, dim=-1)
    errors["mel"] = compare(mel, "target_mel")
    errors["waveform"] = compare(vocoder(vocoder_input(mel)), "waveform")
    return errors


def run_case(model, vocoder, case, device, dtype, seed, repeats, output_dir):
    reference_frames, target_frames = CASES[case]
    inputs = synthetic_inputs(model, reference_frames, target_frames, seed, device, dtype)

    def reference_encoder():
        return model.decode_encp(inputs["reference_tokens"], inputs["reference_phones"], inputs["reference_spec"])

    reference_features, ge = reference_encoder()

    def target_encoder():
        return model.decode_encp(inputs["target_tokens"], inputs["target_phones"], inputs["reference_spec"], ge)[0]

    target_features = target_encoder()

    def synthesize():
        return synthesize_v5_mel(
            model, reference_features, target_features, inputs["reference_mel"], sample_steps=STEPS, cfg_rate=0.0
        )

    arrays = {
        "input_kind": np.array("synthetic"),
        "seed": np.array(seed),
        "steps": np.array(STEPS),
        "sample_rate": np.array(SAMPLE_RATE),
        "noise_temperature": np.array(V5_TEMPERATURE),
    }
    saved_tensors = dict(inputs, reference_features=reference_features, target_features=target_features, ge=ge)
    arrays.update({name: value.cpu().numpy() for name, value in saved_tensors.items()})

    torch.manual_seed(seed)
    mel = capture_trajectory(model, synthesize, arrays)
    mel_for_vocoder = vocoder_input(mel)
    waveform = vocoder(mel_for_vocoder)
    if mel.shape != (1, 100, target_frames) or waveform.shape != (1, 1, target_frames * SAMPLES_PER_MEL_FRAME):
        raise RuntimeError(f"Unexpected shapes for {case}: mel={mel.shape}, waveform={waveform.shape}")
    if not torch.isfinite(mel).all() or not torch.isfinite(waveform).all():
        raise RuntimeError(f"Non-finite acoustic output for {case}")
    arrays.update(target_mel=mel.cpu().numpy(), vocoder_mel=mel_for_vocoder.cpu().numpy(), waveform=waveform.cpu().numpy())
    errors = replay(model, vocoder, arrays, device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timings = {
        "reference_encoder": measure(reference_encoder, device, repeats),
        "target_encoder": measure(target_encoder, device, repeats),
        "cfm": measure(synthesize, device, repeats),
        "vocoder": measure(lambda: vocoder(mel_for_vocoder), device, repeats),
    }
    chunk_frames = [int(arrays[f"chunk_{i}_lengths"][0]) for i in range(int(arrays["chunk_count"]))]
    np.savez(output_dir / f"{case}.npz", **arrays)
    return {
        "reference_frames": reference_frames,
        "target_frames": target_frames,
        "dit_frames_per_chunk": chunk_frames,
        "dit_calls": len(chunk_frames) * STEPS,
        "timings_ms": timings,
        "replay_max_abs_error": errors,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "GPT_SoVITS/pretrained_models/gsv-v5-pretrained")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/v5turbo-baseline")
    parser.add_argument("--case", choices=CASES, action="append", help="Repeat to select multiple cases. Default: all.")
    parser.add_argument("--replay", type=Path, help="Verify a recorded .npz using the original PyTorch models.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=875)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    if args.replay:
        with np.load(args.replay, allow_pickle=False) as fixture:
            dtype = torch.from_numpy(fixture["target_mel"]).dtype
            model, vocoder = load_models(args.weights_dir, device, dtype)
            print(json.dumps(replay(model, vocoder, fixture, device), indent=2))
        return

    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists; choose a new --output-dir")
    precision = args.precision or ("fp16" if device.type == "cuda" else "fp32")
    dtype = PRECISIONS[precision]
    model, vocoder = load_models(args.weights_dir, device, dtype)
    args.output_dir.mkdir(parents=True)
    report = {
        "model": "v5turbo",
        "input_kind": "synthetic",
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "precision": precision,
        "steps": STEPS,
        "cfg_rate": 0.0,
        "cases": {},
    }
    for case in dict.fromkeys(args.case or CASES):
        seed = args.seed + list(CASES).index(case)
        result = run_case(model, vocoder, case, device, dtype, seed, args.repeats, args.output_dir)
        report["cases"][case] = result
        print(
            f"{case}: DiT frames {result['dit_frames_per_chunk']}, "
            f"CFM {result['timings_ms']['cfm']['p50']:.1f} ms, "
            f"vocoder {result['timings_ms']['vocoder']['p50']:.1f} ms",
            flush=True,
        )
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
