"""Benchmark V5 Turbo DiT buckets and step counts with one frozen semantic fixture."""

import argparse
import ctypes
import hashlib
import json
import wave
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


BUCKETS = (256, 384, 512)
SCHEDULES = {4: (0, 1, 2, 3), 2: (0, 2)}
SAMPLE_RATE = 48000
MEL_BINS = 100
HOP = 480


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_run(output, meta, steps, backend, mel, pcm):
    if not np.isfinite(mel).all() or not np.isfinite(pcm).all():
        raise ValueError("Non-finite acoustic output")
    target = meta["target_frames"]
    if mel.shape != (1, MEL_BINS, target) or pcm.size != target * HOP:
        raise ValueError("Unexpected acoustic output shape")
    directory = output / f"bucket{meta['frames']}x{steps}-{backend}"
    directory.mkdir(parents=True, exist_ok=True)
    mel.astype("<f4", copy=False).tofile(directory / "mel.f32")
    with wave.open(str(directory / f"seed-{meta['seed']}.wav"), "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes((pcm.clip(-1, 1) * 32767).astype("<i2").tobytes())
    report = {**meta, "steps": steps, "backend": backend, "duration_s": pcm.size / SAMPLE_RATE,
              "pcm_peak": float(np.abs(pcm).max()), "clipped_samples": int(np.count_nonzero(np.abs(pcm) > 1))}
    save_json(directory / "report.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def prepare(args):
    import torch

    from v5turbo_baseline import load_sovits, load_vocoder, vocoder_input
    from v5turbo_integrated import reference_audio
    from v5turbo_reference import conditioning

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads((args.fixture / "frontend.json").read_text())
    target = fixture["target_frames"]
    initial_full = np.fromfile(args.fixture / "x.f32", dtype="<f4", count=MEL_BINS * 512).reshape(1, MEL_BINS, 512)
    noise = np.ascontiguousarray(initial_full[..., -target:])
    noise_hash = hashlib.sha256(noise.tobytes()).hexdigest()
    with torch.inference_mode():
        model = load_sovits(args.sovits, torch.device("cpu"), torch.float32)
        ref_phones, ref_codes, ref_inputs = reference_audio(args, model)
        with np.load(args.fixture / "tokens.npz", allow_pickle=False) as tokens:
            np.testing.assert_array_equal(ref_phones.numpy(), tokens["reference_phones"])
            np.testing.assert_array_equal(ref_codes.numpy(), tokens["reference_tokens"])
            target_codes = torch.from_numpy(tokens["target_tokens"])
            target_phones = torch.from_numpy(tokens["target_phones"])
        host_inputs = {}
        for frames in BUCKETS:
            prompt, text, lengths, cache, times, reference = conditioning(
                model, target_codes, target_phones, *ref_inputs, frames=frames)
            if reference != frames - target:
                raise ValueError("Target frame count diverged from the frozen fixture")
            initial = np.zeros(prompt.shape, dtype=np.float32)
            initial[..., reference:] = noise
            meta = {"seed": fixture["seed"], "text": fixture["text"], "reference_audio": args.reference_wav.name,
                    "frames": frames, "reference_frames": reference, "target_frames": target,
                    "target_tokens": target_codes.shape[-1], "target_noise_sha256": noise_hash}
            np.savez(args.output / f"bucket-{frames}.npz", x=initial, condition=cache["condition"].numpy(),
                     times=times.numpy(), meta=json.dumps(meta, ensure_ascii=False))
            if frames == 512:
                np.testing.assert_array_equal(initial, initial_full)
            host_inputs[frames] = (meta, initial, prompt, text, lengths)

        device = torch.device(args.device)
        dit = model.cfm.estimator.to(device)
        vocoder = load_vocoder(args.sovits).to(device).eval()
        for meta, initial, prompt, text, lengths in host_inputs.values():
            initial = torch.from_numpy(initial).to(device)
            prompt, text, lengths = (tensor.to(device) for tensor in (prompt, text, lengths))
            cache = dit.prepare_static_cache(prompt, lengths, text)
            reference = meta["reference_frames"]
            for steps in SCHEDULES:
                x = initial.clone()
                for time in torch.arange(steps, dtype=torch.float32, device=device) / steps:
                    velocity, _, _ = dit(x, prompt, lengths, time[None], text0=text, infer=True, static_cache=cache)
                    x.add_(velocity.transpose(2, 1) / steps)
                    x[..., :reference] = 0
                mel = x[..., reference:].contiguous()
                save_run(args.output / "runs", meta, steps, "fp32", mel.cpu().numpy(),
                         vocoder(vocoder_input(mel)).cpu().numpy())


def check(status, stage):
    if status:
        raise RuntimeError(f"{stage} failed ({status})")


def board(args):
    pfloat = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    pdouble = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    handle = ctypes.c_uint64
    uint = ctypes.c_uint32
    lib = ctypes.CDLL(str(args.library.resolve()))
    lib.v5_acoustic_open.argtypes = (ctypes.c_char_p, ctypes.POINTER(handle))
    lib.v5_acoustic_close.argtypes = (handle,)
    lib.v5_dit_sample_steps.argtypes = (handle, pfloat, pfloat, pfloat, uint, uint, pfloat, pdouble)
    lib.v5_vocoder_run.argtypes = (handle, pfloat, uint, pfloat)

    def open_model(path):
        context = handle()
        check(lib.v5_acoustic_open(bytes(path), ctypes.byref(context)), f"open {path.name}")
        return context

    with np.load(args.fixture, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        initial, condition, times = (np.ascontiguousarray(data[name]) for name in ("x", "condition", "times"))
    reference, target = meta["reference_frames"], meta["target_frames"]
    frames = reference + target
    if meta["frames"] != frames or initial.shape != (1, MEL_BINS, frames) or condition.shape != (1, frames, 1024) or times.shape != (4, 1024):
        raise ValueError("Unexpected DiT fixture shape")
    for array in (initial, condition, times):
        if array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("Expected finite FP32 fixtures")
    dit = open_model(args.model)
    try:
        vocoder = open_model(args.vocoder)
        try:
            for steps, schedule in SCHEDULES.items():
                time_input = np.ascontiguousarray(times[list(schedule)])
                mel = np.empty((1, MEL_BINS, target), dtype=np.float32)
                pcm = np.empty(target * HOP, dtype=np.float32)
                runs = []
                expected = None
                for iteration in range(args.warmups + args.repeats):
                    x = initial.copy()
                    run_ms = np.empty(steps, dtype=np.float64)
                    start = perf_counter()
                    check(lib.v5_dit_sample_steps(dit, x, condition, time_input, reference, steps, mel, run_ms), "DiT")
                    dit_end = perf_counter()
                    check(lib.v5_vocoder_run(vocoder, (mel + 1) * 7 - 12, target, pcm), "vocoder")
                    end = perf_counter()
                    if iteration < args.warmups:
                        continue
                    if expected is None:
                        expected = (mel.copy(), pcm.copy())
                    else:
                        np.testing.assert_array_equal(mel, expected[0])
                        np.testing.assert_array_equal(pcm, expected[1])
                    runs.append({"dit_ms": (dit_end - start) * 1000, "rknn_run_ms_per_step": run_ms.tolist(),
                                 "vocoder_ms": (end - dit_end) * 1000, "acoustic_ms": (end - start) * 1000})
                metrics = {key: median(run[key] for run in runs) for key in ("dit_ms", "vocoder_ms", "acoustic_ms")}
                metrics["median_rknn_run_ms_per_step"] = median(ms for run in runs for ms in run["rknn_run_ms_per_step"])
                metrics["acoustic_rtf"] = metrics["acoustic_ms"] / (target * 10)
                save_run(args.output, {**meta, **metrics, "warmups": args.warmups, "timed_runs": runs},
                         steps, "npu", *expected)
        finally:
            check(lib.v5_acoustic_close(vocoder), "close vocoder")
    finally:
        check(lib.v5_acoustic_close(dit), "close DiT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    host = commands.add_parser("prepare")
    for name in ("weights", "sovits", "reference-wav", "reference-text", "fixture", "output"):
        host.add_argument(f"--{name}", type=Path, required=True)
    host.add_argument("--threads", type=int, default=4)
    host.add_argument("--device", default="cuda")
    host.set_defaults(run=prepare)
    runner = commands.add_parser("board")
    for name in ("fixture", "model", "vocoder", "library", "output"):
        runner.add_argument(f"--{name}", type=Path, required=True)
    runner.add_argument("--warmups", type=int, default=1)
    runner.add_argument("--repeats", type=int, default=3)
    runner.set_defaults(run=board)
    args = parser.parse_args()
    if getattr(args, "warmups", 0) < 0 or getattr(args, "repeats", 1) < 1:
        parser.error("Expected nonnegative warmups and at least one repeat")
    args.run(args)


if __name__ == "__main__":
    main()
