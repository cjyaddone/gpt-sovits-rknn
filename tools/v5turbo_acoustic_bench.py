"""Measure paired WaveNet and vocoder experiments on a locked board request."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from v5turbo_reference import write_wav
from v5turbo_s1_long import Pipeline
from v5turbo_s1_student_run import save_json
from v5turbo_wavenet import RKNNWaveNet


def compare(value, expected):
    value, expected = np.asarray(value, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    diff = value - expected
    return {"relative_rmse": float(np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-12)),
            "max_abs": float(np.abs(diff).max())}


def measured(work, repeats):
    output = work()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        output = work()
        times.append(1000 * (perf_counter() - start))
    return output, {"samples_ms": times, "median_ms": median(times)}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    manifest = json.loads((args.study / "lock.json").read_text())
    case = next(row for row in manifest["cases"] if row["id"] == args.case)
    refs = manifest["references"][args.voice]
    baseline = json.loads(args.request.read_text())
    offsets = np.cumsum([0, *baseline["semantic_counts"]])
    fixed = {"text": baseline["text"], "source": "D RKNN fixed codes", "chunks":
             [baseline["codes"][low:high] for low, high in zip(offsets[:-1], offsets[1:])]}
    pipe = Pipeline(SimpleNamespace(backend="rk3588", weights=args.weights, speech_weights=args.weights,
                                    reference_wav=args.study / refs["wav"], reference_text=args.study / refs["text"],
                                    fixed_semantics=None, checkpoint=args.checkpoint, clause_s2=False, audit=True,
                                    vocoder_overlap=26, denorm_once=True, split_punctuation=True, duration_prior=None,
                                    duration_prior_weight=0.35, models=args.models, dit_model=args.dit_model,
                                    acoustic_library=args.library, student_library=args.student_library,
                                    student_model=args.student_model))
    pipe.fixed_semantics = fixed
    args.output.mkdir(parents=True, exist_ok=True)
    rows = {}

    def persist(label, pcm, report):
        directory = args.output / f"{args.case}-{label}"
        directory.mkdir(parents=True, exist_ok=True)
        write_wav(directory / "seed-876.wav", pcm)
        save_json(directory / "seed-876.json", report)
        save_json(directory / "report.json", {"text": baseline["text"]})

    cpu = pipe.model.wns1
    features = []
    hook = cpu.register_forward_pre_hook(lambda module, inputs: features.append(inputs))
    try:
        try:
            original, stats, mel = pipe.synthesize(case["clauses"], 876)
        finally:
            hook.remove()
        persist("base", original, {"text": baseline["text"], **stats})
        if args.buckets:
            for bucket in args.buckets:
                pipe.acoustic.prepare(bucket)
            pipe.vocoder_buckets = args.buckets
            (mixed, details, _), mix = measured(lambda: pipe.vocode(mel), args.repeats)
            pipe.vocoder_buckets = None
            (fixed_pcm, fixed_trace, _), control = measured(lambda: pipe.vocode(mel), args.repeats)
            rows["vocoder"] = {"baseline": control, "mixed": mix, "pcm": compare(mixed, fixed_pcm),
                               "baseline_windows": fixed_trace, "mixed_windows": details}
            persist("mixed", mixed, {"text": baseline["text"], **stats, "vocoder_trace": details})
        if args.wavenet:
            if len(features) != 1:
                raise RuntimeError("Expected exactly one target WaveNet call")
            npu = RKNNWaveNet(args.wavenet, args.library)
            try:
                (expected, _), control = measured(lambda: cpu(*features[0]), args.repeats)
                (actual, _), experiment = measured(lambda: npu(*features[0]), args.repeats)
                pipe.model.wns1 = npu
                wave, report, _ = pipe.synthesize(case["clauses"], 876)
                rows["wavenet"] = {"cpu": control, "npu": experiment, "s2_features": compare(actual, expected),
                                   "baseline_s2_ms": stats["s2_ms"], "npu_s2_ms": report["s2_ms"],
                                   "features_shape": list(expected.shape), "pcm": compare(wave, original)}
                persist("wavenet", wave, {"text": baseline["text"], **report})
            finally:
                npu.close()
    finally:
        pipe.close()
    save_json(args.output / "bench.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "request", "weights", "models", "dit-model", "library", "checkpoint",
                 "student-model", "student-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--buckets", nargs="+", type=int)
    parser.add_argument("--wavenet", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    run(parser.parse_args())
