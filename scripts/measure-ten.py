"""Time the five acoustic variants on naturally ten-second D outputs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from v5turbo_s1_long import Pipeline

CASES = json.loads(Path(__file__).with_name("ten-inputs.json").read_text(encoding="utf-8"))
VARIANTS = {
    "control": ("dit-512", 2), "plain-one": ("dit-512", 1),
    "full-one": ("dit-full-one", 1), "half-two": ("dit-half-two", 2),
    "combined": ("dit-half-two", 2),
}


@torch.inference_mode()
def run(root, variant, output):
    torch.set_num_threads(4)
    base = root / "s1-independent"
    models = base / "variants"
    ref = base / "reference"
    graph, steps = VARIANTS[variant]
    combined = variant == "combined"
    pipe = Pipeline(SimpleNamespace(
        backend="rk3588", weights=root / "weights", speech_weights=root / "weights",
        reference_wav=ref / "ri05/Ri05_06_010.wav", reference_text=ref / "ri05/Ri05.txt",
        extra_references={"jsut": (ref / "jsut/reference.wav", ref / "jsut/reference.txt")},
        checkpoint=base / "checkpoints/d.pt", student_model=base / "rknn/d.rknn",
        student_library=root / "s1-students/libstudent.so", fixed_semantics=None,
        models=models, dit_model=models / (graph + ".rknn"), acoustic_library=models / "libacoustics.so",
        wavenet_model=models / "wavenet-2d.rknn" if combined else None,
        vocoder_buckets=(136, 408) if combined else None, dit_steps=steps,
        clause_s2=False, split_punctuation=True, duration_prior=None, duration_prior_weight=0.0,
        vocoder_overlap=26 if combined else 48, denorm_once=combined, audit=False,
    ))
    rows = []
    try:
        for iteration in range(4):
            for name, case in CASES.items():
                voice, text = case["reference"], case["text"]
                pipe.select_reference(None if voice == "ri05" else voice)
                _, row, _ = pipe.synthesize([text], 876)
                if row["duration_s"] != 10:
                    raise ValueError(f"{name} produced {row['duration_s']}s, expected 10s")
                if iteration:
                    row.pop("codes")
                    rows.append(dict(variant=variant, case=name, reference=voice, repeat=iteration, seed=876, **row))
                    print(variant, name, iteration, row["total_ms"], flush=True)
    finally:
        pipe.close()
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{variant}.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--root", type=Path, default=Path("runtime"))
    parser.add_argument("--out", type=Path, default=Path("build/ten"))
    args = parser.parse_args()
    run(args.root, args.variant, args.out)
