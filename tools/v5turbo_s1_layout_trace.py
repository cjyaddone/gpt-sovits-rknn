"""Generate and compare a teacher-forced S1 Decode trace for the bound I/O runner."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v5turbo_s1 import load_s1, prefill_input, read_tokens
from v5turbo_s1_teacher import describe_sample, stats


def export(directory, model, tokens_path, count):
    phones, prompt, target = read_tokens(tokens_path)
    if not 2 <= count <= target.numel():
        raise ValueError("Choose at least two steps within the provided target")
    embedded, mask = prefill_input(model, phones, prompt)
    transformer = model.t2s_transformer
    _, keys, values = transformer.process_prompt(embedded, mask)
    position = model.ar_audio_position
    start = prompt.shape[1]
    vectors = model.ar_audio_embedding(target[None, :count]) * position.x_scale
    vectors = vectors + position.alpha * position.pe[:, start:start + count]
    outcomes = {"hidden": [], "keys": [], "values": [], "logits": []}
    for step in range(count):
        h, keys, values = transformer.decode_next_token(vectors[:, step:step + 1], keys, values)
        outcomes["hidden"].append(h.flatten())
        outcomes["keys"].append(torch.stack([v[0, -1] for v in keys]))
        outcomes["values"].append(torch.stack([v[0, -1] for v in values]))
        outcomes["logits"].append(model.ar_predict_layer(h).flatten())
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "cpu-trace.npz", **{name: torch.stack(rows).numpy() for name, rows in outcomes.items()},
             prompt=prompt.numpy(), target=target.numpy(), prefix_length=embedded.shape[1])
    vectors[:, :1].numpy().astype("<f4", copy=False).tofile(directory / "embedded.f32")
    vectors[:, 1:].numpy().astype("<f4", copy=False).tofile(directory / "trace-next.f32")


def compare(directory, reference_path, model, seed):
    with np.load(reference_path, allow_pickle=False) as reference:
        actual = {}
        expected = {name: torch.from_numpy(reference[name]) for name in ("hidden", "keys", "values", "logits")}
        for name in ("hidden", "keys", "values"):
            values = np.fromfile(directory / f"trace-{name}.f32", dtype="<f4").reshape(expected[name].shape)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite traced output {name}")
            actual[name] = torch.from_numpy(values)
        actual["logits"] = model.ar_predict_layer(actual["hidden"])
        overall = {name: stats(expected[name], actual[name]) for name in expected}
        prompt = torch.from_numpy(reference["prompt"])
        target = torch.from_numpy(reference["target"])
        count = actual["logits"].shape[0]
        torch.manual_seed(seed)
        torch.empty((1, model.vocab_size - 1)).exponential_(1)  # Draw for the prefill output.
        detail = []
        for i in range(count):
            history = torch.cat((prompt, target[None, :i + 1]), dim=1)
            eos_blocked = i + 1 < 11
            noise = torch.empty((1, model.vocab_size - eos_blocked)).exponential_(1)
            a, b = [describe_sample(v["logits"][i:i + 1], history, noise, eos_blocked) for v in (expected, actual)]
            detail.append({
                "decode_step": i + 1,
                "valid_history": int(reference["prefix_length"]) + i,
                "error": {name: stats(expected[name][i], actual[name][i]) for name in expected},
                "top_k_set_equal": a["candidate_probabilities"].keys() == b["candidate_probabilities"].keys(),
                "reference_draw": a["draw"], "board_draw": b["draw"],
            })
    result = {"seed": seed, "overall": overall, "steps": detail}
    (directory / "trace-report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"overall": overall, "sampling_matches": sum(x["reference_draw"] == x["board_draw"] for x in detail),
                      "steps": count}))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "compare"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--steps", type=int, default=11)
    parser.add_argument("--seed", type=int, default=875)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, _ = load_s1(args.weights)
    if args.command == "export":
        if not args.tokens:
            parser.error("export requires --tokens")
        export(args.output, model, args.tokens, args.steps)
    else:
        if not args.reference:
            parser.error("compare requires --reference")
        compare(args.output, args.reference, model, args.seed)


if __name__ == "__main__":
    main()
