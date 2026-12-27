"""Trace S1 on a forced token prefix with identical sampling noise on each backend."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v5turbo_s1 import BoardDecode, load_s1, prefill_input, raw, read_tokens
from AR.models.utils import logits_to_probs


def stats(reference, actual):
    delta = (actual - reference).float()
    return {"max_abs": delta.abs().max().item(),
            "relative_rmse": (delta.square().mean().sqrt() / reference.float().square().mean().sqrt()).item()}


def describe_sample(logits, history, noise, eos_blocked):
    scores = logits[:, :-1] if eos_blocked else logits
    penalized = history.long()
    changed = scores.gather(1, penalized)
    adjusted = scores.clone().scatter_(1, penalized, torch.where(changed < 0, changed * 1.35, changed / 1.35))
    boundary = adjusted.topk(16).values[0, 14:16].tolist()
    probs = logits_to_probs(scores.clone(), history, top_k=15, top_p=1.0, temperature=1.0, repetition_penalty=1.35)
    nonzero = probs.nonzero()[:, 1]
    choice = (probs / noise).argmax(dim=-1).item()
    return {"raw_argmax": scores.argmax().item(), "top_p": 1.0, "top_p_survivors_before_top_k": scores.shape[-1],
            "top_k_boundary_logits": boundary, "candidate_probabilities": {int(i): probs[0, i].item() for i in nonzero},
            "draw": choice, "draw_exponential": noise[0, choice].item()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--decode-model", type=Path, required=True)
    parser.add_argument("--decode-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=875)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, config = load_s1(args.weights)
    phones, prompt, tokens = read_tokens(args.tokens)
    if not 1 <= args.steps <= min(tokens.numel() - 1, 44):
        parser.error("Forced decode steps must fit both the target and the fixed cache")
    x, mask = prefill_input(model, phones, prompt)
    transformer = model.t2s_transformer
    causal_mask = torch.ones_like(mask).triu(1)
    cpu_h, cpu_k, cpu_v = transformer.process_prompt(x, mask)
    causal_h, causal_k, causal_v = transformer.process_prompt(x, causal_mask)
    board_h = raw(args.external, "board-hidden", (1, 1, x.shape[-1]))
    shape = (1, config["model"]["n_layer"], x.shape[1], x.shape[-1])
    board_k = list(raw(args.external, "board-keys", shape).unbind(1))
    board_v = list(raw(args.external, "board-values", shape).unbind(1))
    engine = BoardDecode(args.decode_library, args.decode_model, shape[1], shape[-1], 448)
    methods = {
        "cpu_s1": (cpu_h[:, -1:], list(cpu_k), list(cpu_v)),
        "cpu_causal_mask_only": (causal_h[:, -1:], causal_k, causal_v),
        "rknn_prefill_cpu_decode": (board_h, list(board_k), list(board_v)),
        "cpu_prefill_rknn_decode": (cpu_h[:, -1:], cpu_k, cpu_v),
        "rknn_prefill_rknn_decode": (board_h, board_k, board_v),
    }
    histories = (torch.cat((prompt, tokens[None, :step]), dim=-1) for step in range(args.steps + 1))
    torch.manual_seed(args.seed)
    history_with_noise = [
        (history, torch.empty((1, model.vocab_size - (step < 11))).exponential_(1))
        for step, history in enumerate(histories)
    ]
    logits_by_method = {}
    prefill_hidden = {}
    try:
        for name, (hidden, keys, values) in methods.items():
            use_board = name.endswith("_rknn_decode")
            if use_board:
                engine.reset(keys, values)
            prefill_hidden[name] = hidden.numpy().copy()
            logits = [model.ar_predict_layer(hidden[:, -1:]).reshape(1, -1)]
            for step in range(args.steps):
                pos = prompt.shape[1] + step
                embedding = model.ar_audio_embedding(tokens[None, step:step + 1])
                embedding = embedding * model.ar_audio_position.x_scale + model.ar_audio_position.alpha * model.ar_audio_position.pe[:, pos:pos + 1]
                if use_board:
                    hidden = engine.run(embedding)
                else:
                    hidden, keys, values = transformer.decode_next_token(embedding, keys, values)
                logits.append(model.ar_predict_layer(hidden).reshape(1, -1))
            logits_by_method[name] = logits
    finally:
        engine.close()
    reference = logits_by_method["cpu_s1"]
    data = {"seed": args.seed, "prefix_positions": x.shape[1], "forced_tokens": tokens[:args.steps].tolist(),
            "methods": {}}
    for name, logits in logits_by_method.items():
        rows = []
        for i, (step, (history, noise)) in enumerate(zip(logits, history_with_noise)):
            row = describe_sample(step, history, noise, i < 11)
            row["logit_error"] = stats(reference[i], step)
            rows.append(row)
        data["methods"][name] = {
            "prefill_hidden_error": stats(cpu_h[:, -1:], torch.from_numpy(prefill_hidden[name])),
            "steps": rows,
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "teacher.json").write_text(json.dumps(data, indent=2) + "\n")
    np.savez(args.output / "teacher-tensors.npz",
             **{f"hidden_{name}": v for name, v in prefill_hidden.items()},
             **{f"logits_{name}": torch.cat(v).numpy() for name, v in logits_by_method.items()},
             **{f"exponential_step_{i}": n.numpy() for i, (_, n) in enumerate(history_with_noise)})


if __name__ == "__main__":
    main()
