"""Train, compare and synthesize speech with the two experimental S1 students."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from v5turbo_s1_student import (CODEBOOK, MASK, PAD, PHONE_PAD, Student, duration_boundaries,
                                interior_boundaries, valid_positions)


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def batch_rows(rows, prompt, device):
    phones = pad_sequence([torch.tensor(row["phones"]) for row in rows], batch_first=True, padding_value=PHONE_PAD)
    codes = pad_sequence([torch.tensor(row["codes"]) for row in rows], batch_first=True, padding_value=PAD)
    lengths = torch.tensor([len(row["codes"]) for row in rows])
    prompt_batch = prompt.expand(len(rows), -1)
    if any("prompt_codes" in row for row in rows):
        fallback = prompt[0].cpu().tolist()
        refs = [torch.tensor(row.get("prompt_codes", fallback)) for row in rows]
        prompt_batch = pad_sequence(refs, batch_first=True, padding_value=CODEBOOK).to(device)
    return phones.to(device), prompt_batch, codes.to(device), lengths.to(device)


def get_prompt(path, device):
    with np.load(path, allow_pickle=False) as source:
        return torch.from_numpy(source["reference_tokens"].astype(np.int64)).reshape(1, -1).to(device)


def validate_rows(rows, maximum, require_durations=True):
    for row in rows:
        if not 1 <= len(row["phones"]) <= 128 or not 1 <= len(row["codes"]) <= maximum:
            raise ValueError(f"Input out of range in {row['id']}")
        if min(row["codes"]) < 0 or max(row["codes"]) >= CODEBOOK:
            raise ValueError(f"Invalid VQ code in {row['id']}")
        if min(row["phones"]) < 0 or max(row["phones"]) >= PHONE_PAD:
            raise ValueError(f"Invalid phone ID in {row['id']}")
        durations = row.get("durations")
        if require_durations and (durations is None or min(durations, default=-1) < 0
                                  or len(durations) != len(row["phones"]) or sum(durations) != len(row["codes"])):
            raise ValueError(f"Invalid phone durations in {row['id']}")


@torch.inference_mode()
def validate(model, valid_rows, prompt, device, steps):
    model.eval()
    track_boundaries = not model.cross and all("durations" in row for row in valid_rows)
    correct, total, length_error, bias = 0, 0, 0, 0
    boundary_error, boundaries = 0.0, 0
    ce_sum = 0.0
    for start in range(0, len(valid_rows), 24):
        rows = valid_rows[start:start + 24]
        phones, prompt_batch, target, lengths = batch_rows(rows, prompt, device)
        predicted, _ = model.generate(phones, prompt_batch, steps=steps, lengths=lengths)
        _, _, estimated = model.prepare(phones, prompt_batch)
        frame, mask, _, memory = model._prepare_inputs(phones, prompt_batch, lengths, None)
        tokens = torch.full_like(mask, MASK, dtype=torch.long).masked_fill(~mask, PAD)
        logits = model.decode(frame, mask, tokens, memory)
        ce_sum += torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), target, ignore_index=PAD, reduction="sum").item()
        correct += ((predicted == target) & valid_positions(lengths, target.shape[1])).sum().item()
        total += lengths.sum().item()
        length_error += (estimated - lengths).abs().sum().item()
        bias += (estimated - lengths).sum().item()
        if track_boundaries:
            target_durations = pad_sequence([torch.tensor(row["durations"]) for row in rows], batch_first=True).to(device)
            predicted = duration_boundaries(model.predict_durations(phones, prompt_batch), lengths)
            mask = interior_boundaries(phones)
            boundary_error += ((predicted - target_durations.cumsum(-1)).abs() * mask).sum().item()
            boundaries += mask.sum().item()
    result = {"oracle_length_token_accuracy": correct / total, "predicted_length_mae": length_error / len(valid_rows),
              "predicted_length_bias": bias / len(valid_rows), "validation_full_mask_ce": ce_sum / total}
    if boundaries:
        result["oracle_length_boundary_mae_frames"] = boundary_error / boundaries
    return result


def train(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if min(args.steps, args.batch, args.validate_every) < 1:
        raise ValueError("Steps, batch size and validation interval must be positive")
    if not (0 <= args.boundary_weight < float("inf") and 0 <= args.duration_warp_strength <= 1
            and args.duration_warp_max_shift >= 1):
        raise ValueError("Duration controls require finite nonnegative weights, warp strength in [0, 1], and positive shift")
    if (args.boundary_weight or args.duration_warp_strength) and args.mode == "masked_cross":
        raise ValueError("Duration controls require the phone-level Length Regulator")
    rows = read_rows(args.data)
    train_rows = [row for row in rows if row["split"] == "train"]
    valid_rows = [row for row in rows if row["split"] == "valid"]
    if not train_rows or not valid_rows:
        raise ValueError("Expected nonempty training and validation splits")
    config = {"mode": args.mode, "width": args.width, "layers": args.layers, "max_frames": 128}
    validate_rows(rows, config["max_frames"], require_durations=args.mode != "masked_cross")
    model = Student(**config).to(device)
    step_offset = 0
    if args.init:
        initial = torch.load(args.init, map_location=device, weights_only=True)
        if config != initial["config"]:
            raise ValueError("Initial checkpoint architecture differs from the requested model")
        model.load_state_dict(initial["state"])
        step_offset = initial["validation"]["step"]
    params = sum(p.numel() for p in model.parameters())
    args.output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    prompt = get_prompt(args.reference, device)
    rng = random.Random(args.seed)
    batches = defaultdict(list)
    for row in train_rows:
        batch_length = row.get("batch_length", len(row["codes"]))
        batches[(batch_length - 1) // 16].append(row)
    buckets = list(batches.values())
    bucket_sizes = [len(bucket) for bucket in buckets]
    best = float("-inf")
    history = []
    start_time = perf_counter()
    duration_controls = {"boundary_weight": args.boundary_weight, "duration_warp_strength": args.duration_warp_strength,
                         "duration_warp_max_shift": args.duration_warp_max_shift}
    print(json.dumps({"params": params, "train_rows": len(train_rows), "valid_rows": len(valid_rows), **config}), flush=True)
    accum = 0.0
    for index in range(args.steps + 1):
        if index:
            model.train()
            bucket = rng.choices(buckets, weights=bucket_sizes)[0]
            batch = rng.sample(bucket, min(args.batch, len(bucket)))
            phones, refs, codes, lengths = batch_rows(batch, prompt, device)
            durations = None
            if not model.cross:
                durations = pad_sequence([torch.tensor(row["durations"]) for row in batch], batch_first=True).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, _ = model.loss(phones, refs, codes, durations, lengths, **duration_controls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * min(1, index / 100) * (1 - 0.75 * index / args.steps)
            optimizer.step()
            accum += loss.detach().item()
        if index % args.validate_every and index != args.steps:
            continue
        metrics = validate(model, valid_rows, prompt, device, steps=4)
        updates = index - (history[-1]["updates"] if history else 0)
        metrics.update(step=step_offset + index, updates=index, elapsed_s=perf_counter() - start_time,
                       training_loss=accum / updates if updates else None)
        accum = 0.0
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        state = {"config": config, "state": model.state_dict(), "params": params, "validation": metrics}
        for filename in ["last.pt"] + ([f"step-{step_offset + index}.pt"] if args.snapshots else []):
            path = args.output / filename
            temp = path.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(path)
        if metrics["oracle_length_token_accuracy"] > best:
            torch.save(state, args.output / "best.pt")
            best = metrics["oracle_length_token_accuracy"]
        save_json(args.output / "training.json", {"config": config, "params": params,
                  "initial_checkpoint": str(args.init) if args.init else None,
                  "data": str(args.data), "peak_lr": args.lr, "seed": args.seed, "batch": args.batch,
                  **duration_controls,
                  "train_rows": len(train_rows), "validation_rows": len(valid_rows), "history": history})


def loaded_student(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model = Student(**state["config"]).to(device).eval()
    model.load_state_dict(state["state"])
    return model


def planned_runs(args, rows, device):
    prompt = get_prompt(args.reference, device)
    duration_model = None
    if args.duration_source == "shared":
        duration_model = loaded_student(args.duration_checkpoint, device)
    for path in args.checkpoints:
        model = loaded_student(path, device)
        rounds = [1] if model.mode == "onepass" else args.rounds
        for steps in rounds:
            for row in rows:
                phones, refs, _, length = batch_rows([row], prompt, device)
                override = length if args.oracle_length else None
                durations = None
                if args.duration_source == "teacher":
                    validate_rows([row], model.max_frames)
                    durations = torch.tensor([row["durations"]], device=device)
                elif duration_model is not None:
                    durations = duration_model.predict_durations(phones, refs)
                yield model, steps, row, phones, refs, override, durations


def picked_rows(args):
    rows = read_rows(args.data)
    demos = [row for row in rows if row["split"] == "demo"]
    if args.examples:
        names = set(args.examples)
        chosen = [row for row in rows if row["id"] in names]
        if len(chosen) != len(names):
            raise ValueError("Unknown example ID")
        return chosen
    return demos


@torch.inference_mode()
def bench(args):
    torch.set_num_threads(args.threads)
    if args.repeats < 1:
        raise ValueError("At least one timed request is required")
    device = torch.device(args.device)
    results = []
    rows = picked_rows(args)
    decoder, active = None, None
    if bool(args.rknn_library) != bool(args.rknn_models) or (args.rknn_library and device.type != "cpu"):
        raise ValueError("RKNN needs both paths and CPU host execution")
    try:
        for model, steps, row, phones, refs, override, durations in planned_runs(args, rows, device):
            if args.rknn_library and model is not active:
                from v5turbo_s1_student_rknn import RKNNDecoder

                if decoder is not None:
                    decoder.close()
                    decoder = None
                path = args.rknn_models / f"{model.mode}-{args.rknn_frames}.rknn"
                decoder = RKNNDecoder(args.rknn_library, path, model, args.rknn_frames, args.rknn_text_frames)
                active = model
            times = []
            for iteration in range(args.repeats + 3):
                start = perf_counter()
                codes, count = model.generate(phones, refs, steps, override, decoder=decoder, durations=durations)
                tail = codes[0, :int(count[0])].tolist()
                elapsed = (perf_counter() - start) * 1000
                if iteration >= 3:
                    times.append(elapsed)
            result = {"example": row["id"], "text": row["text"], "mode": model.mode, "steps": steps,
                      "phone_count": len(row["phones"]), "teacher_count": len(row["codes"]),
                      "student_count": len(tail), "codes": tail, "ms": times, "p50_ms": median(times)}
            if decoder is not None:
                frame, valid, _, memory = model._prepare_inputs(phones, refs, override, durations)
                initial = torch.full(valid.shape, CODEBOOK, dtype=torch.long)
                expected = model.decode(frame, valid, initial, memory)
                actual = decoder(frame, valid, initial, memory)
                result["first_pass_relative_rmse"] = ((actual - expected).norm() / expected.norm()).item()
                result["first_pass_top1_agreement"] = (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()
            print(json.dumps(result, ensure_ascii=False), flush=True)
            results.append(result)
    finally:
        if decoder is not None:
            decoder.close()
    save_json(args.output, {"device": str(device), "threads": args.threads, "rknn_frames": args.rknn_frames if args.rknn_library else None,
                            "oracle_length": args.oracle_length, "results": results})


def validate_checkpoint(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    rows = [row for row in read_rows(args.data) if row["split"] == args.split]
    if not rows:
        raise ValueError(f"No examples in split {args.split}")
    prompt = get_prompt(args.reference, device)
    results = {}
    for path in args.checkpoints:
        model = loaded_student(path, device)
        modes = [1] if model.mode == "onepass" else args.rounds
        for steps in modes:
            results[f"{model.mode}{steps}"] = validate(model, rows, prompt, device, steps)
    save_json(args.output, results)
    print(json.dumps(results), flush=True)


@torch.inference_mode()
def synth(args):
    from v5turbo_baseline import load_sovits, load_vocoder, vocoder_input
    from v5turbo_integrated import reference_audio
    from v5turbo_reference import V5_TEMPERATURE, conditioning, write_wav

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_sovits(args.sovits, torch.device("cpu"), torch.float32)
    _, ref_codes, ref = reference_audio(args, model)
    canonical = get_prompt(args.reference, torch.device("cpu"))
    torch.testing.assert_close(ref_codes.reshape(1, -1), canonical, rtol=0, atol=0)
    model.to(device)
    ref = tuple(tensor.to(device) for tensor in ref)
    dit = model.cfm.estimator
    vocoder = load_vocoder(args.sovits).to(device).eval()
    rows = picked_rows(args)

    def render(row, backend, codes, timing):
        # Keep the reference tail and noise convention from the fixed-512 DiT replay.
        phones = torch.tensor(row["phones"], device=device)[None]
        prompt, text, lengths, cache, _, reference = conditioning(model, codes.to(device).reshape(1, 1, -1), phones, *ref)
        x = torch.from_numpy(np.random.default_rng(args.seed).standard_normal(prompt.shape, dtype=np.float32)).to(device)
        x *= V5_TEMPERATURE
        if args.shared_target_noise:
            x[..., reference:] = x[..., :x.shape[-1] - reference].clone()
        x[..., :reference] = 0
        for value in torch.arange(args.dit_steps, dtype=torch.float32, device=device) / args.dit_steps:
            velocity, _, _ = dit(x, prompt, lengths, value[None], text0=text, infer=True, static_cache=cache)
            x.add_(velocity.transpose(2, 1) / args.dit_steps)
            x[..., :reference] = 0
        pcm = vocoder(vocoder_input(x[..., reference:].contiguous())).cpu().numpy()
        directory = args.output / f"ex{row['id']}-{backend}"
        directory.mkdir(parents=True, exist_ok=True)
        write_wav(directory / f"seed-{args.seed}.wav", pcm)
        save_json(directory / "report.json", {"text": row["text"], "id": row["id"], "teacher_count": len(row["codes"]),
                  "student_count": codes.numel(), "s1_ms": timing, "dit_steps": args.dit_steps,
                  "oracle_length": args.oracle_length, "duration_source": args.duration_source,
                  "duration_s": pcm.size / 48000, "codes": codes.flatten().tolist()})

    if not args.skip_teacher:
        for row in rows:
            render(row, args.target_label, torch.tensor(row["codes"]), None)
    for student, steps, row, phones, refs, override, durations in planned_runs(args, rows, device):
        start = perf_counter()
        codes, count = student.generate(phones, refs, steps, override, durations=durations)
        tail = codes[0, :int(count[0])]
        render(row, f"{student.mode}{steps}", tail, (perf_counter() - start) * 1000)
        print(f"Rendered {row['id']} {student.mode}{steps}, codes={tail.numel()}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", type=Path, required=True)
    shared.add_argument("--reference", type=Path, required=True)
    shared.add_argument("--output", type=Path, required=True)
    shared.add_argument("--device", default="cuda")
    shared.add_argument("--threads", type=int, default=4)
    trainer = commands.add_parser("train", parents=[shared])
    trainer.add_argument("--mode", choices=("onepass", "masked", "masked_cross"), required=True)
    trainer.add_argument("--init", type=Path, help="Initialize weights from a previous run and start a new optimizer")
    trainer.add_argument("--snapshots", action="store_true")
    trainer.add_argument("--width", type=int, default=192)
    trainer.add_argument("--layers", type=int, default=4)
    trainer.add_argument("--steps", type=int, default=4000)
    trainer.add_argument("--batch", type=int, default=48)
    trainer.add_argument("--lr", type=float, default=4e-4)
    trainer.add_argument("--seed", type=int, default=876)
    trainer.add_argument("--validate-every", type=int, default=400)
    trainer.add_argument("--boundary-weight", type=float, default=0.0,
                         help="Weight of the cumulative phone boundary loss on the Teacher frame grid")
    trainer.add_argument("--duration-warp-strength", type=float, default=0.0,
                         help="Fraction of the predicted boundary displacement used with phone-local code remapping")
    trainer.add_argument("--duration-warp-max-shift", type=int, default=2,
                         help="Maximum displacement of each perturbed phone boundary, in semantic frames")
    trainer.set_defaults(run=train)
    evaluation = argparse.ArgumentParser(add_help=False)
    evaluation.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    evaluation.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 4])
    evaluation.add_argument("--examples", nargs="+")
    evaluation.add_argument("--oracle-length", action="store_true")
    intervention = argparse.ArgumentParser(add_help=False)
    intervention.add_argument("--duration-source", choices=("model", "teacher", "shared"), default="model")
    intervention.add_argument("--duration-checkpoint", type=Path)
    benchmark = commands.add_parser("bench", parents=[shared, evaluation, intervention])
    benchmark.add_argument("--repeats", type=int, default=12)
    benchmark.add_argument("--rknn-library", type=Path)
    benchmark.add_argument("--rknn-models", type=Path)
    benchmark.add_argument("--rknn-frames", type=int, choices=(64, 128), default=128)
    benchmark.add_argument("--rknn-text-frames", type=int, choices=(64, 128), default=64)
    benchmark.set_defaults(run=bench)
    verify = commands.add_parser("validate", parents=[shared, evaluation])
    verify.add_argument("--split", choices=("valid", "test", "demo"), default="valid")
    verify.set_defaults(run=validate_checkpoint)
    speech = commands.add_parser("synth", parents=[shared, evaluation, intervention])
    for name in ("weights", "sovits", "reference-wav", "reference-text"):
        speech.add_argument(f"--{name}", type=Path, required=True)
    speech.add_argument("--seed", type=int, default=876)
    speech.add_argument("--dit-steps", type=int, choices=(2, 4), default=4)
    speech.add_argument("--skip-teacher", action="store_true")
    speech.add_argument("--target-label", choices=("teacher", "recorded"), default="teacher")
    speech.add_argument("--shared-target-noise", action="store_true")
    speech.set_defaults(run=synth)
    args = p.parse_args()
    if hasattr(args, "duration_source") and (args.duration_source == "shared") != bool(args.duration_checkpoint):
        p.error("Use --duration-checkpoint with --duration-source shared")
    args.run(args)


if __name__ == "__main__":
    main()
