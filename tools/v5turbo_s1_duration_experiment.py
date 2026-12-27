"""Rebuild deployment-matched S1 data and render the duration ablation."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

from v5turbo_s1_student import valid_positions, warp_duration_targets
from v5turbo_s1_student_data import MAX_PHONES, read_jsonl, write_jsonl
from v5turbo_s1_student_run import batch_rows, get_prompt, loaded_student, save_json, validate, validate_rows


def read_clauses(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifests(args):
    from v5turbo_reference import phonemes
    from v5turbo_s1_long import s1_phrase_texts

    teacher = read_jsonl(args.teacher_data)
    kept = {row["id"]: row for row in read_jsonl(args.aligned_data)}
    heldout = []
    for case in args.cases:
        for index, text in enumerate(s1_phrase_texts(read_clauses(case), True)):
            phones = phonemes(text).flatten().tolist()
            if len(phones) > MAX_PHONES:
                raise ValueError(f"Held-out phrase exceeds the phone capacity: {text}")
            heldout.append({"id": f"{case.stem}:{index}", "text": text, "phones": phones, "split": "test"})
    reserved = {tuple(row["phones"]) for row in kept.values() if row["split"] != "train"}
    reserved.update(tuple(row["phones"]) for row in heldout)
    seen = set(reserved)
    stats = Counter()
    reuse, generated = [], []
    for row in teacher:
        if row["split"] != "train":
            continue
        texts = s1_phrase_texts([row["text"]], True)
        stats["source_train"] += 1
        stats["source_capped"] += int(row["hit_limit"])
        stats["source_with_phrase_changes"] += int(texts != [row["text"]])
        stats["capped_source_with_phrase_changes"] += int(row["hit_limit"] and texts != [row["text"]])
        for index, phrase in enumerate(texts):
            unchanged = texts == [row["text"]]
            if unchanged and row["hit_limit"]:
                stats["capped_without_deployment_split"] += 1
                continue
            phones = row["phones"] if unchanged else phonemes(phrase).flatten().tolist()
            if not 1 <= len(phones) <= MAX_PHONES:
                stats["phone_capacity"] += 1
                continue
            signature = tuple(phones)
            if signature in seen:
                stats["reserved_duplicate" if signature in reserved else "train_duplicate"] += 1
                continue
            seen.add(signature)
            if unchanged:
                reuse.append(kept[row["id"]])
            else:
                generated.append({"id": f"{row['id']}:{index}", "parent_id": row["id"], "author": row.get("author"),
                                  "text": phrase, "phones": phones, "split": "train", "parent_capped": row["hit_limit"]})
    original = list(kept.values())
    heldout_phones = {tuple(row["phones"]) for row in heldout}
    if any(tuple(row["phones"]) in heldout_phones for row in original):
        raise ValueError("A held-out phrase duplicates a row in the original dataset")
    stats.update(reused_train=len(reuse), relabel_train=len(generated), heldout_phrases=len(heldout))
    print(dict(stats), flush=True)
    write_jsonl(args.output / "relabel.jsonl", generated + heldout)
    write_jsonl(args.output / "reuse.jsonl", reuse + [row for row in original if row["split"] != "train"])
    save_json(args.output / "manifest.json", dict(stats))


def assemble(args):
    reuse = read_jsonl(args.output / "reuse.jsonl")
    labels = read_jsonl(args.output / "relabel-codes.jsonl")
    aligned = {row["id"]: row for row in read_jsonl(args.output / "relabel-aligned.jsonl")}
    manifest = read_jsonl(args.output / "relabel.jsonl")
    if {row["id"] for row in labels} != {row["id"] for row in manifest}:
        raise ValueError("Teacher distillation is incomplete")
    if set(aligned) != {row["id"] for row in labels if not row["hit_limit"]}:
        raise ValueError("Pseudo-alignment is incomplete")
    stats = Counter()
    recovered = set()
    train, heldout = [], []
    for row in labels:
        if row["hit_limit"]:
            stats[f"{row['split']}_still_capped"] += 1
            continue
        row = aligned[row["id"]]
        if row["split"] == "test":
            heldout.append(row)
        else:
            train.append(row)
            if row["parent_capped"]:
                stats["recovered_phrases"] += 1
                recovered.add(row["parent_id"])
    write_jsonl(args.output / "rebuilt.jsonl", reuse + train)
    write_jsonl(args.output / "heldout-phrases.jsonl", heldout)
    save_json(args.output / "assembly.json", dict(stats, recovered_parents=len(recovered),
                                                 train_rows=sum(row["split"] == "train" for row in reuse) + len(train),
                                                 heldout_aligned=len(heldout)))


@torch.inference_mode()
def evaluate_durations(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    prompt = get_prompt(args.reference, device)
    rows = read_jsonl(args.data)
    validate_rows(rows, MAX_PHONES)
    groups = {"all": rows, "under40": [row for row in rows if len(row["phones"]) < 40],
              "40orMore": [row for row in rows if len(row["phones"]) >= 40]}
    anchor = loaded_student(args.model[0][1], device)
    probes = []
    for start in range(0, len(rows), 24):
        batch = rows[start:start + 24]
        phones, refs, codes, lengths = batch_rows(batch, prompt, device)
        gold = pad_sequence([torch.tensor(row["durations"]) for row in batch], batch_first=True).to(device)
        predicted = anchor.predict_durations(phones, refs)
        warped, target = warp_duration_targets(codes, gold, predicted, lengths, 0.50, 2)
        probes.append((phones, refs, lengths, gold, codes, warped, target))
    total_probe_codes = sum(len(row["codes"]) for row in rows)
    result = {}
    for name, path in args.model:
        model = loaded_student(path, device)
        result[name] = {key: {"phrases": len(batch), **validate(model, batch, prompt, device, 4)}
                        for key, batch in groups.items() if batch}
        gold_correct = warp_correct = 0
        for phones, refs, lengths, gold, codes, warped, target in probes:
            valid = valid_positions(lengths, codes.shape[1])
            gold_output, _ = model.generate(phones, refs, lengths=lengths, durations=gold)
            warp_output, _ = model.generate(phones, refs, lengths=lengths, durations=warped)
            gold_correct += ((gold_output == codes) & valid).sum().item()
            warp_correct += ((warp_output == target) & valid).sum().item()
        result[name]["alignment_probe"] = {"teacher_duration_accuracy": gold_correct / total_probe_codes,
                                           "shared_warp_accuracy": warp_correct / total_probe_codes}
    save_json(args.output, result)


@torch.inference_mode()
def render(args):
    from v5turbo_reference import write_wav
    from v5turbo_s1_long import Pipeline

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = {path.stem: read_clauses(path) for path in args.cases}
    models = dict(args.model)
    if len(cases) != len(args.cases) or len(models) != len(args.model):
        raise ValueError("Case stems and model names must be unique")
    if "prior" in args.conditions and not args.prior:
        raise ValueError("Provide --prior to render with phone duration priors")
    rows = []
    pipeline = Pipeline(SimpleNamespace(backend="cuda", weights=args.weights, speech_weights=args.speech_weights,
                                        reference_wav=args.reference_wav, reference_text=args.reference_text,
                                        checkpoint=next(iter(models.values())), clause_s2=False, audit=False,
                                        vocoder_overlap=26, denorm_once=True, split_punctuation=True,
                                        duration_prior=args.prior, duration_prior_weight=0.35, fixed_semantics=None))
    prior = pipeline.duration_prior
    try:
        for name, checkpoint in models.items():
            pipeline.student = loaded_student(checkpoint, pipeline.device)
            for condition in args.conditions:
                pipeline.split_punctuation = condition != "coarse"
                pipeline.duration_prior = prior if condition == "prior" else None
                for case, clauses in cases.items():
                    output = args.output / f"{case}-{name}-{condition}"
                    pcm, stats, _ = pipeline.synthesize(clauses, args.seed)
                    output.mkdir(parents=True, exist_ok=True)
                    write_wav(output / f"seed-{args.seed}.wav", pcm)
                    save_json(output / "report.json", {"text": "".join(clauses), "case": case, "model": name,
                                                       "condition": condition, **stats})
                    rows.append({"case": case, "model": name, "condition": condition,
                                 "duration_s": stats["duration_s"], "rtf": stats["rtf"],
                                 "semantic_counts": stats["semantic_counts"]})
    finally:
        pipeline.close()
    save_json(args.output / "runs.json", rows)


def summarize(args):
    quality = json.loads((args.study / "quality.json").read_text(encoding="utf-8"))["results"]
    runs = json.loads((args.study / "wavs" / "runs.json").read_text(encoding="utf-8"))
    duration = json.loads((args.study / "heldout-durations.json").read_text(encoding="utf-8"))
    scores = {(row["case"], row["backend"]): row for row in quality}
    groups = defaultdict(list)
    for row in runs:
        label = f"{row['model']}-{row['condition']}"
        score = scores[row["case"], label]
        groups[label].append({**row, **score["phoneme_errors"],
                              "speaker_cosine": score["reference_speaker_cosine"], "asr_text": score["asr_text"],
                              "reference_text": score["target"]})

    def aggregate(rows):
        if not rows:
            return None
        fields = ("reference_units", "deletions", "substitutions", "insertions")
        result = {key: sum(row[key] for row in rows) for key in fields}
        errors = result["deletions"] + result["substitutions"] + result["insertions"]
        return {**result, "phoneme_error_rate": errors / result["reference_units"],
                "mean_duration_s": mean(row["duration_s"] for row in rows),
                "mean_speaker_cosine": mean(row["speaker_cosine"] for row in rows), "cases": len(rows)}

    repeated = {"anchor", "park", "library"}
    results = {name: {"all": aggregate(rows), "fresh": aggregate([r for r in rows if r["case"] not in repeated]),
                      "previous": aggregate([r for r in rows if r["case"] in repeated]), "rows": rows}
               for name, rows in groups.items()}
    save_json(args.output, {"speech_quality": results, "heldout_duration": duration})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    manifest = sub.add_parser("manifest")
    assemble_parser = sub.add_parser("assemble")
    synthesis = sub.add_parser("render")
    duration = sub.add_parser("durations")
    summary = sub.add_parser("summarize")
    for command in (manifest, assemble_parser, synthesis, duration, summary):
        command.add_argument("--output", type=Path, required=True)
    for name in ("teacher-data", "aligned-data"):
        manifest.add_argument(f"--{name}", type=Path, required=True)
    for command in (manifest, synthesis):
        command.add_argument("--cases", type=Path, nargs="+", required=True)
    for name in ("weights", "speech-weights", "reference-wav", "reference-text"):
        synthesis.add_argument(f"--{name}", type=Path, required=True)
    synthesis.add_argument("--prior", type=Path)
    synthesis.add_argument("--conditions", nargs="+", choices=("deployment", "coarse", "prior"), default=["deployment"])
    for command in (synthesis, duration):
        command.add_argument("--model", nargs=2, action="append", metavar=("NAME", "CHECKPOINT"), required=True)
    duration.add_argument("--data", type=Path, required=True)
    duration.add_argument("--reference", type=Path, required=True)
    duration.add_argument("--device", default="cuda")
    summary.add_argument("--study", type=Path, required=True)
    synthesis.add_argument("--seed", type=int, default=876)
    manifest.set_defaults(run=write_manifests)
    assemble_parser.set_defaults(run=assemble)
    duration.set_defaults(run=evaluate_durations)
    summary.set_defaults(run=summarize)
    synthesis.set_defaults(run=render)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
