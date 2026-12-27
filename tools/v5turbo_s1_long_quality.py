"""Test length, alignment and phrase splitting while replaying the same acoustic path."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from v5turbo_reference import phonemes, write_wav
from v5turbo_s1_long import Pipeline, split_at_s1_commas
from v5turbo_s1_student import PHONE_PAD, blend_phone_durations


def phone_prior(data):
    totals, counts = defaultdict(float), defaultdict(int)
    with data.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == "train":
                for phone, duration in zip(row["phones"], row["durations"], strict=True):
                    totals[phone] += duration
                    counts[phone] += 1
    average = sum(totals.values()) / sum(counts.values())
    return {phone: (totals[phone] + 2 * average) / (count + 2) for phone, count in counts.items()}, average


def allocate(native, target, cap):
    """Use proportional integer lengths with the same total frame budget."""
    ideal = [n * target / sum(native) for n in native]
    lengths = [max(1, min(cap, int(n))) for n in ideal]
    while sum(lengths) != target:
        places = [i for i, n in enumerate(lengths) if (n < cap if sum(lengths) < target else n > 1)]
        if not places:
            raise ValueError("Requested total cannot fit in these semantic segments")
        if sum(lengths) < target:
            lengths[max(places, key=lambda i: ideal[i] - lengths[i])] += 1
        else:
            lengths[max(places, key=lambda i: lengths[i] - ideal[i])] -= 1
    return lengths


def segment_inputs(pipeline, text):
    encoded = [phonemes(part.rstrip("、，")).to(pipeline.device) for part in text]
    return [(p, pipeline.student.predict_durations(p, pipeline.ref_codes)[0]) for p in encoded]


def inferred_lengths(pipeline, inputs):
    return [min(pipeline.student.max_frames - 1, max(1, round(weights.sum().item()))) for _, weights in inputs]


def generate(pipeline, inputs, lengths, durations=None, rounds=4):
    chunks = []
    for i, ((phones, _), count) in enumerate(zip(inputs, lengths, strict=True)):
        override = torch.tensor([count], device=pipeline.device)
        mass = durations[i].unsqueeze(0) if durations is not None else None
        codes, _ = pipeline.student.generate(phones, pipeline.ref_codes, steps=rounds, lengths=override, durations=mass)
        chunks.append(codes.flatten().tolist())
    return chunks


def teacher_vectors(pipeline, inputs, rows):
    vectors = []
    for (phones, _), row in zip(inputs, rows, strict=True):
        if phones.flatten().tolist() != row["phones"]:
            raise ValueError("Teacher durations do not match the actual S1 phones")
        vectors.append(torch.tensor(row["durations"], device=pipeline.device, dtype=torch.float32))
    return vectors


def duration_errors(inputs, targets, vectors):
    checks = []
    for (phones, weights), length, gold in zip(inputs, targets, vectors, strict=True):
        estimated = weights.cumsum(0) / weights.sum() * length
        reference = gold.cumsum(0) / gold.sum() * length
        frame = torch.arange(length, device=weights.device, dtype=torch.float32) + 0.5
        e = (frame[:, None] >= estimated).sum(-1)
        g = (frame[:, None] >= reference).sum(-1)
        checks.append({"phone_count": phones.numel(), "target_length": length,
                       "teacher_length": int(gold.sum()), "raw_predicted_length": weights.sum().item(),
                       "same_phone_slots": int((e == g).sum()),
                       "phone_boundary_mae_frames": (estimated[:-1] - reference[:-1]).abs().mean().item()})
    return checks


def plan(pipeline, cases, prior, alignments):
    def regularized(inputs):
        return [blend_phone_durations(weights[None], phones, prior, 0.35)[0] for phones, weights in inputs]

    for case, clauses in cases.items():
        base = segment_inputs(pipeline, clauses)
        natural = inferred_lengths(pipeline, base)
        ordinary = generate(pipeline, base, natural)
        yield case, "student", clauses, ordinary, {"lengths": natural}
        smaller = split_at_s1_commas(clauses)
        sub = segment_inputs(pipeline, smaller)
        shorter_lengths = inferred_lengths(pipeline, sub)
        matched = allocate(shorter_lengths, sum(natural), pipeline.student.max_frames - 1)
        yield case, "short", smaller, generate(pipeline, sub, matched), {
            "lengths": matched, "natural_chunk_lengths": shorter_lengths}
        yield case, "shortnative", smaller, generate(pipeline, sub, shorter_lengths), {"lengths": shorter_lengths}
        yield case, "shortprior", smaller, generate(pipeline, sub, shorter_lengths, regularized(sub)), {
            "lengths": shorter_lengths}
        if case == "anchor":
            yield case, "round8", clauses, generate(pipeline, base, natural, rounds=8), {"lengths": natural}

        yield case, "prior", clauses, generate(pipeline, base, natural, regularized(base)), {"lengths": natural}
        if case != "anchor":
            continue

        rows = [alignments[str(i)] for i in range(4)]
        gold = teacher_vectors(pipeline, base, rows)
        yield case, "aligned", clauses, generate(pipeline, base, natural, gold), {
            "lengths": natural, "duration_errors": duration_errors(base, natural, gold)}
        yield case, "hybridlast", clauses, [*ordinary[:-1], rows[-1]["codes"]], {
            "lengths": [*natural[:-1], len(rows[-1]["codes"])]}

        left, right = clauses[-1].split("、", 1)
        five = [*clauses[:-1], left + "、", right]
        enc = segment_inputs(pipeline, five)
        rows = [alignments[str(i)] for i in (0, 1, 2, 4, 5)]
        gold = teacher_vectors(pipeline, enc, rows)
        measured = inferred_lengths(pipeline, enc)
        lengths = [len(row["codes"]) for row in rows]
        if any(n >= pipeline.student.max_frames for n in lengths):
            raise ValueError(f"The five-segment Teacher lengths do not fit: {lengths}")
        yield case, "five", five, generate(pipeline, enc, measured), {"lengths": measured}
        yield case, "fivetotal", five, generate(pipeline, enc, lengths), {"lengths": lengths}
        yield case, "fivealigned", five, generate(pipeline, enc, lengths, gold), {
            "lengths": lengths, "duration_errors": duration_errors(enc, lengths, gold)}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "weights", "speech-weights", "reference-wav", "reference-text",
                "anchor", "park", "library", "alignments", "training-data", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    args = p.parse_args()
    args.backend = "cuda"
    args.clause_s2 = False
    args.audit = False
    args.vocoder_overlap = 26
    args.denorm_once = True
    args.fixed_semantics = None
    args.split_punctuation = False
    args.duration_prior = None
    args.duration_prior_weight = 0.35
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = {key: getattr(args, key).read_text(encoding="utf-8").splitlines()
             for key in ("anchor", "park", "library")}
    alignments = {row["id"]: row for line in args.alignments.read_text().splitlines() if (row := json.loads(line))}
    prior, mean_duration = phone_prior(args.training_data)
    pipeline = Pipeline(args)
    values = torch.full((PHONE_PAD + 1,), mean_duration, device=pipeline.device)
    for phone, duration in prior.items():
        values[phone] = duration
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "phone-duration-prior.json").write_text(json.dumps(
        {"phones": prior, "default": mean_duration}, indent=2) + "\n")
    evaluations = []
    try:
        for case, arm, segments, chunks, metadata in plan(pipeline, cases, values, alignments):
            text = "".join(cases[case])
            assert "".join(segments) == text
            manifest = {"source": f"long quality diagnosis {arm}", "text": text, "clauses": cases[case],
                        "s1_segments": segments, "reference_tokens_sha256": pipeline.ref_digest, "chunks": chunks}
            pipeline.fixed_semantics = manifest
            pcm, report, _ = pipeline.synthesize(cases[case], 876)
            directory = args.output / f"{case}-{arm}"
            directory.mkdir(parents=True, exist_ok=True)
            write_wav(directory / "seed-876.wav", pcm)
            (directory / "semantics.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            (directory / "report.json").write_text(json.dumps(
                {"text": text, "s1_segments": segments, **metadata, **report}, ensure_ascii=False, indent=2) + "\n")
            evaluations.append({"case": case, "arm": arm, "duration_s": report["duration_s"],
                                "semantic_counts": report["semantic_counts"]})
            print(json.dumps(evaluations[-1]), flush=True)
    finally:
        pipeline.close()
    (args.output / "runs.json").write_text(json.dumps(evaluations, indent=2) + "\n")


if __name__ == "__main__":
    main()
