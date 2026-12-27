"""Freeze, label and evaluate independent Japanese S1 test cases."""

import argparse
import hashlib
import json
import random
import re
import shutil
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import numpy as np
import torch

from v5turbo_s1_student_data import MAX_CODES, MAX_PHONES, align, distill, read_jsonl, write_jsonl
from v5turbo_s1_student import duration_boundaries, warp_duration_targets
from v5turbo_s1_student_run import get_prompt, loaded_student, save_json


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_key(text):
    return "".join(character for character in unicodedata.normalize("NFKC", text) if character.isalnum())


def locked(root):
    manifest = json.loads((root / "lock.json").read_text(encoding="utf-8"))
    for relative, digest in manifest["assets"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Locked asset changed: {relative}")
    return manifest


def lock(args):
    from v5turbo_s1_long import s1_phrase_texts
    from v5turbo_reference import phonemes
    from v5turbo_s1_student_real import audio

    if (args.output / "lock.json").exists():
        raise ValueError("This test set is already locked. Choose a new directory for a new cohort.")
    source = {str(row["id"]): row for row in read_jsonl(args.parents)}
    training = [row for row in read_jsonl(args.rebuilt) if row["split"] == "train"]
    parent_ids = {str(row.get("parent_id", row["id"])) for row in training}
    if not parent_ids <= source.keys():
        raise ValueError("Some rebuilt rows have no original parent sentence")
    other = [row for path in args.exclude for row in read_jsonl(path)]
    previous = [[line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                for path in args.previous]
    excluded_ids = set(source) | {str(row["id"]) for row in other} | {"BASIC5000_0002"}
    # Use original parents and earlier development texts, then check pieces and phone IDs as separate guards.
    excluded_texts = {text_key(row["text"]) for row in [*source.values(), *training, *other]}
    excluded_phones = {tuple(row["phones"]) for row in [*source.values(), *training, *other]}
    for clauses in previous:
        excluded_texts.add(text_key("".join(clauses)))
        for phrase in s1_phrase_texts(clauses, True):
            excluded_texts.add(text_key(phrase))
            excluded_phones.add(tuple(phonemes(phrase).flatten().tolist()))
    for row in source.values():
        for fragment in re.split(r"[、，。！？!?]", row["text"]):
            if fragment.strip():
                excluded_texts.add(text_key(fragment))

    selected_keys, selected_ids = set(), set()
    rejected = Counter()
    cases = []

    def accept(identifier, clauses, cohort, **extra):
        phrases = s1_phrase_texts(clauses, True)
        full = "".join(clauses)
        originals = {text_key(full), *(text_key(clause) for clause in clauses), *(text_key(phrase) for phrase in phrases)}
        phone_lists = [phonemes(phrase).flatten().tolist() for phrase in phrases]
        sentence_signatures = {tuple(phonemes(text).flatten().tolist()) for text in [full, *clauses]}
        sentence_signatures.update(tuple(phones) for phones in phone_lists)
        if identifier in excluded_ids or identifier in selected_ids:
            rejected["source_id"] += 1
        elif originals & (excluded_texts | selected_keys):
            rejected["normalized_text"] += 1
        elif sentence_signatures & excluded_phones:
            rejected["phone_match"] += 1
        elif any(not 1 <= len(phones) <= MAX_PHONES for phones in phone_lists):
            rejected["phone_capacity"] += 1
        else:
            selected_keys.update(originals)
            selected_ids.add(identifier)
            cases.append(dict(id=identifier, clauses=clauses, phrases=phrases, phones=phone_lists, cohort=cohort, **extra))
            return True
        return False

    for identifier, clauses in json.loads(args.authored.read_text(encoding="utf-8")).items():
        if not accept(identifier, clauses, "authored-long"):
            raise ValueError(f"Authored case {identifier} failed isolation: {dict(rejected)}")

    references, assets = {}, {}
    for name, wav, transcript, prompt in args.reference:
        refs = {}
        for key, path in (("wav", wav), ("text", transcript), ("prompt", prompt)):
            destination = args.output / "reference" / name / Path(path).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            refs[key] = str(destination.relative_to(args.output))
            assets[refs[key]] = sha256(destination)
        references[name] = refs
    if len(references) < 2:
        raise ValueError("At least two independent reference speakers are required")

    with zipfile.ZipFile(args.archive) as archive:
        index, = [name for name in archive.namelist() if name.endswith("/basic5000/transcript_utf8.txt")]
        base = index.rsplit("/", 1)[0]
        candidates = sorted(line.split(":", 1) for line in archive.read(index).decode("utf-8-sig").splitlines() if ":" in line)
        random.Random(args.selection_seed).shuffle(candidates)
        count = Counter()
        for identifier, sentence in candidates:
            if identifier in excluded_ids or "、" in sentence or "，" in sentence:
                continue
            member = f"{base}/wav/{identifier}.wav"
            signal, rate = audio(archive, member)
            seconds = signal.size / rate
            if not 1.4 <= seconds < 4.85:
                continue
            cohort = "recorded-short" if seconds < 2.6 else "recorded-medium" if seconds < 3.75 else "recorded-longer"
            if count[cohort] >= args.per_bin:
                continue
            if accept(identifier, [sentence], cohort, recorded_duration_s=seconds):
                target = args.output / "recordings" / f"{identifier}.wav"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
                relative = str(target.relative_to(args.output))
                assets[relative] = sha256(target)
                cases[-1]["recording"] = relative
                count[cohort] += 1
            if sum(count.values()) == 3 * args.per_bin:
                break
    if sum(count.values()) != 3 * args.per_bin:
        raise ValueError(f"Insufficient isolated recordings: {dict(count)}")
    board = [cases[0]["id"], cases[2]["id"],
             next(row["id"] for row in cases if row["cohort"] == "recorded-short"),
             next(row["id"] for row in cases if row["cohort"] == "recorded-medium")]
    checks = {"rebuilt_train_rows": len(training), "rebuilt_unique_parents": len(parent_ids),
              "original_parent_pool": len(source), "earlier_excluded_rows": len(other),
              "earlier_case_files": len(previous), "rejected": dict(rejected),
              "selected_parent_id_or_text_overlaps": 0, "selected_phrase_or_phone_overlaps": 0}
    manifest = {"selection_seed": args.selection_seed, "seeds": args.seeds, "asset_hash_algorithm": "sha256",
                "input_sha256": {str(path): sha256(path) for path in (args.parents, args.rebuilt, args.authored)},
                "checkpoint_sha256": {name: sha256(Path(path)) for name, path in args.model}, "assets": assets,
                "checks": checks, "cases": cases, "references": references, "board_cases": board,
                "acoustic_probe_cases": [cases[0]["id"], cases[2]["id"], cases[4]["id"], cases[6]["id"]]}
    save_json(args.output / "lock.json", manifest)
    print(json.dumps({"cohorts": dict(Counter(row["cohort"] for row in cases)), "isolation": checks}), flush=True)


@torch.inference_mode()
def labels(args):
    from transformers import HubertModel

    from v5turbo_baseline import load_sovits
    from v5turbo_integrated_quality import audio

    root = args.output
    manifest = locked(root)
    teacher_labels = []
    for reference, refs in manifest["references"].items():
        sample = [{"id": f"{reference}:{case['id']}:{index}", "text": phrase, "phones": phones, "split": "test",
                   "case": case["id"], "reference": reference, "index": index, "source": "teacher"}
                  for case in manifest["cases"] for index, (phrase, phones) in enumerate(
                      zip(case["phrases"], case["phones"], strict=True))]
        request = root / f"teacher-request-{reference}.jsonl"
        result = root / f"teacher-labels-{reference}.jsonl"
        write_jsonl(request, sample)
        distill(SimpleNamespace(train=1, valid=1, batch=16, seed=manifest["seeds"][0], device="cuda",
                                teacher=args.teacher, reference=root / refs["prompt"], output=result, manifest=request))
        teacher_labels.extend(read_jsonl(result))

    model = load_sovits(args.weights, torch.device("cpu"), torch.float32)
    model.ssl_proj.cuda()
    model.quantizer.cuda()
    hubert = HubertModel.from_pretrained(args.speech_weights / "chinese-hubert-base",
                                        local_files_only=True, dtype=torch.float32).cuda().eval()
    real = []
    for case in manifest["cases"]:
        if "recording" not in case:
            continue
        signal = torch.from_numpy(audio(root / case["recording"])).float().cuda()
        features = hubert(signal[None]).last_hidden_state.transpose(1, 2)
        codes = model.extract_latent(features).flatten().tolist()
        real.append({"id": f"recorded:{case['id']}:0", "case": case["id"], "index": 0, "text": case["phrases"][0],
                     "phones": case["phones"][0], "codes": codes, "split": "test", "source": "recorded",
                     "hit_limit": not 1 <= len(codes) < MAX_CODES})
    del hubert, model
    write_jsonl(root / "labels-raw.jsonl", teacher_labels + real)
    align(SimpleNamespace(weights=args.weights, input=root / "labels-raw.jsonl", output=root / "labels-aligned.jsonl",
                          batch=16, device="cuda"))


def load_models(args, manifest, device):
    models = {}
    for name, path in args.model:
        if sha256(Path(path)) != manifest["checkpoint_sha256"][name]:
            raise ValueError(f"Checkpoint {name} differs from the locked version")
        models[name] = loaded_student(path, device)
    return models


@torch.inference_mode()
def probe(args):
    torch.set_num_threads(4)
    root = args.output
    manifest = locked(root)
    device = torch.device("cuda")
    models = load_models(args, manifest, device)
    anchor = models["current"]
    rows = read_jsonl(root / "labels-aligned.jsonl")
    results, chunks = [], []
    for reference, refs in manifest["references"].items():
        prompt = get_prompt(root / refs["prompt"], device)
        for row in rows:
            if row["source"] == "teacher" and row["reference"] != reference:
                continue
            codes = torch.tensor([row["codes"]], device=device)
            phones = torch.tensor([row["phones"]], device=device)
            gold = torch.tensor([row["durations"]], device=device)
            length = torch.tensor([codes.shape[1]], device=device)
            predicted = anchor.predict_durations(phones, prompt)
            warped, target = warp_duration_targets(codes, gold, predicted, length, 0.50, 2)
            for name, model in models.items():
                estimate = model.predict_durations(phones, prompt)
                boundary_error = (duration_boundaries(estimate, length)[:, :-1] - gold.cumsum(-1)[:, :-1]).abs()
                inferred_codes, _ = model.generate(phones, prompt, lengths=length)
                oracle_codes, _ = model.generate(phones, prompt, lengths=length, durations=gold)
                warped_codes, _ = model.generate(phones, prompt, lengths=length, durations=warped)
                results.append({"case": row["case"], "reference": reference, "index": row["index"], "source": row["source"],
                                "model": name, "frames": int(length[0]), "boundaries": boundary_error.numel(),
                                "boundary_abs_error": boundary_error.sum().item(),
                                "length_abs_error": abs(int(estimate.sum().round().clamp(1, 127)) - codes.shape[1]),
                                "own_count": (inferred_codes == codes).sum().item(),
                                "oracle_count": (oracle_codes == codes).sum().item(),
                                "warp_count": (warped_codes == target).sum().item()})
                if row["source"] == "teacher" and name != "current" and row["case"] in manifest["acoustic_probe_cases"]:
                    chunks.append({"case": row["case"], "reference": reference, "index": row["index"], "model": name,
                                   "oracle": oracle_codes.flatten().tolist(), "warp": warped_codes.flatten().tolist()})
    write_jsonl(root / "probe.jsonl", results)
    write_jsonl(root / "probe-chunks.jsonl", chunks)


@torch.inference_mode()
def render(args):
    from v5turbo_reference import write_wav
    from v5turbo_s1_long import Pipeline
    from v5turbo_s1_student_rknn import RKNNDecoder

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.output
    manifest = locked(root)
    board = args.backend == "rk3588"
    models = load_models(args, manifest, torch.device("cpu" if board else "cuda"))
    rknn = dict(args.rknn or [])
    if board and (set(models) != set(rknn) or not all((args.models, args.student_library, args.dit_model, args.acoustic_library))):
        raise ValueError("Board rendering needs each compiled decoder, the acoustic graphs and the C libraries")
    if args.mode != "natural":
        filename = "labels-aligned.jsonl" if args.mode == "teacher" else "probe-chunks.jsonl"
        chunks = read_jsonl(root / filename)
    runs = []
    for reference, refs in manifest["references"].items():
        prompt = get_prompt(root / refs["prompt"], "cpu").numpy()
        expected = hashlib.sha256(prompt.tobytes()).hexdigest()
        first_name, first_ckpt = args.model[0]
        pipe = Pipeline(SimpleNamespace(backend=args.backend, weights=args.weights, speech_weights=args.speech_weights,
                                        reference_wav=root / refs["wav"], reference_text=root / refs["text"],
                                        checkpoint=Path(first_ckpt), clause_s2=False, audit=False, vocoder_overlap=26,
                                        denorm_once=True, split_punctuation=True, duration_prior=None,
                                        duration_prior_weight=0.35, fixed_semantics=None,
                                        wavenet_model=args.wavenet_model, vocoder_buckets=args.vocoder_buckets,
                                        dit_checkpoint=args.dit_checkpoint, dit_steps=args.dit_steps,
                                        models=args.models, student_library=args.student_library,
                                        student_model=Path(rknn[first_name]) if board else None,
                                        dit_model=args.dit_model, acoustic_library=args.acoustic_library))
        try:
            if expected != pipe.ref_digest:
                raise ValueError(f"Reference prompt changed on {args.backend}: {reference}")
            cases = [case for case in manifest["cases"] if not board or
                     (case["cohort"] == "authored-long" if args.board_all_long else case["id"] in manifest["board_cases"])]
            if args.case_ids:
                cases = [case for case in cases if case["id"] in args.case_ids]
            if not cases:
                raise ValueError("No matching cases for this render")
            for name in (["teacher"] if args.mode == "teacher" else models):
                if args.mode == "natural":
                    pipe.student = models[name]
                    if board and name != first_name:
                        pipe.decoder.close()
                        pipe.decoder = None
                        pipe.decoder = RKNNDecoder(args.student_library, Path(rknn[name]), pipe.student, 128)
                    if board:
                        warmup = min(cases, key=lambda case: sum(map(len, case["phones"])))
                        pipe.synthesize(warmup["clauses"], 876)
                for case in cases:
                    if args.mode == "paired" and case["id"] not in manifest["acoustic_probe_cases"]:
                        continue
                    conditions = ("oracle", "warp") if args.mode == "paired" else (args.mode,)
                    for condition in conditions:
                        if args.mode != "natural":
                            matching = [row for row in chunks if row["case"] == case["id"] and row.get("reference") == reference
                                        and (row["source"] == "teacher" if args.mode == "teacher" else row["model"] == name)]
                            ordered = sorted(matching, key=lambda row: row["index"])
                            if [row["index"] for row in ordered] != list(range(len(case["phrases"]))):
                                print(f"Incomplete Teacher labels for {reference}/{case['id']}", flush=True)
                                continue
                            field = "codes" if args.mode == "teacher" else condition
                            pipe.fixed_semantics = {"text": "".join(case["clauses"]), "chunks": [row[field] for row in ordered]}
                        label = name if args.mode != "paired" else f"{name}-{condition}"
                        directory = root / args.run_directory / reference / f"{case['id']}-{label}"
                        directory.mkdir(parents=True, exist_ok=True)
                        seeds = manifest["seeds"] if args.mode == "natural" and not board and not args.case_ids else [876]
                        for seed in seeds:
                            pcm, stats, _ = pipe.synthesize(case["clauses"], seed)
                            write_wav(directory / f"seed-{seed}.wav", pcm)
                            row = {"case": case["id"], "reference": reference, "model": name, "seed": seed,
                                   "condition": condition, "backend": args.backend, "cohort": case["cohort"],
                                   "text": "".join(case["clauses"]), **stats}
                            save_json(directory / f"seed-{seed}.json", row)
                            save_json(directory / "report.json", {"text": row["text"]})
                            runs.append(row)
                print(f"Rendered {args.backend}/{reference}/{name}/{args.mode}", flush=True)
        finally:
            pipe.close()
    write_jsonl(root / args.run_directory / f"runs-{args.mode}.jsonl", runs)


def summarize(args):
    root = args.output
    manifest = locked(root)
    scores = []
    for backend in ("cuda", "board"):
        for reference in manifest["references"]:
            quality = root / f"{backend}-{reference}-quality.json"
            if not quality.exists():
                continue
            for row in json.loads(quality.read_text(encoding="utf-8"))["results"]:
                run = root / backend / reference / f"{row['case']}-{row['backend']}" / f"seed-{row['seed']}.json"
                run = json.loads(run.read_text(encoding="utf-8"))
                scores.append({**run, **row["phoneme_errors"], "asr_text": row["asr_text"],
                               "speaker_cosine": row["reference_speaker_cosine"]})

    def aggregate(rows):
        units = sum(row["reference_units"] for row in rows)
        errors = {key: sum(row[key] for row in rows) for key in ("deletions", "substitutions", "insertions")}
        return dict(errors, requests=len(rows), target_phones=units, per=sum(errors.values()) / units,
                    mean_speaker_cosine=mean(row["speaker_cosine"] for row in rows),
                    mean_duration_s=mean(row["duration_s"] for row in rows),
                    **{f"median_{key}": median(row[key] for row in rows) for key in
                       ("front_ms", "s1_ms", "s2_ms", "dit_ms", "vocoder_ms", "total_ms", "rtf")})

    groups = defaultdict(list)
    for row in scores:
        groups[row["backend"], row["model"], row["condition"]].append(row)
    quality = {}
    for (backend, model, condition), rows in groups.items():
        result = {"all": aggregate(rows)}
        for key in ("reference", "cohort", "seed"):
            result[key] = {str(value): aggregate([row for row in rows if row[key] == value])
                           for value in sorted({row[key] for row in rows})}
        quality.setdefault(backend, {}).setdefault(model, {})[condition] = result

    probes = defaultdict(list)
    for row in read_jsonl(root / "probe.jsonl"):
        probes[row["source"], row["model"]].append(row)
    probe = {}
    for (source, model), rows in probes.items():
        frames = sum(row["frames"] for row in rows)
        probe.setdefault(source, {})[model] = {
            "segments": len(rows), "frames": frames,
            "boundary_mae_frames": sum(row["boundary_abs_error"] for row in rows) / sum(row["boundaries"] for row in rows),
            "length_mae_frames": mean(row["length_abs_error"] for row in rows),
            **{label: sum(row[f"{label}_count"] for row in rows) / frames for label in ("own", "oracle", "warp")}}

    natural = {(row["backend"], row["model"], row["reference"], row["case"], row["seed"]): row for row in scores
               if row["condition"] == "natural"}
    comparisons = defaultdict(list)
    for (backend, model, reference, case, seed), row in natural.items():
        if backend != "rk3588":
            continue
        cuda = natural["cuda", model, reference, case, seed]
        same, total, left, right = 0, 0, 0, 0
        for ca, cb in zip(cuda["semantic_counts"], row["semantic_counts"], strict=True):
            same += sum(a == b for a, b in zip(cuda["codes"][left:left+ca], row["codes"][right:right+cb]))
            total += max(ca, cb)
            left, right = left + ca, right + cb
        comparisons[model].append({"case": case, "reference": reference, "equal_codes": same, "comparable_frames": total,
                                   "exact": cuda["codes"] == row["codes"], "same_length": left == right})
    board = {model: {"token_agreement": sum(row["equal_codes"] for row in rows) / sum(row["comparable_frames"] for row in rows),
                     "exact_requests": sum(row["exact"] for row in rows), "paired_requests": len(rows), "rows": rows}
             for model, rows in comparisons.items()}
    matched_board = {model: aggregate([natural["cuda", model, row["reference"], row["case"], 876] for row in rows])
                     for model, rows in comparisons.items()}

    teacher = [row for row in scores if row["condition"] == "teacher"]
    matched_teacher = {}
    if teacher:
        matched_teacher["teacher"] = aggregate(teacher)
        for model in ("current", "c", "d"):
            matched_teacher[model] = aggregate([natural["cuda", model, row["reference"], row["case"], row["seed"]]
                                                 for row in teacher])
    recorded = root / "recorded-quality.json"
    floor = None
    if recorded.exists():
        errors = [row["phoneme_errors"] for row in json.loads(recorded.read_text(encoding="utf-8"))["results"]]
        edits = sum(row["deletions"] + row["substitutions"] + row["insertions"] for row in errors)
        target = sum(row["reference_units"] for row in errors)
        floor = {"recordings": len(errors), "target_phones": target, "per": edits / target}

    halves_rows = defaultdict(list)
    for reference in manifest["references"]:
        path = root / f"paired-halves-{reference}-quality.json"
        if path.exists():
            for row in json.loads(path.read_text(encoding="utf-8"))["results"]:
                halves_rows[row["backend"]].append(row["phoneme_errors"])
    halves = {mode: {"requests": len(rows), "per": sum(row["deletions"] + row["substitutions"] + row["insertions"]
                                                    for row in rows) / sum(row["reference_units"] for row in rows)}
              for mode, rows in halves_rows.items()}

    cluster = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for (backend, model, reference, case, seed), row in natural.items():
        if backend == "cuda" and model in ("c", "d"):
            count = sum(row[key] for key in ("deletions", "substitutions", "insertions"))
            cluster[case][0 if model == "c" else 1] += count
            if model == "c":
                cluster[case][2] += row["reference_units"]
    interval = None
    if cluster:
        cases = np.stack(list(cluster.values()))
        selection = np.random.default_rng(60317).integers(len(cases), size=(5000, len(cases)))
        draws = cases[selection].sum(axis=1)
        interval = np.quantile((draws[:, 1] - draws[:, 0]) / draws[:, 2], [0.025, 0.975]).tolist()
    save_json(root / "summary.json", {"quality": quality, "duration_probe": probe, "board_token_comparisons": board,
                                     "paired_case_bootstrap_d_minus_c_per": interval, "native_recording_asr": floor,
                                     "teacher_matched": matched_teacher, "board_matched_cuda": matched_board,
                                     "paired_halves_asr": halves, "utterances": scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    freeze = commands.add_parser("lock")
    label = commands.add_parser("labels")
    duration_probe = commands.add_parser("probe")
    synthesis = commands.add_parser("render")
    summary = commands.add_parser("summarize")
    for command in (freeze, label, duration_probe, synthesis, summary):
        command.add_argument("--output", type=Path, required=True)
    for name in ("parents", "rebuilt", "archive", "authored"):
        freeze.add_argument(f"--{name}", type=Path, required=True)
    freeze.add_argument("--exclude", type=Path, nargs="+", required=True)
    freeze.add_argument("--previous", type=Path, nargs="+", required=True)
    for command in (freeze, duration_probe, synthesis):
        command.add_argument("--model", nargs=2, action="append", required=True, metavar=("NAME", "CHECKPOINT"))
    freeze.add_argument("--reference", nargs=4, action="append", required=True,
                        metavar=("NAME", "WAV", "TEXT", "PROMPT"))
    freeze.add_argument("--selection-seed", type=int, default=60317)
    freeze.add_argument("--seeds", type=int, nargs="+", default=[875, 876, 877])
    freeze.add_argument("--per-bin", type=int, default=5)
    for name in ("weights", "speech-weights", "teacher"):
        label.add_argument(f"--{name}", type=Path, required=True)
    for name in ("weights", "speech-weights"):
        synthesis.add_argument(f"--{name}", type=Path, required=True)
    synthesis.add_argument("--backend", choices=("cuda", "rk3588"), required=True)
    synthesis.add_argument("--mode", choices=("natural", "teacher", "paired"), default="natural")
    synthesis.add_argument("--run-directory", required=True)
    synthesis.add_argument("--board-all-long", action="store_true", help="Run every locked long case on the board")
    synthesis.add_argument("--case-ids", nargs="+")
    synthesis.add_argument("--vocoder-buckets", type=int, nargs="+")
    synthesis.add_argument("--dit-checkpoint", type=Path)
    synthesis.add_argument("--dit-steps", type=int, choices=(1, 2), default=2)
    synthesis.add_argument("--rknn", nargs=2, action="append", metavar=("NAME", "RKNN"))
    for name in ("models", "student-library", "dit-model", "acoustic-library", "wavenet-model"):
        synthesis.add_argument(f"--{name}", type=Path)
    freeze.set_defaults(run=lock)
    label.set_defaults(run=labels)
    duration_probe.set_defaults(run=probe)
    synthesis.set_defaults(run=render)
    summary.set_defaults(run=summarize)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
