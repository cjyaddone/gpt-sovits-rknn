"""Run controlled V5 Turbo quality experiments and replay their saved Vocoder inputs."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import wave

import numpy as np


SEED = 876
RATE = 48000
HOP = 480
VOICES = ("ri05", "jsut")
CASE = "island"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_pcm(path, value):
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite PCM at {path}")
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes((np.clip(value, -1, 1) * 32767).astype("<i2").tobytes())


def save_case(root, voice, case, arm, text, pcm, report, mel=None, inputs=None):
    location = root / "renders" / voice / f"{case}-{arm}"
    location.mkdir(parents=True, exist_ok=True)
    write_pcm(location / f"seed-{SEED}.wav", pcm)
    if mel is not None:
        np.save(location / "mel.npy", mel)
    if inputs is not None:
        np.save(location / "vocoder-input.npy", inputs)
    report = {**report, "text": text, "sample_rate": RATE, "duration_s": len(pcm) / RATE,
              "pcm_peak": float(np.abs(pcm).max()), "clip_count": int(np.count_nonzero(np.abs(pcm) > 1))}
    write_json(location / f"seed-{SEED}.json", report)
    write_json(location / "report.json", {"text": text})
    return location


def vocode_replay(mel, plan, run):
    """Use exactly one window schedule for both FP32 PyTorch and FP16 RKNN."""
    chunks, trace = [], []
    for start, low, high, width in plan:
        stamp = perf_counter()
        x = mel[..., start:start + width]
        pad = width - x.shape[-1]
        if pad:
            x = np.pad(x, ((0, 0), (0, 0), (0, pad)), constant_values=-12)
        pcm, timing = run(np.ascontiguousarray(x, dtype=np.float32), width)
        chunks.append(pcm[(low-start)*HOP:(high-start)*HOP])
        trace.append({"start": start, "kept": [low, high], "bucket": width, "padding": pad,
                      "wall_ms": (perf_counter() - stamp) * 1000, **timing})
    return np.concatenate(chunks), trace


def insert_pauses(pcm, counts, ms):
    points = (np.cumsum(counts)[:-1] * 4 * HOP).tolist()
    if not points:
        return pcm.copy()
    pieces = np.split(pcm.copy(), points)
    fade = int(0.005 * RATE)
    for left, right in zip(pieces[:-1], pieces[1:]):
        n, m = min(fade, len(left)), min(fade, len(right))
        left[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
        right[:m] *= np.linspace(0, 1, m, dtype=np.float32)
    silence = np.zeros(RATE * ms // 1000, dtype=np.float32)
    return np.concatenate([part for piece in pieces[:-1] for part in (piece, silence)] + [pieces[-1]])


def gpu(args):
    import torch
    from v5turbo_baseline import load_vocoder, vocoder_input
    from v5turbo_reference import phonemes, read_reference, resample
    from v5turbo_s1_long import Pipeline, mixed_vocoder_windows, s1_phrase_texts
    from v5turbo_dit_distill import restore_dit
    from module.mel_processing import mel_spectrogram_torch

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    weights = Path("GPT_SoVITS/pretrained_models/gsv-v5-pretrained")
    independent = Path("output/v5turbo-s1-independent")
    acoustic = Path("output/v5turbo-rk3588-next")
    checkpoint = Path("output/v5turbo-s1-duration-experiment/d/last.pt")
    lock = json.loads((independent / "lock.json").read_text())
    cases = {r["id"]: r for r in lock["cases"]}
    teacher = [r for line in (independent / "labels-aligned.jsonl").read_text().splitlines()
               if (r := json.loads(line))["source"] == "teacher" and r["case"] == CASE]
    tracked = [weights / "vocoder.pth", weights / "s2Gv5turbo.pth", checkpoint, acoustic / "dit-half-two.pt",
               acoustic / "dit-full-one.pt", Path(".cache/v5turbo-speech/s1v3.ckpt"), independent / "labels-aligned.jsonl"]
    for ref in lock["references"].values():
        tracked.extend(independent / ref[k] for k in ("wav", "text", "prompt"))
    write_json(args.output / "weights.json", {str(path): digest(path) for path in tracked})
    device = torch.device("cuda")
    vocoder = load_vocoder(weights).to(device)

    def replay(x, _):
        stamp = perf_counter()
        pcm = vocoder(torch.from_numpy(x).to(device))[0, 0].cpu().numpy()
        return pcm, {"run_ms": (perf_counter() - stamp) * 1000}

    def render(pipe, voice, case, arm, source=None, record_durations=False):
        clauses = cases[case]["clauses"]
        text = "".join(clauses)
        pipe.fixed_semantics = {"text": text, "chunks": source} if source is not None else None
        metadata = {}
        if record_durations:
            import re
            parts = [p for line in clauses for p in re.split(r"(?<=[。！？!?；;])", line) if p.strip()]
            phrases = s1_phrase_texts(parts, True, pipe.preserve_punctuation)
            masses = []
            for phrase in phrases:
                phones = phonemes(phrase, preserve_terminal=pipe.preserve_punctuation).to(device)
                predicted = pipe.student.predict_durations(phones, pipe.ref_codes)[0]
                masses.append({"text": phrase, "phones": phones[0].tolist(),
                               "mass": (predicted * (pipe.duration_scale or 1)).tolist()})
            metadata["durations"] = masses
        try:
            pcm, stats, mel = pipe.synthesize(clauses, SEED)
        except ValueError as exc:
            write_json(args.output / "failures" / f"{voice}-{case}-{arm}.json", {"error": str(exc), **metadata})
            print(f"{voice}/{case}/{arm}: {exc}", flush=True)
            return
        raw = vocoder_input(mel.float()).cpu().numpy()
        schedule = mixed_vocoder_windows(raw.shape[-1], (136, 408), 26)
        report = {**stats, **metadata, "text": text, "plan": schedule, "runtime": "3090 PyTorch", "seed": SEED,
                  "reference_sha256": digest(independent / lock["references"][voice]["wav"])}
        location = save_case(args.output, voice, case, arm, text, pcm, report, mel.cpu().numpy(), raw)
        if arm in {"A", "C", "D", "E"}:
            noise = np.random.default_rng(SEED).standard_normal((1, 100, raw.shape[-1]), dtype=np.float32)
            from v5turbo_reference import V5_TEMPERATURE

            np.save(location / "noise.npy", (noise * V5_TEMPERATURE).astype(np.float16))
        print(f"{voice}/{case}/{arm}: {len(pcm) / RATE:.2f}s", flush=True)
        return pcm, report

    with torch.inference_mode():
        for arm in ("base", "C", "D"):
            refs = lock["references"]
            pipe = Pipeline(SimpleNamespace(backend="cuda", weights=weights, speech_weights=Path(".cache/v5turbo-speech"),
                reference_wav=independent / refs["ri05"]["wav"], reference_text=independent / refs["ri05"]["text"],
                extra_references={"jsut": (independent / refs["jsut"]["wav"], independent / refs["jsut"]["text"])},
                checkpoint=checkpoint, fixed_semantics=None, vocoder_overlap=26, denorm_once=True, vocoder_buckets=(136, 408),
                audit=True, split_punctuation=True, clause_s2=False, duration_prior=None, duration_prior_weight=0,
                dit_steps=1 if arm == "D" else 2))
            if arm in ("C", "D"):
                pipe.dit = restore_dit(pipe.dit, acoustic / f"dit-{'half-two' if arm == 'C' else 'full-one'}.pt", pipe.dit_steps)

            def waveform(mel):
                raw = vocoder_input(mel.float()).cpu().numpy()
                pcm, trace = vocode_replay(raw, mixed_vocoder_windows(raw.shape[-1], (136, 408), 26), replay)
                return pcm, trace, 0.0

            pipe.vocode = waveform
            for voice in VOICES:
                pipe.fixed_semantics = None
                pipe.select_reference(None if voice == "ri05" else voice)
                fixed = json.loads((acoustic / "regression" / voice / "island-d" / "seed-876.json").read_text())
                offsets = np.cumsum([0, *fixed["semantic_counts"]])
                pieces = [fixed["codes"][lo:hi] for lo, hi in zip(offsets[:-1], offsets[1:])]
                if arm != "base":
                    render(pipe, voice, CASE, arm, pieces)
                    continue
                original = render(pipe, voice, CASE, "A", pieces)
                if original is None:
                    raise RuntimeError("Reference acoustic render failed")
                group = sorted((row for row in teacher if row["reference"] == voice), key=lambda r: r["index"])
                if len(group) == len(pieces):
                    render(pipe, voice, CASE, "E", [row["codes"] for row in group])
                else:
                    write_json(args.output / "failures" / f"{voice}-island-E.json", {"error": "Teacher reference reached cap"})
                for scale in (1.0, 1.05, 1.1, 1.15):
                    pipe.duration_scale = scale
                    duration = render(pipe, voice, CASE, f"scale-{scale:.2f}", record_durations=True)
                    if scale == 1 and duration is not None:
                        pcm, stats = duration
                        for ms in (100, 200, 300):
                            paused = insert_pauses(pcm, stats["semantic_counts"], ms)
                            units = [4 * n for n in stats["semantic_counts"]]
                            report = {**stats, "pause_each_ms": ms, "pause_insertions": len(units)-1,
                                      "asr_frame_counts": [n + (ms//10 if i < len(units)-1 else 0) for i, n in enumerate(units)]}
                            save_case(args.output, voice, CASE, f"pause-{ms}", stats["text"], paused, report)
                pipe.duration_scale = 1
                pipe.preserve_punctuation = True
                render(pipe, voice, CASE, "punct", record_durations=True)
                pipe.duration_scale = None
                pipe.preserve_punctuation = False
            pipe.close()
            del pipe

        real = max((r for r in cases.values() if "recording" in r), key=lambda r: r["recorded_duration_s"])
        signal, sr = read_reference(independent / real["recording"])
        signal32 = resample(signal, sr, 32000).unsqueeze(0)
        raw = mel_spectrogram_torch(signal32, 1280, 100, 32000, 320, 1280, 0, None).numpy()
        norm = (raw + 12) / 14 * 2 - 1
        raw = vocoder_input(torch.from_numpy(norm)).numpy()
        expected = resample(signal, sr, RATE).numpy()
        plan = mixed_vocoder_windows(raw.shape[-1], (136, 408), 26)
        reconstructed, trace = vocode_replay(raw, plan, replay)
        meta = {"semantic_counts": [max(1, raw.shape[-1] // 4)], "plan": plan, "vocoder_trace": trace,
                "source_case": real["id"], "recording_sha256": digest(independent / real["recording"]),
                "features": {"rate": 32000, "fft": 1280, "hop": 320, "win": 1280, "bins": 100, "fmin": 0, "fmax": None}}
        save_case(args.output, "jsut", "real", "F", "".join(real["clauses"]), reconstructed, meta, norm, raw)
        save_case(args.output, "jsut", "real", "F-source", "".join(real["clauses"]), expected, meta)


class BoardVocoder:
    def __init__(self, library, models):
        self.lib = ct.CDLL(str(library))
        context, pointer, size = ct.c_uint64, ct.c_void_p, ct.c_uint32
        self.lib.v5_acoustic_open.argtypes = (ct.c_char_p, ct.POINTER(context))
        self.lib.v5_acoustic_close.argtypes = (context,)
        self.lib.v5_vocoder_run_timed.argtypes = (context, pointer, size, pointer, pointer)
        self.models = models
        self.handles = {}

    def run(self, mel, width):
        if width not in self.handles:
            ctx = ct.c_uint64()
            status = self.lib.v5_acoustic_open(bytes(self.models[width]), ct.byref(ctx))
            if status:
                raise RuntimeError(f"Opening Vocoder {width}: {status}")
            self.handles[width] = ctx
        pcm = np.empty(HOP * width, dtype=np.float32)
        stamps = (ct.c_double * 4)()
        status = self.lib.v5_vocoder_run_timed(self.handles[width], mel.ctypes.data, width, pcm.ctypes.data, stamps)
        if status:
            raise RuntimeError(f"Vocoder {width} failed: {status}")
        return pcm, dict(zip(("submit_ms", "run_ms", "readback_ms", "copy_release_ms"), stamps))

    def close(self):
        for ctx in self.handles.values():
            self.lib.v5_acoustic_close(ctx)


def board(args):
    maps = {int(n): Path(path) for n, path in args.model}
    alternative = json.loads(args.plan.read_text()) if args.plan else None
    engine = BoardVocoder(args.library, maps)
    write_json(args.output / "board-weights.json", {str(path): digest(path) for path in maps.values()})
    try:
        for case, voice, arm in [(CASE, v, "A") for v in VOICES] + [("real", "jsut", "F")]:
            item = args.fixtures / "renders" / voice / f"{case}-{arm}"
            report = json.loads((item / f"seed-{SEED}.json").read_text())
            raw = np.load(item / "vocoder-input.npy", allow_pickle=False)
            assert raw.dtype == np.float32 and np.isfinite(raw).all()
            plan = alternative[f"{voice}/{case}"] if alternative else report["plan"]
            _, _ = vocode_replay(raw, plan, engine.run)
            times = []
            for _ in range(args.repeats):
                stamp = perf_counter()
                pcm, trace = vocode_replay(raw, plan, engine.run)
                times.append(1000 * (perf_counter() - stamp))
            label = ("B" if arm == "A" else "F-rknn") + ("-candidate" if alternative else "")
            save_case(args.output, voice, case, label, report["text"], pcm,
                      {"vocoder_trace": trace, "mel_input_sha256": digest(item / "vocoder-input.npy"),
                       "source": str(item), "semantic_counts": report["semantic_counts"], "times_ms": times,
                       "vocoder_ms": float(np.median(times)), "plan": plan})
    finally:
        engine.close()


def integrated(args):
    import resource
    import torch
    from statistics import median
    from v5turbo_baseline import vocoder_input
    from v5turbo_s1_long import Pipeline

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.board_root
    local = Path("output/v5turbo-s1-independent")
    independent = root / "s1-independent" if args.backend == "rk3588" else local
    lock = json.loads((independent / "lock.json").read_text())
    cases = {case["id"]: case for case in lock["cases"]}
    refs = lock["references"]
    variants = independent / "variants"
    board_backend = args.backend == "rk3588"
    opts = SimpleNamespace(backend=args.backend, weights=root / "weights" if board_backend else Path("GPT_SoVITS/pretrained_models/gsv-v5-pretrained"),
        speech_weights=root / "weights" if board_backend else Path(".cache/v5turbo-speech"),
        reference_wav=independent / refs["ri05"]["wav"], reference_text=independent / refs["ri05"]["text"],
        extra_references={"jsut": (independent / refs["jsut"]["wav"], independent / refs["jsut"]["text"])},
        checkpoint=independent / "checkpoints/d.pt" if board_backend else Path("output/v5turbo-s1-duration-experiment/d/last.pt"),
        student_model=independent / "rknn/d.rknn", student_library=root / "s1-students/libstudent.so",
        fixed_semantics=None, models=args.models or variants, dit_model=variants / "dit-half-two.rknn",
        acoustic_library=variants / "libacoustics.so", wavenet_model=variants / "wavenet-2d.rknn",
        vocoder_buckets=(136, 408), dit_steps=2,
        dit_checkpoint=None if board_backend else Path("output/v5turbo-rk3588-next/dit-half-two.pt"),
        clause_s2=False, split_punctuation=True, duration_prior=None, duration_prior_weight=0,
        vocoder_overlap=26, denorm_once=True, audit=True)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    arm = args.label
    fixed_rows = {}
    if args.fixed:
        for row in json.loads(args.fixed.read_text())["requests"]:
            fixed_rows.setdefault((row["case"], row["voice"], row["seed"]), row)

    def fixed_semantics(case, voice, seed):
        source = fixed_rows[case, voice, seed]
        offsets = np.cumsum([0, *source["semantic_counts"]])
        chunks = [source["codes"][lo:hi] for lo, hi in zip(offsets[:-1], offsets[1:])]
        return {"text": "".join(cases[case]["clauses"]), "chunks": chunks}

    with torch.inference_mode():
        start = perf_counter()
        pipe = Pipeline(opts)
        setup_ms = (perf_counter() - start) * 1000
        more_buckets_ms = None
        if args.candidate and board_backend:
            start = perf_counter()
            for bucket in args.candidate:
                pipe.acoustic.prepare(bucket)
            more_buckets_ms = (perf_counter() - start) * 1000
        if pipe.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            for voice in VOICES:
                pipe.fixed_semantics = None
                pipe.select_reference(None if voice == "ri05" else voice)
                pipe.vocoder_buckets = (136, 408)
                # Fixed replay also needs a first call for each shape in CUDA.
                for warm in args.cases if args.fixed else args.cases[:1]:
                    if args.fixed:
                        pipe.fixed_semantics = fixed_semantics(warm, voice, args.seeds[0])
                    pipe.synthesize(cases[warm]["clauses"], args.seeds[0])
                for case in args.cases:
                    clauses = cases[case]["clauses"]
                    text = "".join(clauses)
                    for seed in args.seeds:
                        for variant, buckets in [(arm, (136, 408))] + ([(arm+"-candidate", args.candidate)] if args.candidate else []):
                            if args.fixed:
                                pipe.fixed_semantics = fixed_semantics(case, voice, seed)
                            pipe.vocoder_buckets = buckets
                            pcm, stats, mel = pipe.synthesize(clauses, seed)
                            location = args.output/"renders"/voice/f"{case}-{variant}"
                            location.mkdir(parents=True, exist_ok=True)
                            write_pcm(location/f"seed-{seed}.wav", pcm)
                            np.save(location/f"vocoder-input-{seed}.npy", vocoder_input(mel.float()).cpu().numpy())
                            row = {"voice":voice,"case":case,"variant":variant,"seed":seed,"text":text, **stats}
                            write_json(location/f"seed-{seed}.json",row)
                            write_json(location/"report.json",{"text":text})
                            records.append(row)
                            print(f"{voice}/{case}/{variant}/{seed}: {stats['total_ms']:.1f}ms", flush=True)
        finally:
            pipe.close()
    timing = ("front_ms","s1_ms","s2_ms","dit_ms","vocoder_ms","total_ms","duration_s","rtf")
    medians = {}
    for variant in sorted({row["variant"] for row in records}):
        medians[variant] = {}
        for case in args.cases:
            group = [row for row in records if row["variant"] == variant and row["case"] == case]
            medians[variant][case] = {key: median(row[key] for row in group) for key in timing}
    write_json(args.output/f"{arm}.json", {"setup_ms":setup_ms,"extra_buckets_setup_ms":more_buckets_ms,
        "process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated() if not board_backend else None,
        "median_by_case":medians,"requests":records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    host = commands.add_parser("gpu")
    target = commands.add_parser("board")
    integration = commands.add_parser("integrated")
    for command in (host, target, integration):
        command.add_argument("--output", type=Path, required=True)
    target.add_argument("--fixtures", type=Path, required=True)
    target.add_argument("--library", type=Path, required=True)
    target.add_argument("--plan", type=Path)
    target.add_argument("--model", nargs=2, action="append", required=True)
    target.add_argument("--repeats", type=int, default=3)
    integration.add_argument("--backend", choices=("cuda", "rk3588"), required=True)
    integration.add_argument("--board-root", type=Path, default=Path.home()/"v5turbo-reference")
    integration.add_argument("--models", type=Path)
    integration.add_argument("--label", required=True)
    integration.add_argument("--fixed", type=Path)
    integration.add_argument("--candidate", type=int, nargs="+")
    integration.add_argument("--cases", nargs="+", default=["BASIC5000_4850","BASIC5000_2405","island"])
    integration.add_argument("--seeds", type=int, nargs="+", default=[876,877])
    host.set_defaults(run=gpu)
    target.set_defaults(run=board)
    integration.set_defaults(run=integrated)
    options = parser.parse_args()
    options.run(options)
