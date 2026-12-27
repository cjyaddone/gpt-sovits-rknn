"""Summarize paired quality renders without choosing ASR segmentations per sample."""

import argparse
import csv
from html import escape
import io
import json
from pathlib import Path
import random
from statistics import median
import sys
import wave
import zipfile

import numpy as np
from scipy import signal

from v5turbo_vocoder_quality import RATE, SEED, VOICES, digest, write_json


def pcm(path):
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, RATE):
            raise ValueError(f"Expected mono 48 kHz PCM16: {path}")
        return np.frombuffer(source.readframes(source.getnframes()), "<i2").astype(np.float32) / 32768


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def spectrum(x, width, hop):
    padded = np.pad(x, width//2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    window = np.hanning(width)
    return np.abs(np.fft.rfft(frames * window, axis=-1)) / window.sum()


def f0_track(x):
    down = signal.resample_poly(x, 1, 3)
    hop, width = 160, 640
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(down, width//2), width)[::hop]
    energy = np.sqrt(np.mean(frames**2, axis=1))
    clean = frames - frames.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(clean, 2048, axis=1)
    raw = np.fft.irfft(np.abs(fft)**2, 2048, axis=1)
    lags = np.arange(35, 321)
    sums = np.pad(np.cumsum(clean**2, axis=-1), ((0, 0), (1, 0)))
    corr = raw[:, lags] / np.sqrt(np.maximum(sums[:, width-lags] * (sums[:, -1:] - sums[:, lags]), 1e-14))
    peaks = (corr[:, 1:-1] > corr[:, :-2]) & (corr[:, 1:-1] >= corr[:, 2:])
    peaks = np.pad(peaks, ((0, 0), (1, 1)))
    score = np.max(np.where(peaks, corr, 0.0), axis=1)
    acceptable = peaks & (corr >= (score * 0.86)[:, None])
    lead = np.argmax(acceptable, axis=1)
    strong = (score >= .62) & (energy > max(1e-3, np.quantile(energy, .9) * .11))
    values = np.where(strong, 16000 / lags[lead], np.nan)
    return np.arange(len(values)) * .01, values, energy, score


def pauses(energy):
    threshold = max(.001, float(np.quantile(energy, .9)) * 10**(-34/20))
    quiet = energy < threshold
    switches = np.flatnonzero(np.diff(quiet.astype(int), prepend=0, append=0))
    return [(i/100, j/100) for i, j in zip(switches[::2], switches[1::2]) if i and j < len(quiet) and j-i >= 6]


def description(x):
    _, f0, energy, periodicity = f0_track(x)
    voiced = np.isfinite(f0)
    bins = spectrum(x, 1024, 480)
    usable = min(len(bins), len(energy))
    bins, energy, voiced = bins[:usable], energy[:usable], voiced[:usable]
    frequency = np.fft.rfftfreq(1024, 1/RATE)
    power = bins**2
    dt = np.abs(12 * np.diff(np.log2(f0)))

    def energy_ratio(select, low, high):
        sub = power[select]
        return float(sub[:, (frequency >= low) & (frequency < high)].sum() / max(sub.sum(), 1e-12))

    present = energy > max(.001, np.quantile(energy, .9) * .1)
    return {"rms": rms(x), "pause_intervals_s": pauses(energy), "voiced_fraction": float(voiced.mean()),
            "median_f0_hz": float(np.nanmedian(f0)) if voiced.any() else None,
            "f0_p10_p90_hz": np.quantile(f0[voiced], [.1, .9]).tolist() if voiced.any() else None,
            "voiced_periodicity": float(periodicity[voiced].mean()) if voiced.any() else None,
            "f0_median_step_semitones": float(np.nanmedian(dt)) if np.isfinite(dt).any() else None,
            "voiced_8_16khz_energy_fraction": energy_ratio(voiced, 8000, 16000),
            "voiced_16_24khz_energy_fraction": energy_ratio(voiced, 16000, 24001),
            "unvoiced_8_16khz_energy_fraction": energy_ratio(~voiced & present, 8000, 16000),
            "unvoiced_16_24khz_energy_fraction": energy_ratio(~voiced & present, 16000, 24001)}


def pair(expected, actual, boundaries=()):
    n = min(len(expected), len(actual))
    a, b = expected[:n], actual[:n]
    delta = a - b
    out = {"common_samples": n, "rmse": rms(delta), "relative_rmse": rms(delta)/max(rms(a), 1e-12), "stft": []}
    for width in (512, 1024, 2048):
        first, second = (spectrum(value, width, width//4) for value in (a,b))
        logs = np.abs(np.log(np.maximum(first, 1e-5)) - np.log(np.maximum(second, 1e-5)))
        out["stft"].append({"fft": width, "spectral_convergence": float(np.linalg.norm(first-second)/max(np.linalg.norm(first),1e-12)),
                            "mean_absolute_log_magnitude_error": float(logs.mean())})
    if boundaries:
        selected = np.zeros(n, dtype=bool)
        for frame in boundaries:
            mark = frame * 480
            selected[max(0, mark-480): min(n, mark+480)] = True
        diff = np.abs(np.diff(b, prepend=b[0]))
        out.update({"boundary_rmse_10ms": rms(delta[selected]), "elsewhere_rmse": rms(delta[~selected]),
                    "median_boundary_max_pcm_step": float(np.median([np.max(diff[max(0,x*480-480):min(n,x*480+480)]) for x in boundaries]))})
    return out


def mel_stats(path):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    okay = bool(np.isfinite(data).all())
    return {"shape": list(data.shape), "dtype": str(data.dtype), "finite": okay, "sha256": digest(path),
            "min_max_mean_std": [float(np.min(data)), float(np.max(data)), float(np.mean(data, dtype=np.float64)),
                                 float(np.std(data, dtype=np.float64))] if okay else None}


def mora_count(text):
    import pyopenjtalk

    kana = pyopenjtalk.g2p(text, kana=True)
    return sum(("ァ" <= letter <= "ヺ" or letter == "ー") and letter not in "ァィゥェォャュョヮヵヶ" for letter in kana)


def phone_context(pcm_data, counts, vectors, symbols, exclusions):
    unvoiced = {"f", "h", "hy", "k", "ky", "p", "py", "s", "sh", "t", "ts", "ch"}
    output_phones, speech_slots, phone_count = [], 0, 0
    for n, segment in zip(counts, vectors, strict=True):
        raw = np.asarray(segment["mass"] if "mass" in segment else segment["durations"], dtype=float)
        boundary = np.cumsum(raw) * n / max(raw.sum(), 1e-8)
        names = np.array([symbols[i] for i in segment["phones"]])
        occupancy = names[np.minimum(np.searchsorted(boundary, np.arange(n)+.5, side="right"), len(names)-1)]
        output_phones.extend(occupancy.tolist())
        speech_slots += int(np.count_nonzero(~np.isin(occupancy, list(exclusions))))
        phone_count += int(np.count_nonzero(~np.isin(names, list(exclusions))))
    p = spectrum(pcm_data, 1024, 480)**2
    time = np.arange(len(p)) // 4
    keep = (time < len(output_phones)) & np.isin(np.asarray(output_phones)[np.minimum(time, len(output_phones)-1)], list(unvoiced))
    frequency = np.fft.rfftfreq(1024, 1/RATE)
    return {"speech_ms_per_phone": speech_slots*40/max(phone_count,1), "speech_phones": phone_count,
            "unvoiced_consonant_proxy_frames": int(keep.sum()),
            "consonant_8_16khz_energy_fraction": float(p[keep][:, (frequency >= 8000)&(frequency < 16000)].sum()/max(p[keep].sum(),1e-12)),
            "consonant_16_24khz_energy_fraction": float(p[keep][:, frequency >= 16000].sum()/max(p[keep].sum(),1e-12))}


def draw(args, waves, reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for voice, names in [(v, ["island-A", "island-B", "island-C", "island-D", "island-E"]) for v in VOICES] + [
        ("jsut", ["real-F-source", "real-F", "real-F-rknn"]),
    ]:
        names = [name for name in names if (voice,name) in waves]
        fig, axes = plt.subplots(len(names), 1, figsize=(12, 2.3*len(names)), squeeze=False, constrained_layout=True)
        for name, ax in zip(names, axes[:,0]):
            y = waves[voice,name]
            spec = 20*np.log10(np.maximum(spectrum(y,1024,240),1e-6))
            image = ax.imshow(spec.T, extent=(0,len(y)/RATE,0,24), aspect="auto", origin="lower", vmin=-78, vmax=-20,
                              interpolation="nearest", cmap="magma")
            row = reports[voice,name]
            for edge in np.cumsum(row.get("dit_target_frames", []))[:-1]:
                ax.axvline(edge*.01, color="#57e5c5", lw=.75, ls=":")
            for item in row.get("vocoder_trace", [])[:-1]:
                ax.axvline(item["kept"][1]*.01, color="white", lw=.6, alpha=.5, ls="--")
            ax.set(ylabel="kHz", title=name, xlabel="Seconds")
        fig.colorbar(image, ax=list(axes[:,0]), label="dB relative to PCM full scale")
        fig.savefig(args.output / (f"spectrogram-{voice}-{'real' if names[0].startswith('real') else 'matrix'}.png"), dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(2,2, figsize=(13,7), constrained_layout=True)
    for voice, line in zip(VOICES, axes):
        for ax, labels in zip(line, (['A','B','C','D','E'],['scale-1.00','scale-1.10','punct','pause-200'])):
            for label in labels:
                y = waves.get((voice, "island-"+label))
                if y is None:
                    continue
                points, values, _, _ = f0_track(y)
                ax.plot(points, values, '.', markersize=2, label=label, alpha=.65)
            ax.legend(loc="upper right", ncols=2)
            ax.set(title=voice, xlabel="Seconds", ylabel="Estimated voiced F0 (Hz)")
    fig.savefig(args.output / "f0-comparison.png", dpi=130)
    plt.close(fig)


def blind(root):
    pairs = [(v,"island",a,b) for v in VOICES for a,b in
             [("A","B"),("A","C"),("A","D"),("A","E"),*( ("scale-1.00",name) for name in
               ("scale-1.05","scale-1.10","scale-1.15","punct","pause-100","pause-200","pause-300"))]]
    pairs += [("jsut","real","F-source","F"),("jsut","real","F","F-rknn")]
    rng = random.Random(60317)
    rng.shuffle(pairs)
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["编号", "金属音 A/B", "嗡鸣 A/B", "相位感 A/B", "音高不自然 A/B", "高频刺耳 A/B", "接缝点击 A/B",
                     "停顿与节奏偏好 A/B/相同", "整体偏好 A/B/相同", "问题时间点与备注"])
    html, key = [], []
    with zipfile.ZipFile(root / "blind-listening.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        for i, (voice, case, a, b) in enumerate(pairs, 1):
            arms = [a,b]
            rng.shuffle(arms)
            locations = [root/"renders"/voice/f"{case}-{arm}" for arm in arms]
            if not all((item / f"seed-{SEED}.wav").exists() for item in locations):
                continue
            tag = f"{i:02d}"
            for path, side in zip(locations,"AB"):
                bundle.write(path/f"seed-{SEED}.wav", arcname=f"{tag}-{side}.wav")
            text = json.loads((locations[0]/"report.json").read_text())["text"]
            html.append(f'<section><h2>{tag}</h2><p lang="ja">{escape(text)}</p>'
                        f'<p>A <audio controls preload="none" src="{tag}-A.wav"></audio> '
                        f'B <audio controls preload="none" src="{tag}-B.wav"></audio></p></section>')
            writer.writerow([tag])
            key.append({"id":tag,"reference":voice,"case":case,"A":arms[0],"B":arms[1]})
        bundle.writestr("index.html", '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>V5 Turbo 声学盲听</title>'
                        '<style>body{font:16px system-ui;max-width:850px;margin:2em auto;padding:0 1em}section{border-top:1px solid #bbb}'
                        'audio{width:260px;vertical-align:middle}</style><h1>V5 Turbo 声学盲听</h1>'
                        '<p>分别记录问题类型和时间点，再给出停顿、节奏和整体偏好。请填写 review.csv。</p>' + ''.join(html))
        bundle.writestr("review.csv", table.getvalue().encode("utf-8-sig"))
    write_json(root/"blind-answer-key.json",key)


def summarize_integration(root):
    location = root / "integrated"
    backend_reports = {name: json.loads((location / f"{name}.json").read_text())
                       for name in ("board", "cuda-live", "cuda-fixed")}
    quality = {}
    for voice in VOICES:
        report = json.loads((location / f"asr-{voice}.json").read_text())
        for entry in report["results"]:
            quality[voice, entry["case"], entry["seed"], entry["backend"]] = entry
    cases = {}
    for report in backend_reports.values():
        for entry in report["requests"]:
            cases.setdefault((entry["voice"], entry["case"], entry["seed"]), {})[entry["variant"]] = entry
    results = []
    for (voice, case, seed), variants in cases.items():
        directory = location / "renders" / voice
        paths = {name: directory / f"{case}-{name}" / f"seed-{seed}.wav" for name in variants}
        wav = {name: pcm(path) for name, path in paths.items()}
        board, alternate, fixed, live = (variants[name] for name in
                                         ("board", "board-candidate", "cuda-fixed", "cuda-live"))
        assert board["codes"] == alternate["codes"] == fixed["codes"]
        assert board["semantic_counts"] == alternate["semantic_counts"] == fixed["semantic_counts"]
        detail = {}
        for name, entry in variants.items():
            trace = entry["vocoder_trace"]
            input_path = directory / f"{case}-{name}" / f"vocoder-input-{seed}.npy"
            detail[name] = {
                "wav": str(paths[name]), "wav_sha256": digest(paths[name]),
                "sample_rate": RATE, "duration_s": entry["duration_s"], "rtf": entry["rtf"],
                "stages_ms": {key: entry[key] for key in ("front_ms", "s1_ms", "semantic_replay_ms",
                                                           "s2_ms", "dit_ms", "vocoder_ms", "total_ms")},
                "window_buckets": [window["bucket"] for window in trace],
                "vocoder_padding_frames": sum(window["padding_frames"] for window in trace),
                "vocoder_overlap_frames": sum(high-low for low, high in (window["input"] for window in trace))
                                          - entry["target_mel_frames"],
                "vocoder_input": mel_stats(input_path) if input_path.exists() else None,
                "asr": quality[voice, case, seed, name],
            }
        compared = {
            "board_candidate_minus_board_ms": alternate["total_ms"] - board["total_ms"],
            "candidate_vocoder_minus_board_ms": alternate["vocoder_ms"] - board["vocoder_ms"],
            "board_candidate_pcm_identical": bool(np.array_equal(wav["board"], wav["board-candidate"])),
            "board_vs_candidate": pair(wav["board"], wav["board-candidate"]),
            "board_vs_cuda_fixed": pair(wav["board"], wav["cuda-fixed"]),
            "cuda_live_codes_identical_to_board": live["codes"] == board["codes"],
        }
        results.append({"voice": voice, "case": case, "seed": seed, "matched_codes": True,
                        "measurements": detail, "comparisons": compared})
    summaries = {}
    for case in sorted({row["case"] for row in results}):
        group = [row for row in results if row["case"] == case]
        summaries[case] = {key: median(row["comparisons"][key] for row in group)
                           for key in ("board_candidate_minus_board_ms", "candidate_vocoder_minus_board_ms")}
    output = {"backends": {name: {k: v for k, v in report.items() if k != "requests"}
                            for name, report in backend_reports.items()},
              "paired_deltas_p50": summaries, "requests": results}
    write_json(location / "summary.json", output)
    diagnostic = root / "diagnostic-results.json"
    if diagnostic.exists():
        existing = json.loads(diagnostic.read_text())
        existing["integrated_summary"] = str(location / "summary.json")
        existing["integrated_paired_deltas_p50"] = summaries
        write_json(diagnostic, existing)


def main(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "GPT_SoVITS"))
    from text.symbols2 import symbols, pu_symbols

    blockers = set(pu_symbols) | {"_", "sil", "pau", "^", "$", "[", "]", "#"}
    labels = Path("output/v5turbo-s1-independent/labels-aligned.jsonl")
    teacher = {voice: sorted([row for line in labels.read_text().splitlines() if
                             (row := json.loads(line))["source"]=="teacher" and row["case"]=="island" and row["reference"]==voice],
                            key=lambda row: row["index"]) for voice in VOICES}
    waves, reports, quality, results = {}, {}, {}, {}
    for voice in VOICES:
        path = args.output / f"asr-{voice}.json"
        if path.exists():
            for row in json.loads(path.read_text())["results"]:
                quality[voice, f"{row['case']}-{row['backend']}"] = row
        for wav in sorted((args.output / "renders" / voice).glob("*/seed-*.wav")):
            key = voice, wav.parent.name
            data = pcm(wav)
            waves[key] = data
            row = json.loads(wav.with_suffix(".json").read_text())
            reports[key] = row
            metrics = description(data)
            metrics.update({"sample_rate": RATE, "duration_s": len(data)/RATE, "path": str(wav), "report": str(wav.with_suffix(".json")),
                            "wav_sha256": digest(wav), "semantic_count":sum(row["semantic_counts"])})
            for file in ("mel.npy", "vocoder-input.npy", "noise.npy"):
                if (wav.parent/file).exists():
                    metrics[file] = mel_stats(wav.parent/file)
            if key in quality:
                metrics["asr"] = quality[key]
            results["/".join(key)] = metrics
    comparisons, duration = {}, {}
    for voice in VOICES:
        a = waves[voice,"island-A"]
        row = reports[voice,"island-A"]
        for label in ("B","C","D"):
            other = waves.get((voice,"island-"+label))
            if other is None:
                continue
            comparison = pair(a, other, [x[2] for x in row["plan"][:-1]])
            comparison["dit_boundary"] = pair(a, other, np.cumsum(row["dit_target_frames"])[:-1].tolist())["boundary_rmse_10ms"]
            if label == "B":
                assert reports[voice,"island-B"]["mel_input_sha256"] == results[f"{voice}/island-A"]["vocoder-input.npy"]["sha256"]
            else:
                assert reports[voice,"island-"+label]["codes"] == row["codes"]
                assert results[f"{voice}/island-{label}"]["noise.npy"]["sha256"] == results[f"{voice}/island-A"]["noise.npy"]["sha256"]
            comparisons[f"{voice}/A-{label}"] = comparison
        for label in ("B-candidate",):
            candidate = waves.get((voice,"island-"+label))
            if candidate is not None:
                comparisons[f"{voice}/B-{label}"] = pair(waves[voice,"island-B"], candidate,
                    [entry[2] for entry in reports[voice,"island-"+label]["plan"][:-1]])
        proxy = reports.get((voice,"island-scale-1.00"))
        if proxy and proxy["semantic_counts"] == row["semantic_counts"]:
            for label in ("A","B","C","D"):
                name = "island-"+label
                if (voice,name) in waves:
                    results[f"{voice}/{name}"]["predicted_consonant_context"] = phone_context(
                        waves[voice,name], row["semantic_counts"], proxy["durations"], symbols, blockers)
        count = mora_count(row["text"])
        duration[voice] = {}
        for name in [key[1] for key in waves if key[0] == voice and (key[1].startswith(("island-scale", "island-pause", "island-punct")) or key[1]=="island-E")]:
            measured = results[f"{voice}/{name}"]
            meta = reports[voice,name]
            stops = [end-start for start,end in measured["pause_intervals_s"]]
            seconds = measured["duration_s"]
            phones = sum(len(r["phones"]) for r in meta.get("durations", []))
            vector = meta.get("durations") or (teacher[voice] if name=="island-E" else [])
            articulation = {}
            if vector and len(vector)==len(meta["semantic_counts"]) and "pause_each_ms" not in meta:
                articulation = phone_context(waves[voice,name], meta["semantic_counts"], vector, symbols, blockers)
            duration[voice][name] = {"tokens": measured["semantic_count"], "seconds": seconds, "morae": count,
                                     "mora_per_second": count/seconds, "internal_pauses": len(stops),
                                     "pause_total_s": sum(stops), "pause_durations_ms": [round(t*1000) for t in stops],
                                     "nonpause_mora_per_s": count/max(.01,seconds-sum(stops)),
                                     "predicted_ms_per_s1_position": measured["semantic_count"]*40/phones if phones else None,
                                     "articulation": articulation, "asr": measured.get("asr")}
    comparisons["jsut/F-source-F"] = pair(waves["jsut","real-F-source"], waves["jsut","real-F"])
    if ("jsut","real-F-rknn") in waves:
        comparisons["jsut/F-F-rknn"] = pair(waves["jsut","real-F"], waves["jsut","real-F-rknn"])
    write_json(args.output / "diagnostic-results.json", {"renders":results,"comparisons":comparisons})
    failures = [json.loads(path.read_text()) | {"name":path.stem} for path in (args.output / "failures").glob("*.json")]
    write_json(args.output / "duration-results.json", {"measurements":duration,"failures":failures})
    draw(args, waves, reports)
    blind(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--integrated-only", action="store_true")
    args = parser.parse_args()
    if args.integrated_only:
        summarize_integration(args.output)
    else:
        main(args)
