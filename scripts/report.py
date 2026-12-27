"""Recompute the published board metrics. Standard library only."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "benchmarks" / f"{name}.json").read_text(encoding="utf-8"))


def paired():
    """Match by case, voice and seed, keeping the separately sized folded experiment apart."""
    records = read("acoustic-runs")
    variants = ("control", "plain-one", "half-two", "full-one", "combined")
    pairs = {}
    baseline_keys = None
    for name in variants:
        rows = [r for r in records if r["variant"] == name and r["case"] in ("atelier", "island")]
        keys = {(r["case"], r["reference"], r["seed"]) for r in rows}
        if len(keys) != 4 or len(rows) != 4 or (baseline_keys is not None and keys != baseline_keys):
            raise ValueError(f"Unpaired requests for {name}")
        baseline_keys = keys
        errors = sum(r["deletions"] + r["substitutions"] + r["insertions"] for r in rows)
        units = sum(r["reference_units"] for r in rows)
        pairs[name] = dict(
            total_s=median(r["total_ms"] for r in rows) / 1000,
            dit_s=median(r["dit_ms"] for r in rows) / 1000,
            audio_s=median(r["duration_s"] for r in rows),
            rtf=median(r["total_ms"] / (1000 * r["duration_s"]) for r in rows),
            deletions=sum(r["deletions"] for r in rows), per=errors / units,
        )
    return pairs


def ten_seconds():
    """Only include matched, natural 250-token outputs, with no resampling."""
    variants = ("control", "plain-one", "full-one", "half-two", "combined")
    scores = {}
    reference = None
    for name in variants:
        rows = read(f"ten/{name}")
        matched = {}
        for row in rows:
            key = tuple(row[k] for k in ("case", "reference", "seed", "repeat"))
            if (key in matched or row["variant"] != name or row["duration_s"] != 10
                    or row["target_mel_frames"] != 1000 or sum(row["semantic_counts"]) != 250):
                raise ValueError(f"Unexpected ten-second request for {name}: {key}")
            matched[key] = row["semantic_counts"]
        if len(matched) != 6 or (reference is not None and matched != reference):
            raise ValueError(f"Unpaired ten-second requests for {name}")
        reference = matched
        seconds = [row["total_ms"] / 1000 for row in rows]
        scores[name] = dict(total_s=median(seconds), rtf=median(seconds) / 10,
                            minimum=min(seconds), maximum=max(seconds))
    return scores


def playback():
    rows = read("playback")
    expected = {(name, i) for name in ("museum", "atelier") for i in (1, 2, 3)}
    if len(rows) != 6 or {(r["case"], r["repeat"]) for r in rows} != expected:
        raise ValueError("Incomplete browser measurements")
    times = [r["playback_ms"] / 1000 for r in rows]
    return dict(p50=median(times), minimum=min(times), maximum=max(times),
                below=sum(t < 3 for t in times), count=len(rows))


def streaming(dataset="stream"):
    rows = read(dataset)
    for case in ("short", "normal", "story"):
        batch = [r for r in rows if r["case"] == case]
        first = [r["first_http_ms"] / 1000 for r in batch]
        yield case, dict(
            n=len(batch), first_s=median(first), max_first_s=max(first),
            duration_s=median(r["duration_s"] for r in batch),
            total_s=median(r["total_ms"] for r in batch) / 1000,
            rtf=median(r["rtf"] for r in batch),
        )


if __name__ == "__main__":
    short = ten_seconds()
    print("RK3588S · 10.00 seconds of output · two inputs × three repeats")
    for name, s in short.items():
        print(f"{name:11}  P50 {s['total_s']:.2f}s   RTF {s['rtf']:.3f}  "
              f"range {s['minimum']:.2f}–{s['maximum']:.2f}s")
    print(f"Latency reduction  {1-short['combined']['total_s']/short['control']['total_s']:.1%}\n")
    timing = playback()
    print(f"AR · Web Audio start P50 {timing['p50']:.2f}s  "
          f"range {timing['minimum']:.2f}–{timing['maximum']:.2f}s  "
          f"under 3 seconds {timing['below']}/{timing['count']}")
    scores = paired()
    print("RK3588S · long-form · four paired requests per variant")
    print("variant      audio     total       DiT     RTF     PER  deletions")
    for name, s in scores.items():
        print(f"{name:11} {s['audio_s']:5.2f}s   {s['total_s']:6.2f}s   {s['dit_s']:5.2f}s   "
              f"{s['rtf']:.3f}  {s['per']:6.2%}   {s['deletions']:3d}")
    print(f"End-to-end latency reduction  {1-scores['combined']['total_s']/scores['control']['total_s']:.1%}")
    print("\nRK3588S · AR streaming · localhost HTTP")
    print("case        n     audio   first P50   first max     total     RTF")
    for name, s in streaming():
        print(f"{name:10} {s['n']:2}   {s['duration_s']:6.2f}s      {s['first_s']:.2f}s       "
              f"{s['max_first_s']:.2f}s    {s['total_s']:6.2f}s   {s['rtf']:.3f}")

    for dataset in ("stream", "stream-rebuild"):
        rows = read(dataset)
        first = [r["first_http_ms"] / 1000 for r in rows]
        matches = sum(r["wav_match"] for r in rows)
        print(f"{dataset:16} HTTP first PCM P50 {median(first):.2f}s  "
              f"range {min(first):.2f}–{max(first):.2f}s  WAV matches {matches}/{len(rows)}")
