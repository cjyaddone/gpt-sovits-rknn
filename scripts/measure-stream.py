"""Measure PCM arrival, validate WAV replay and keep per-request metrics without job IDs."""
import argparse
import io
import json
import time
import wave
from pathlib import Path
from urllib.request import Request, urlopen

CASES = {
    "short": "ここに置いておきますね。",
    "normal": "朝の仕事が終わったら、窓を開けて、ゆっくりお茶を飲みましょう。",
    "story": "朝の仕事が終わったら、窓を開けて、ゆっくりお茶を飲みましょう。みんなが帰ったあと、少しだけここで休んでもいいですか？明日は少し早く起きて、お店の前に花を飾るつもりです。",
}


def measure(base, case, seed):
    def request(endpoint, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = Request(base + endpoint, data=data, headers={"Content-Type": "application/json"})
        return urlopen(req, timeout=120)

    with request("/healthz") as response:
        health = json.load(response)
    if health["running"] or health["queued"] or "stream" not in health["voices"]:
        raise RuntimeError("Expected an idle streaming instance")
    start = time.perf_counter()
    with request("/api/jobs", {"voice": "stream", "language": "ja", "text": CASES[case], "seed": seed}) as response:
        path = "/api/jobs/" + json.load(response)["id"]
    pcm = bytearray()
    first = None
    lag = 0.0
    with request(path + "/stream") as response:
        while block := response.read1(65536):
            now = time.perf_counter()
            if first is None:
                first = now
            lag = max(lag, now - first - len(pcm) / 96000)
            pcm.extend(block)
    with request(path) as response:
        job = json.load(response)
    if job["status"] != "done" or not pcm:
        raise RuntimeError(job["error"] or "Empty PCM")
    with request(path + "/audio") as response, wave.open(io.BytesIO(response.read())) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (48000, 1, 2) or f.readframes(f.getnframes()) != pcm:
            raise RuntimeError("Stream and WAV differ")
    m = job["metrics"]
    return dict(case=case, seed=seed, first_http_ms=round((first-start)*1000, 2),
                late_ms=round(lag*1000, 2), queue_ms=round(job["queue_ms"], 2),
                steps=[c["steps"] for c in m["stream_chunks"]], wav_match=True,
                **{k: m[k] for k in ("first_pcm_ms", "duration_s", "total_ms", "rtf", "npu_masks", "semantic_tokens")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:7865")
    parser.add_argument("--seed", type=int, default=876)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("stream-results.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    measure(args.base, "short", args.seed)
    rows = []
    for _ in range(args.repeats):
        for name in CASES:
            row = measure(args.base, name, args.seed)
            print(json.dumps(row), flush=True)
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=2) + "\n")
