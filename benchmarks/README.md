# Measurements

[Home](../README.md) · [Experiments](../docs/experiments.md) · [Deployment](../docs/deployment.md) · [简体中文](README.zh-CN.md)

Run `python scripts/report.py` from the repository root to recompute the results from the raw data using the Python standard library. Run `python scripts/plot.py` to regenerate the chart. Timings depend on the model, reference audio, input text, thread count, and background load.

## Time to browser playback

A workstation running headless Chromium connected to the streaming WebUI on the RK3588S over an SSH tunnel. The test used the two texts from the 10-second benchmark, museum and atelier, with a fixed Ri05 reference, Japanese text, and seed 876. The autoregressive model generated 9.84 and 10.32 s of audio. Each text ran once for warm-up, then three more times in alternating order. The warm-ups started playback in 3.35 and 2.77 s. The six subsequent runs had a median of **2.76 s** and ranged from 2.70 to 2.77 s. [Raw timings](playback.json) · [Test inputs](../scripts/ten-inputs.json)

Timing starts when the text form is submitted. The script records the scheduled start of the first `AudioBufferSourceNode` and polls `AudioContext.getOutputTimestamp()`. Once the output clock passes the scheduled start, the script uses that timestamp to calculate when the first sample reached the output. The measurement includes request submission, queuing, inference, transfer, browser scheduling, and about 50 ms of initial buffering. It ends at the browser's virtual audio output, before physical speaker latency and sound propagation. The test includes any silence at the start of the clip. The live UI indicator estimates start time from the schedule. [Playwright script](../scripts/measure-playback.cjs)

Install Playwright and Chromium on the workstation. Start the streaming service with no pending requests and forward its loopback port before running the test. New results are written to `build/` by default. [SSH forwarding](../docs/deployment.md#launch-the-webui)

```bash
npm install --prefix build/browser playwright
export NODE_PATH="$PWD/build/browser/node_modules"
build/browser/node_modules/.bin/playwright install chromium
node scripts/measure-playback.cjs http://127.0.0.1:7865
```

## Time to first PCM over HTTP

The nine requests used the upstream-weight streaming profile on an 8 GB RK3588S with a Ri05 reference and seed 876. The process was pinned to CPUs 4–7. Another inference service was loaded but idle. After one short warm-up, the client ran three rounds in serial, ordered short, normal, then story. [Raw timings](stream.json) · [Inputs and HTTP client](../scripts/measure-stream.py)

| Input | Runs | Audio length | First PCM P50 | Slowest first PCM | Synthesis P50 | Median RTF |
|---|---:|---:|---:|---:|---:|---:|
| short | 3 | 1.52 s | 2.10 s | 2.13 s | 2.20 s | 1.450 |
| normal | 3 | 4.56 s | 2.54 s | 2.60 s | 4.85 s | 1.065 |
| story | 3 | 13.08 s | 2.56 s | 2.59 s | 11.79 s | 0.901 |

- `first_http_ms` starts at the local POST and ends when the streaming client receives the first PCM. It includes queuing and stream connection setup. Across all nine requests, the median was 2.53 s and the range was 2.07–2.60 s. The test used a warm local service and ended before browser or speaker playback.
- `first_pcm_ms` is the server's time to generate the first chunk. `total_ms` measures synthesis time. RTF is synthesis time divided by generated audio length, calculated per request before taking the median. Fixed overhead accounts for a larger share of short requests.
- `late_ms` measures the largest delay after the first chunk relative to the available playback time. Mono 48 kHz PCM16 contains 96,000 bytes per second. All nine local runs reported zero delay by this measure.
- `wav_match` compares the streamed PCM byte for byte with the WAV saved for the same request. `steps` records the actual DiT steps taken for each chunk. The comparison checks data delivery.

### Recompiled ONNX graphs

Exporting the three ONNX graphs again from upstream weights produced byte-identical ONNX files. The resulting RKNN rebuilds had the same file sizes as the original graphs and different hashes. Both sets ran on the same device. [Export and compilation](../docs/deployment.md#export-and-compile-on-the-host)

| Graphs | Requests | First PCM P50 | First PCM range | Maximum delivery delay | PCM matches saved WAV |
|---|---:|---:|---:|---:|---:|
| [Original](graphs.sha256) · [Data](stream.json) | 9 | 2.53 s | 2.07–2.60 s | 0 ms | 9/9 |
| [Rebuilt](rebuild.sha256) · [Data](stream-rebuild.json) | 9 | 2.54 s | 2.07–2.63 s | 0 ms | 9/9 |

The second round reused the inputs, warm-up, and seed. Paired outputs had identical durations. The adaptive scheduler used a different step sequence in one long request. The PCM checks were performed within each request. On the fixed Mel replay, both vocoders had 1.34% relative RMSE against FP32. [Original vocoder replay](vocoder-replay.json) · [Rebuilt vocoder replay](vocoder-rebuild.json)

## 10-second full synthesis

The benchmark fixes the D student and seed 876. It pairs the museum text with Ri05 and atelier with JSUT. Those pairs were selected because the model naturally predicts exactly 250 semantic codes for each. Every request runs the frontend, S1, S2, DiT, and vocoder and produces 1,000 Mel frames and 480,000 audio samples at the model's natural pace. [Board script](../scripts/measure-ten.py) · [Test inputs](../scripts/ten-inputs.json)

Each variant was loaded separately. The test warmed up on each input once and alternated between them for three timed rounds. The chart uses the median of six measurements per variant across two distinct texts. Timing starts with text processing and ends at waveform generation. Model loading, reference preprocessing, file writes, and network transfer happen outside that interval. The process used four threads on CPUs 4–7 of an 8 GB RK3588S, with another service resident on the board.

| Variant | P50 | RTF | Range |
|---|---:|---:|---:|
| [22 layers, two steps](ten/control.json) | 7.31 s | 0.731 | 7.30–7.33 s |
| [22 layers, one step without distillation](ten/plain-one.json) | 5.06 s | 0.506 | 5.05–5.20 s |
| [22 layers, one step with distillation](ten/full-one.json) | 5.08 s | 0.508 | 5.06–5.12 s |
| [11 layers, two steps with distillation](ten/half-two.json) | 5.12 s | 0.512 | 5.10–5.13 s |
| [11 layers, two steps, NPU WaveNet, 136 and 408-frame windows](ten/combined.json) | **4.41 s** | **0.441** | 4.41–4.43 s |

The combined profile cut latency by **39.6%**, calculated from unrounded medians. Each request generated three DiT chunks of 332, 332, and 336 frames. The combined vocoder used windows of 408, 408, 136, and 136 frames. The long-form test makes different use of window capacity and amortizes fixed overhead across more audio.

To reproduce the runs, prepare the fast profile on the board and place the original 512-frame, two-step graph and the distilled 22-layer, one-step graph in `runtime/s1-independent/variants/` as `dit-512.rknn` and `dit-full-one.rknn`. Use the original reference recordings and D weights. The script stops and reports any output whose duration differs from 10 s. [Fast profile setup](../docs/deployment.md#set-up-the-fast-profile)

```bash
for variant in combined control plain-one full-one half-two; do
  taskset -c 4-7 python scripts/measure-ten.py "$variant" --root runtime --out build/ten
done
```

## Long-form regression and quality

The archive contains 34 runs, including an expanded control group and a smaller constant-folding test. The table uses the atelier and island texts crossed with Ri05 and JSUT and seed 876, yielding four matched requests per variant. The S1 student is D throughout. Median audio length is 19.18 s. Reported times are medians per variant. [Raw runs](acoustic-runs.json) · [Acoustic summary](acoustic-summary.json)

| Variant | DiT | End to end | RTF | PER | Deletions |
|---|---:|---:|---:|---:|---:|
| control · original 22 layers, two steps | 7.92 s | 12.62 s | 0.664 | 6.68% | 3 |
| plain-one · one step without distillation | 4.20 s | 8.86 s | 0.468 | 6.98% | 5 |
| half-two · distilled 11 layers, two steps | 4.29 s | 8.91 s | 0.472 | 4.05% | 2 |
| full-one · distilled 22 layers, one step | 4.19 s | 8.82 s | 0.467 | 5.87% | 1 |
| combined · 11 layers, two steps, NPU WaveNet, mixed windows | 4.27 s | 7.86 s | 0.410 | 4.45% | 6 |

The combined profile reduced the median end-to-end time by 37.7% relative to the control. The sum of the stage medians can differ from the median total time.

Phoneme error rate (PER) counts insertions, deletions, and substitutions across 988 reference phonemes. It includes ASR errors. This run used local Whisper base, Japanese recognition, and segments of approximately seven seconds. The analysis retained all outliers. Compare PER within matched runs because ASR segmentation varies between some tests. [ASR protocol](asr-protocol.json)

## Additional records

- The graph manifest records hashes of the exported ONNX graphs and tested RKNN files. Weights, compiler settings, and metadata can change those hashes. Verify numeric results with fixed-input replay. [Graph hashes](graphs.sha256) · [Vocoder replay](vocoder-replay.json)
- The baseline, reference encoder, FP32 comparison, and fixed-length DiT datasets help trace numerical differences. [CUDA baseline](baseline.json) · [Reference conditioning](reference.json) · [FP32 comparison](fp32.json) · [DiT buckets](dit-buckets.json)
- The S1 datasets cover decoding, cache layout, student training, long-form generation, and phrase splitting. [S1 decoding](s1.json) · [Cache layout](s1-layout.json) · [Students](s1-students.json) · [Long form](s1-long.json) · [Phrase splitting](s1-independent.json)
- The distillation and vocoder records include training or component timings. The published data support re-aggregation. Repeating training, ASR, or the listening tests requires separate models and data. [11-layer, two-step DiT](dit-half-two.json) · [22-layer, one-step DiT](dit-full-one.json) · [Vocoder windows](vocoder-windows.json)
