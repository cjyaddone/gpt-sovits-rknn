![GPT-SoVITS RKNN on RK3588S](assets/hero.svg)

<p align="center">
  <strong>English</strong>　·　<a href="README.zh-CN.md">简体中文</a>　·　<a href="docs/deployment.md">Deployment (中文)</a>　·　<a href="docs/experiments.md">Experiments (中文)</a>　·　<a href="benchmarks/">Measurements</a>
</p>

# Offline multilingual speech synthesis on RK3588S

This port of GPT-SoVITS V5 Turbo runs the text frontend, reference encoder, semantic generator and acoustic pipeline on an 8 GB RK3588S. A browser can play 48 kHz PCM as it arrives and download the finished WAV.

**English · Mandarin · Cantonese · Japanese · Korean**

The streaming model supports all 11 upstream language modes. It can identify language changes within a sentence, or you can set the transcript and target languages separately. [Language setup and API](docs/languages.md)

| Workload | Measured result | Execution path |
|---|---|---|
| Interactive reading | **2.76 s** median to browser playback, all 6 warm requests under 3 s | Autoregressive S1 on Cortex-A76, full 22-layer DiT, pipelined vocoder |
| Full utterances | **7.31 → 4.41 s** median generation time for **10.00 s** of audio, RTF **0.441** | Japanese masked S1, 11-layer two-step DiT, RKNN WaveNet, mixed vocoder windows |

Both benchmarks used Japanese text, warm models and one request at a time. The playback measurement includes transport and browser buffering through the Web Audio output clock. It excludes physical speaker latency. Each of five variants generated two naturally ten-second utterances three times each. [Measurements and methodology](benchmarks/README.md)

## Moving work between the CPU and NPU

```mermaid
flowchart LR
    T["Input text"] --> P["Language routing<br/>and phonemes"]
    P --> A["ARM · Autoregressive S1<br/>INT8 dot products + KV cache"]
    P -->|Japanese| B["NPU · Masked S1<br/>4 decoding rounds"]
    R["Reference audio<br/>and transcript"] --> C["Cached reference<br/>features"]
    C --> A & B
    A --> S["S2 conditioning<br/>ARM + RKNN WaveNet"]
    B --> S
    S --> D["DiT<br/>Mel spectrogram"]
    D --> V["Vocoder<br/>48 kHz PCM"]
    V --> W["Web Audio / WAV"]
    style A fill:#d4f6ea,stroke:#16836a,color:#063d35
    style B fill:#ffedcd,stroke:#ba802a,color:#573909
```

The [streaming scheduler](tools/v5turbo_stream.py) starts with 44 semantic tokens, then uses 50 per chunk. An [ARM kernel](tools/v5turbo_ar_arm.c) performs row-wise INT8 dot products and appends to a preallocated KV cache. The NPU runs WaveNet, DiT and the vocoder. The scheduler selects two to four DiT steps based on available playback time. We ran nine requests with the [original graphs](benchmarks/stream.json) and nine with [rebuilt graphs](benchmarks/stream-rebuild.json). Each response matched the PCM in its own downloaded WAV file byte for byte.

The [throughput path](tools/v5turbo_s1_long.py) predicts phoneme durations and decodes semantic tokens in parallel. After this change, the diffusion transformer dominated long-form latency. The following experiments isolate the effect of reducing depth, reducing sampling steps and accelerating the remaining convolutional stages.

![10 s of audio generated in 4.41 s, separate streaming playback P50 of 2.76 s](assets/latency.svg)

The left panel measures complete synthesis of exactly 10 seconds of audio. The right panel measures how soon a separate AR streaming model starts playback for the same texts, with one fixed reference. The resulting clips were 9.84 and 10.32 seconds long. [Browser results](benchmarks/playback.json) · [Playwright benchmark](scripts/measure-playback.cjs)

The combined path reduced median elapsed time by **39.6%** relative to the same semantic student with the original two-step DiT. [Ten-second runs](benchmarks/ten/) · [Benchmark script](scripts/measure-ten.py)

In a separate long-form experiment, ASR phoneme error rate fell from 6.68% to 4.45%, while deletions increased from three to six across 988 target phonemes. The distilled 22-layer one-step model had just one deletion at 8.82 s. These small tests cannot establish listener preference or rule out metallic artifacts. [Paired records](benchmarks/acoustic-runs.json) · [Listening notes](docs/lab/blind-review.md)

### Selected experiments

| Experiment | Finding |
|---|---|
| [Autoregressive RKNN cache layout](docs/lab/s1-cache-layout-results.md) | Native FP16 buffers and per-head KV updates cut median decode time from 117.3 to 59.2 ms/token. This was a separate prototype. |
| [Training on deployment-style phrases](docs/lab/s1-independent.md) | Phoneme deletions fell from 62 to 5 on eight board requests. |
| [WaveNet as 2D convolutions](tools/v5turbo_wavenet.py) | A fixed 1,912-frame input took 0.180 s on the NPU versus 1.268 s on the CPU. |
| [Vocoder windows](docs/lab/vocoder-quality.md) | Mixing 136 and 408 frames saved 11.2% on one 19.88 s Mel input with identical PCM. A 512-frame graph failed numerical checks. |

## Verify the results

Run from the repository root with Python 3.11 or newer. These checks use the standard library and archived JSON files.

```bash
python scripts/report.py
python -m unittest discover -s tests -v
```

Run `bash scripts/verify.sh` with Node.js installed to include browser JavaScript and shell syntax checks.

For inference, start with the [streaming deployment guide](docs/deployment.md). It uses stock V5 Turbo weights and an authorized reference recording with its transcript. The throughput path uses a Japanese-only S1 student and a distilled DiT. Both require separately trained checkpoints. Weights, voice recordings, compiled binaries and user history are excluded.

## Run the streaming WebUI

After [building the board libraries and preparing the weights](docs/deployment.md), install the [English frontend and dictionaries](docs/languages.md) for the default text language. Place an authorized PCM16 recording and its exact transcript in `runtime/reference.wav` and `runtime/reference.txt`. Set the reference language to match that recording. This example uses English for both.

```bash
python tools/v5turbo_webui.py --mode stream --reference-language en \
  --board-root runtime --state "$HOME/.local/share/gpt-sovits-rknn"
```

Open [the local WebUI](http://127.0.0.1:7865), choose **Try an example**, then **Generate**. The streaming UI starts in English and remembers the last selected text language. The API also defaults to English for streaming. Pass `"language": "ja"` to synthesize Japanese. The fast profile accepts Japanese only.

### Live preview

The interface offers playback, WAV downloads, a single inference queue, per-stage timings, latency percentiles and CSV export. This screenshot shows an English request after warm-up. The first PCM time is measured on the board. Browser playback also includes network transfer and buffering.

![Web interface with language selection and stage timings on RK3588S](assets/webui-stream.png)

[Japanese throughput profile](assets/webui.png) · [Language checks](benchmarks/languages.json)

[Backend](tools/v5turbo_webui.py) · [Web Audio player](tools/v5turbo_webui_static/app.js) · [HTTP benchmark](scripts/measure-stream.py) · [User service](scripts/gpt-sovits-rknn.service)

Independent port of [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/6d51ffceafbf240145619af4c92408a6e54b7924). [MIT license](LICENSE) · [Attribution and dependencies](NOTICE.md)
