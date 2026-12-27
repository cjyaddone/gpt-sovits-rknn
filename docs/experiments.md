# Experiments

[Home](../README.md) · [Measurements](../benchmarks/README.md) · [Deployment](deployment.md) · [简体中文](experiments.zh-CN.md)

This index tracks the questions, inputs, hardware, and decisions from each round. Early planning figures are estimates. The paired runs and board logs provide the measured results. The detailed lab reports linked below are in Chinese. Training audio, line-level labels, model weights, and intermediate tensors stay in the experiment environment.

## From the CUDA baseline to on-board synthesis

| Experiment | Question and result | Report and implementation |
|---|---|---|
| Port and initial board checks | Fixed inputs isolate errors introduced during export, compilation, or execution. The study covers individual blocks, split graphs, and complete graphs. Quantization and linear attention were follow-up ideas. | [Lab report](lab/plan.md) · [Baseline](../tools/v5turbo_baseline.py) · [Vocoder](../tools/v5turbo_vocoder.py) · [C replay](../tools/v5turbo_vocoder_board.c) |
| End-to-end profiling | Swapping Mel spectrograms between the host and board traces where waveform errors originate. Reference features can be cached across requests with the same recording. | [Lab report](lab/inference-analysis.md) · [Reference encoder](../tools/v5turbo_reference.py) · [CUDA timings](../benchmarks/baseline.json) |
| Full pipeline with the upstream S1 | CPU and full-graph NPU inference were timed separately for handoff, per-token decoding, and time to first PCM. | [Lab report](lab/integrated-s1-results.md) · [Pipeline](../tools/v5turbo_integrated.py) · [Quality comparison](../tools/v5turbo_integrated_quality.py) |
| DiT frame buckets and sampling steps | The experiment crossed 512, 384, and 256 frames with two or four steps. With 128 target frames, changing from 512 frames and four steps to 256 frames and two steps cut acoustic processing from 3.167 to 0.809 s and shortened the reference window. | [Lab report](lab/dit-buckets.md) · [Export](../tools/v5turbo_dit.py) · [Bucket benchmark](../tools/v5turbo_dit_buckets.py) · [Euler loop](../tools/v5turbo_dit_board.c) |

## Autoregressive S1 and cache layout

| Experiment | Question and result | Report and implementation |
|---|---|---|
| Separate prefill and decode | With one fixed reference, the tests compare CPU, hybrid, and full-graph RKNN execution. Repeated K/V transfers can offset faster matrix operations. | [Lab report](lab/s1-rkllm.md) · [S1 export](../tools/v5turbo_s1.py) · [Board probe](../tools/v5turbo_s1_board.c) |
| Graph capacity, persistent buffers, and a fixed prefix | With 64 valid history positions, increasing compiled capacity still slowed decoding. Native FP16 buffers cut latency from 288.8 to 114.7 ms/token in a separate test with 403 positions. | [Lab report](lab/s1-decode-experiments.md) · [Native I/O](../tools/v5turbo_s1_zero_copy.c) · [Teacher](../tools/v5turbo_s1_teacher.py) |
| K/V layout ablation | The study measures per-head layout and removal of concatenation separately, checking logits, the K/V cache, and sampling at each step. A 403-position graph can run slower than an aligned 416-position graph. | [Lab report](lab/s1-cache-layout-results.md) · [Trace tool](../tools/v5turbo_s1_layout_trace.py) · [Raw timings](../benchmarks/s1-layout.json) |

The custom RKLLM 2.0.0 converter produced a model file, but the runtime expected normalization parameters absent from the upstream S1. Replacing the original attention mask with a fully causal mask yielded 20.47% relative RMSE in the final hidden state. These results kept RKLLM out of the deployment profiles. [Model mapping](../tools/v5turbo_s1_rkllm_model.py) · [Converter](../tools/v5turbo_s1_rkllm.py) · [Board check](../tools/v5turbo_s1_rkllm_board.cpp)

## Semantic distillation and missing phonemes

| Experiment | Question and result | Report and implementation |
|---|---|---|
| One-pass and masked students | Both models use the same estimated duration labels. The study compared one-pass prediction with one, two, four, and eight rounds of masked decoding, then selected four rounds as the speed–quality trade-off. | [Lab report](lab/s1-students.md) · [Training data](../tools/v5turbo_s1_student_data.py) · [Model](../tools/v5turbo_s1_student.py) · [Training and evaluation](../tools/v5turbo_s1_student_run.py) |
| Duration and soft alignment ablations | Swap teacher and student durations and vary fixed output length, cross-attention, and labels from recordings. | [Lab report](lab/s1-ablation.md) · [Codes from recordings](../tools/v5turbo_s1_student_real.py) · [Export](../tools/v5turbo_s1_student_rknn.py) · [Board runner](../tools/v5turbo_s1_student_board.c) |
| Long-form errors | Review the effect of phrase splitting, speech rate, pauses, and sentence endings on ASR results. | [Lab report](lab/s1-long-quality.md) · [Synthesis](../tools/v5turbo_s1_long.py) · [Quality evaluation](../tools/v5turbo_s1_long_quality.py) |
| Fixed semantic codes | Replay identical codes to isolate S2 and vocoder behavior. Verify target frames, reference frames, and overlap for each window. | [Lab report](lab/long-audit.md) · [S2 profile](../tools/v5turbo_s2_profile.py) |
| Duration experiments A–D | A rebuilds phrase splits, B adds cumulative boundary loss, C perturbs durations and resamples, and D applies both mechanisms. | [Lab report](lab/s1-duration-ablation.md) · [Experiment driver](../tools/v5turbo_s1_duration_experiment.py) |
| Independent evaluation | Use 23 utterances, two references, and three seeds. On a board subset, C had lower overall phoneme error rate and D had fewer deletions. | [Lab report](lab/s1-independent.md) · [Grouping, alignment, and summary](../tools/v5turbo_s1_independent.py) |

## Acoustic graphs and quality

- The acoustic study covers 11 layers with two steps, 22 layers with one step, folding constants in the one-step time modulation, WaveNet, and mixed vocoder windows. Folding reduced the one-step graph from 656 to 386 MiB. The folded graph was checked on two requests. [Lab report](lab/acoustic-round.md) · [DiT distillation](../tools/v5turbo_dit_distill.py) · [WaveNet](../tools/v5turbo_wavenet.py) · [Paired benchmark](../tools/v5turbo_acoustic_bench.py)
- The listening report contains 15 blind comparisons across S1, DiT, and original recordings. One listener preferred D in all four on-board comparisons and rated the distilled 11-layer, two-step model equal to the original two-step model in all four GPU comparisons. [Listening notes](lab/blind-review.md)
- The vocoder study replays fixed Mel tensors, examines spectral convergence, F0, and seams, and reconstructs original recordings. Additional 128, 140, 200, 452, and 460-frame graphs improved coverage for some lengths. The long-form candidate reached 0.400 RTF. The fast profile uses 136 and 408-frame buckets. [Lab report](lab/vocoder-quality.md) · [Replay](../tools/v5turbo_vocoder_quality.py) · [Subgraphs](../tools/v5turbo_vocoder_subgraphs.py) · [Probe](../tools/v5turbo_vocoder_probe.c) · [Metrics](../tools/v5turbo_vocoder_metrics.py)

### Paired 10-second benchmark

All five configurations used texts that naturally produced 250 semantic codes. The combined path cut median synthesis time from 7.31 to 4.41 s. The long-form listening study used a separate set of runs. [Raw timings](../benchmarks/ten/) · [Protocol and reproduction](../benchmarks/README.md#10-second-full-synthesis)

## Streaming latency

1. The upstream S1 encodes the prompt in FP32. The ARM kernel quantizes weights by output row and runs linear layers with NEON dot products. Attention and normalization stay in floating point. The Python wrapper preallocates the K/V cache and appends in place. [ARM kernel](../tools/v5turbo_ar_arm.c) · [Python wrapper](../tools/v5turbo_ar_arm.py)
2. The first chunk takes 44 codes and subsequent chunks take 50. S2 can look 12 codes back and four ahead. Each code represents four 10 ms Mel frames. The full 22-layer graph runs on a fixed 256-frame input and can reuse the most recent 32 frames as a rolling reference. [Scheduler](../tools/v5turbo_stream.py)
3. DiT performs Euler steps while S1 generates the next chunk. The first chunk uses two steps if feature preparation exceeds 1.15 s and three otherwise. Later chunks adapt from two to four steps. Four steps require at least 2.2 s of playback headroom and elapsed time at or below 80% of the generated audio duration. [Scheduler](../tools/v5turbo_stream.py)
4. DiT and the vocoder each request RKNN core mask 7, allowing execution across all three NPU cores. An independent worker emits PCM in order. It holds back 12 frames and recomputes the seam when the following chunk arrives. The main thread keeps at most one unfinished vocoder job. [Scheduler](../tools/v5turbo_stream.py)
5. The WebUI streams PCM and saves a WAV. The browser schedules playback with a 50 ms initial buffer. The board test measures HTTP time to first PCM, checks for delivery stalls, and compares streamed PCM against the completed WAV. [Server](../tools/v5turbo_webui.py) · [Browser player](../tools/v5turbo_webui_static/app.js) · [Board test](../scripts/measure-stream.py)

## Multilingual text processing

The frontend handles the target and reference languages independently. It aligns Mandarin BERT features to phonemes and keeps both tensors synchronized when splitting or merging streaming phrases. All supported languages share the pretrained S1 and board acoustic graphs. [Implementation](../tools/v5turbo_languages.py) · [Language setup and validation](languages.md) · [Frontend check](../scripts/check-languages.py)
