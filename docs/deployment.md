# Deploy V5 Turbo on RK3588S

[Home](../README.md) · [Experiments](experiments.md) · [Measurements](../benchmarks/README.md) · [简体中文](deployment.zh-CN.md)

Start with the streaming profile. It uses the upstream S1 and full 22-layer DiT, with one authorized reference recording and its transcript. The fast profile also requires trained S1 and DiT student models. The WebUI and API default to English text. Install the English frontend and NLTK dictionaries before going offline. The examples below use a Japanese reference, as did the on-board benchmarks. For other languages, install the corresponding frontend and set the reference language to match the transcript. Run the examples from the repository root. [Language setup](languages.md)

## Prepare the export host and board

| Environment | Versions used in the experiments | Purpose |
|---|---|---|
| x86 Linux export host | Python 3.12, PyTorch 2.10.0+cu126, ONNX 1.17.0, ONNX Runtime 1.21.1 | Load the upstream weights, export fixed-shape graphs, and generate FP32 reference tensors |
| x86 Linux compilation host | Separate environments for RKNN-Toolkit2 2.5.0 and 2.3.2, with protobuf 4.25.4 | Compile ONNX graphs to FP16 for RK3588 |
| RK3588S with 8 GB RAM | AArch64 Linux, Python 3.14.4, PyTorch 2.10.0+cpu, RKNN Runtime 2.5.0, driver 0.9.8 | Text frontend, ARM inference, NPU execution, and WebUI |

Choose PyTorch and RKNN wheels that match the operating system, Python ABI, and CPU architecture. Install the upstream inference dependencies on both hosts. The board also used transformers 5.3.0, x-transformers 2.35.14, numpy 2.5.5, scipy 1.18.1, librosa 1.1.0, torchmetrics 1.9.0, and pyopenjtalk-plus 0.4.1.post11. Prepare the language dictionaries before disconnecting the device. The RKNN compiler and C runtime come from Rockchip. [Rockchip SDK](https://github.com/airockchip/rknn-toolkit2)

On the export host and board, check out the pinned upstream source or link an existing checkout of the same revision. The tools import `module`, `AR`, and `text` from upstream. Keep this repository's `tools/` first among the tool directories on the Python import path.

```bash
mkdir -p vendor runtime/weights build
git clone https://github.com/RVC-Boss/GPT-SoVITS.git vendor/GPT-SoVITS
git -C vendor/GPT-SoVITS checkout --detach 6d51ffceafbf240145619af4c92408a6e54b7924
ln -s vendor/GPT-SoVITS/GPT_SoVITS GPT_SoVITS
export PYTHONPATH="$PWD:$PWD/tools:$PWD/GPT_SoVITS:$PWD/vendor/GPT-SoVITS"
python -c 'from tools.v5turbo_reference import phonemes; print(phonemes("おはようございます。").shape)'
```

Keep the HuBERT directory intact and use checkpoints from a source you trust. The reference transcript should match the recording word for word. [Upstream weights](https://huggingface.co/lj1995/GPT-SoVITS/tree/main) · [V5 pretrained weights](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/gsv-v5-pretrained)

```text
runtime/
├── reference.wav          # 3–10 seconds recommended, clean mono PCM16
├── reference.txt          # Exact transcript in UTF-8
└── weights/
    ├── s1v3.ckpt
    ├── s2Gv5turbo.pth
    ├── vocoder.pth
    └── chinese-hubert-base/
```

## Export and compile on the host

Export with the Python import path from the previous section. Set the two compiler interpreter paths to match your virtual environments. Allow space for the graphs and temporary files. The DiT ONNX graph alone is about 1.32 GB.

```bash
bash scripts/export-stream.sh runtime/weights build
# Clear the export environment's import path before running RKNN-Toolkit2.
unset PYTHONPATH
export RKNN_PYTHON="$HOME/venvs/rknn-2.5.0/bin/python"
export RKNN_VOCODER_PYTHON="$HOME/venvs/rknn-2.3.2/bin/python"
bash scripts/compile-stream.sh build runtime/stream
```

The export script produces `wavenet-2d.onnx`, `dit-256.onnx`, `vocoder-136.onnx`, and synthetic test tensors. The compiler writes the WaveNet and DiT graphs to `runtime/stream/` and the vocoder to `runtime/stream/models/`. Logs go to `build/*.log`. Run `sha256sum -c benchmarks/graphs.sha256` from the repository root to compare with the original artifacts. A different RKNN hash calls for the numerical replay check below. [Export script](../scripts/export-stream.sh) · [Compile script](../scripts/compile-stream.sh) · [Original hashes](../benchmarks/graphs.sha256) · [Rebuild hashes](../benchmarks/rebuild.sha256)

| Graph | Toolkit2 | `optimization_level` | Measured size (bytes) |
|---|---|---:|---:|
| wavenet-2d | 2.5.0 | 0 | 60,752,576 |
| dit-256 | 2.5.0 | 3 | 679,639,939 |
| vocoder-136 | 2.3.2 | 3 | 35,695,917 |

The same 136-frame ONNX graph yielded an approximately 78 MB RKNN file under the default Toolkit2 2.5.0 settings and about 36 MB with the tested 2.3.2 build. Use latency and numerical replay to evaluate a compiler change.

Copy the repository, upstream dependencies, `runtime/`, and `build/check/` to the board at the same relative paths. Transfer the weights, compiled graphs, and reference audio separately from Git. The device needs the compiled RKNN graphs and runtime libraries. The ONNX graphs and compiler can stay on the export host.

## Build the board libraries and verify the vocoder

Install GCC with OpenMP and place `rknn_api.h` and the AArch64 `librknnrt.so` under `$HOME/rknn-sdk` or set `RKNN_SDK` to their actual location. Restore the import and library paths when opening a new shell.

```bash
export RKNN_SDK="$HOME/rknn-sdk"
export LD_LIBRARY_PATH="$RKNN_SDK${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$PWD/tools:$PWD/GPT_SoVITS:$PWD/vendor/GPT-SoVITS"
export HF_HUB_OFFLINE=1
bash scripts/build-board.sh runtime stream

gcc -O3 -I"$RKNN_SDK" -L"$RKNN_SDK" tools/v5turbo_vocoder_board.c -lrknnrt -lm -o build/verify
./build/verify runtime/stream/models/vocoder-136.rknn build/check/mel.f32 build/check/reference-pcm.f32 3
```

The recorded replay produced 65,280 samples with a relative RMSE of about 1.34% against FP32. Listening tests assess audible artifacts separately. The streaming library uses `V5_DIT_FRAMES=256` and the fast library uses 512 frames. Pair each library with the corresponding DiT graph. [On-board replay](../benchmarks/vocoder-replay.json)

## Launch the WebUI

```bash
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=131072
taskset -c 4-7 python -u tools/v5turbo_webui.py --mode stream --reference-language ja \
  --board-root "$PWD/runtime" --state "$HOME/.local/share/gpt-sovits-rknn" \
  --bind 127.0.0.1 --port 7865
```

CPU IDs 4–7 were the four Cortex-A76 cores on the test board. Check the CPU numbering on your device. Set `--reference-language en` if your reference transcript is in English. The startup process loads the models and precomputes the reference features. Once `/healthz` reports `ready`, run the following commands in a second terminal. The benchmark runs one warm-up, submits three Japanese requests at each of three lengths, and checks the resulting WAVs.

```bash
curl -fsS http://127.0.0.1:7865/healthz
python scripts/measure-stream.py --base http://127.0.0.1:7865 --out stream-results.json
```

Open `http://127.0.0.1:7865` on the board. For remote access, forward the loopback port with `ssh -N -L 7865:127.0.0.1:7865 user@board`, replacing the account and hostname. The service relies on loopback access and has no built-in authentication. Its state directory contains request text, audio, and a SQLite database. Restart the service after changing the streaming reference.

The optional systemd user unit assumes the checkout is at `~/gpt-sovits-RKNN` and Python is at `.venv/bin/python` inside it. Adjust the paths and stop any manual instance using that port before enabling the unit. [Service template](../scripts/gpt-sovits-rknn.service)

```bash
install -Dm644 scripts/gpt-sovits-rknn.service "$HOME/.config/systemd/user/gpt-sovits-rknn.service"
systemctl --user daemon-reload
systemctl --user enable --now gpt-sovits-rknn.service
journalctl --user -u gpt-sovits-rknn.service -f
```

## Set up the fast profile

Prepare matching checkpoints for the Japanese-only D student and the 11-layer, two-step DiT student. Training uses teacher outputs and a separate corpus. Once you have the checkpoints, export the three additional graphs. [S1 training experiments](experiments.md#semantic-distillation-and-missing-phonemes) · [Acoustic experiments](experiments.md#acoustic-graphs-and-quality)

```bash
python tools/v5turbo_s1_student_rknn.py --checkpoint runtime/s1-independent/checkpoints/d.pt --frames 128 --output build/d.onnx
python tools/v5turbo_dit_distill.py export --weights runtime/weights --checkpoint build/half-two.pt --output build/dit-half-two.onnx
python tools/v5turbo_vocoder.py export --frames 408 --weights-dir runtime/weights --output build/vocoder-408.onnx
```

Compile each graph with `python tools/v5turbo_vocoder.py compile --onnx INPUT --output OUTPUT --log LOG`, using Toolkit2 2.5.0 for D and DiT, and 2.3.2 for the 408-frame vocoder. Reuse the streaming WaveNet and 136-frame vocoder. Place the files as expected by `board_pipeline`. [Compiler invocation](../scripts/compile-stream.sh) · [Board pipeline](../tools/v5turbo_webui.py)

```text
runtime/s1-independent/
├── checkpoints/d.pt
├── rknn/d.rknn
├── reference/
│   ├── ri05/{Ri05_06_010.wav,Ri05.txt}
│   └── jsut/{reference.wav,reference.txt}
└── variants/
    ├── dit-half-two.rknn
    ├── wavenet-2d.rknn
    └── models/{vocoder-136.rknn,vocoder-408.rknn}
```

On the board, run `bash scripts/build-board.sh runtime fast`. In the WebUI command, use `--mode fast --reference-language ja` and a dedicated state directory. This profile generates the entire WAV before serving it. Reference uploads require FFmpeg. To run both profiles simultaneously, use separate ports and budget memory for both.

## Troubleshooting

- For `FieldDescriptor ... label`, check the protobuf version in the RKNN compiler environment. The rebuild hit this error with 7.37 and passed with 4.25.4.
- If imports for `module`, `AR`, or `text` fail, check the upstream revision, symlink, `PYTHONPATH`, and working directory.
- If memory is tight, shut down unused instances. The RKNN path skips NPU-resident DiT layers when constructing the CPU conditioning encoder, which avoids keeping a full CPU copy.
- For audio artifacts, replay a fixed Mel input and verify the reference transcript, graph frame count, and shared library before tuning window sizes or sampling steps. [Vocoder diagnostics in Chinese](lab/vocoder-quality.md)
