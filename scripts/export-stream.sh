#!/usr/bin/env bash
# Run from the checkout root with GPT_SoVITS available on PYTHONPATH.
set -euo pipefail
weights=${1:-runtime/weights}
out=${2:-build}
mkdir -p "$out"
python tools/v5turbo_wavenet.py --conv2d --weights "$weights" --output "$out/wavenet-2d.onnx"
python tools/v5turbo_vocoder.py export --frames 136 --weights-dir "$weights" --output "$out/vocoder-136.onnx"
python tools/v5turbo_vocoder.py raw-fixture --fixture "$out/vocoder-136.npz" --output-dir "$out/check"
python tools/v5turbo_dit.py export --frames 256 --weights-dir "$weights" --output "$out/dit-256.onnx"
