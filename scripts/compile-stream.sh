#!/usr/bin/env bash
# Specify separate Python environments to reproduce the on-board graph versions.
set -euo pipefail
src=${1:-build}
out=${2:-runtime/stream}
main_python=${RKNN_PYTHON:-python}
vocoder_python=${RKNN_VOCODER_PYTHON:?Set RKNN_VOCODER_PYTHON to the Python with RKNN-Toolkit2 2.3.2}
mkdir -p "$out/models"

compile_graph() {
    local interpreter=$1 graph=$2 folder=$3 level=$4
    "$interpreter" tools/v5turbo_vocoder.py compile --onnx "$src/$graph.onnx" \
        --output "$folder/$graph.rknn" --log "$src/$graph.log" --optimization-level "$level"
}

compile_graph "$main_python" wavenet-2d "$out" 0
compile_graph "$vocoder_python" vocoder-136 "$out/models" 3
compile_graph "$main_python" dit-256 "$out" 3
