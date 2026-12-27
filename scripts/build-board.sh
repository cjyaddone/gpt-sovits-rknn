#!/usr/bin/env bash
# Run on the board from the repository root. RKNN_SDK contains the C header and runtime.
set -euo pipefail
: "${RKNN_SDK:?Set RKNN_SDK to the directory containing rknn_api.h and librknnrt.so}"
root=${1:-runtime}
cc=${CC:-gcc}
common=(-O3 -fPIC -shared -I"$RKNN_SDK" -L"$RKNN_SDK")
case "${2:-stream}" in
  stream)
    mkdir -p "$root/stream"
    "$cc" -O3 -mcpu=cortex-a76 -fopenmp -ffast-math -fPIC -shared tools/v5turbo_ar_arm.c -lm -o tools/libv5_ar.so
    "$cc" "${common[@]}" -DV5_DIT_FRAMES=256 tools/v5turbo_dit_board.c -lrknnrt -lm -o "$root/stream/libacoustics.so"
    ;;
  fast)
    mkdir -p "$root/s1-students" "$root/s1-independent/variants"
    "$cc" "${common[@]}" tools/v5turbo_s1_student_board.c -lrknnrt -lm -o "$root/s1-students/libstudent.so"
    "$cc" "${common[@]}" tools/v5turbo_dit_board.c -lrknnrt -lm -o "$root/s1-independent/variants/libacoustics.so"
    ;;
  *) echo "Expected stream or fast" >&2; exit 2;;
esac
