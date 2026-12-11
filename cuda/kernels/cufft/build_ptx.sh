#!/bin/sh
set -eu

SM=${SM:-86}
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd)
OUTPUT=${1:-"$SCRIPT_DIR/fft_kernels$PTXSUF.ptx"}

NVPTX_ISA=71 "$REPO_ROOT/cuda/kernels/compile-cu-sm86-ptx.sh" \
    "$SCRIPT_DIR/fft_kernels.cu" "$OUTPUT" \
    -I "$SCRIPT_DIR" \
    -D__device__='__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h \
    -Xclang -target-feature -Xclang +ptx71
