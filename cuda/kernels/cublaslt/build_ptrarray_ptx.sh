#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-80}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CLANG=${CLANG:-}
LLC=${LLC:-}
NVK_TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
if [ -z "$CLANG" ]; then
    for c in "$NVK_TOOLCHAIN/clang" "/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19/bin/clang-19"; do
        [ -x "$c" ] && { CLANG=$c; break; }
    done
fi
if [ -z "$LLC" ]; then
    for c in "$NVK_TOOLCHAIN/llc" "$HOME/nvidia-macos/cuda-userland/sdk/bin/llc-shim"; do
        [ -x "$c" ] && { LLC=$c; break; }
    done
fi
[ -n "$CLANG" ] || CLANG=clang
[ -n "$LLC" ] || LLC=llc
OUTPUT=${1:-"$SCRIPT_DIR/gemm_batched_ptrarray$PTXSUF.ptx"}
if [ "$#" -gt 1 ]; then
    echo "usage: $0 [output.ptx]" >&2
    exit 2
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublas-batched-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -Xclang -target-feature -Xclang +ptx$PTXVER \
    -O2 -S -emit-llvm "$SCRIPT_DIR/gemm_batched_ptrarray.cu" \
    -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"

# 本运行时的 launch 管线不为内核映射 .local 栈（EIATTR_FRAME_SIZE 只作
# 属性上报），带 local 存储的内核会挂死，必须在构建期拦下。
if grep -Eq '\.local|%SP' "$OUTPUT"; then
    echo "PTX unexpectedly uses local storage (unsupported by the launch pipeline)" >&2
    exit 1
fi
python3 "$SCRIPT_DIR/verify_cubin.py" --sm "$SM" \
    --entry nvk_cublas_gemm_batched_ptrarray --parameter-size 80 --ptx "$OUTPUT"
shasum -a 256 "$OUTPUT"
