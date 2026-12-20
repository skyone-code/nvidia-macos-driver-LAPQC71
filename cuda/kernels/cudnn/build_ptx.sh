#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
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
if [ "$#" -eq 0 ]; then
    SOURCE="$SCRIPT_DIR/conv2d_f32.cu"
    OUTPUT="$SCRIPT_DIR/conv2d_f32$PTXSUF.ptx"
elif [ "$#" -eq 2 ]; then
    SOURCE=$1
    OUTPUT=$2
else
    echo "usage: $0 [source.cu output.ptx]" >&2
    exit 2
fi
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    '-D__forceinline__=inline __attribute__((always_inline))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=fast -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx ".target sm_$SM" "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+' "$OUTPUT"
shasum -a 256 "$OUTPUT"
