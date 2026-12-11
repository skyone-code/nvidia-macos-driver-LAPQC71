#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
SOURCE=${1:-"$SCRIPT_DIR/op_tensor_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/op_tensor_f32$PTXSUF.ptx"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-op-tensor-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h \
    -I "$SCRIPT_DIR" -O2 -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx ".target sm_$SM" "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_op_tensor_f32' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_tensor_fill_f32' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_tensor_update_f32' "$OUTPUT"
shasum -a 256 "$OUTPUT"
