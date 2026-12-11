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
SOURCE=${1:-"$SCRIPT_DIR/rnn_lstm_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/rnn_lstm_f32$PTXSUF.ptx"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-rnn-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    '-D__shared__=__attribute__((shared))' \
    '-D__forceinline__=inline' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx ".target sm_$SM" "$OUTPUT"
if grep -Eq '(^|[[:space:]])\.local([[:space:]]|$)|%SP([^[:alnum:]_]|$)' "$OUTPUT"; then
    echo "RNN LSTM PTX uses unsupported local stack storage" >&2
    exit 1
fi
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cudnn_rnn_lstm_init_f32_v1 --parameter-size 80 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cudnn_rnn_lstm_step_f32_v2 --parameter-size 128 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cudnn_rnn_lstm_init_reserve_f32_v1 --parameter-size 72 --ptx "$OUTPUT"
shasum -a 256 "$OUTPUT"
