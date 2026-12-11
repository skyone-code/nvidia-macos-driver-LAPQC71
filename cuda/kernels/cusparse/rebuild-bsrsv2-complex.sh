#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
OUTPUT_DIR=${1:-$SCRIPT_DIR}
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to NVIDIA libnvJitLink.so.12}"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/nvk-bsrsv2-complex.XXXXXXXX")
trap 'rm -rf "$WORK"' EXIT HUP INT TERM

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SCRIPT_DIR/bsrsv2_complex.cu" -o "$WORK/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$WORK/device.ll" -o "$WORK/bsrsv2_complex$PTXSUF.ptx"
if grep -Eq '\.local|%SP|^\s*\.extern' "$WORK/bsrsv2_complex$PTXSUF.ptx"; then
    echo 'complex BSRsv2 PTX uses unsupported local storage or external symbols' >&2
    exit 1
fi
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$WORK/bsrsv2_complex$PTXSUF.ptx" \
    "$WORK/bsrsv2_complex.sm_$SM.cubin"
for entry in nvk_cusparse_bsrsv2_solve_c32 nvk_cusparse_bsrsv2_solve_c64; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
        --entry "$entry" --parameter-size 120 \
        --ptx "$WORK/bsrsv2_complex$PTXSUF.ptx" \
        --cubin "$WORK/bsrsv2_complex.sm_$SM.cubin"
done
mkdir -p "$OUTPUT_DIR"
cp "$WORK/bsrsv2_complex$PTXSUF.ptx" "$WORK/bsrsv2_complex.sm_$SM.cubin" \
    "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/bsrsv2_complex.ptx" \
    "$OUTPUT_DIR/bsrsv2_complex.sm_$SM.cubin"
