#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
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
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${1:-"$SCRIPT_DIR"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublas-vectors-double.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

for executable in "$CLANG" "$LLC" "$PTXJIT"; do
    if [ ! -x "$executable" ]; then
        echo "missing executable: $executable" >&2
        exit 1
    fi
done
if [ ! -f "$NVJITLINK" ]; then
    echo "missing NVJITLINK library: $NVJITLINK" >&2
    exit 1
fi

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    '-D__forceinline__=inline' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm "$SCRIPT_DIR/vectors_double.cu" \
    -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/vectors_double$PTXSUF.ptx"
grep -Fqx ".version $PTXVER_STR" "$TEMP_DIR/vectors_double$PTXSUF.ptx"
grep -Fqx ".target sm_$SM" "$TEMP_DIR/vectors_double$PTXSUF.ptx"
if grep -Eq '^[[:space:]]*\.local|%SP' "$TEMP_DIR/vectors_double$PTXSUF.ptx"; then
    echo "cuBLAS FP64 vector PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi
if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
    "$TEMP_DIR/vectors_double$PTXSUF.ptx"; then
    echo "cuBLAS FP64 vector PTX contains calls or unresolved external symbols" >&2
    exit 1
fi
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$TEMP_DIR/vectors_double$PTXSUF.ptx" \
    "$TEMP_DIR/vectors_double.sm_$SM.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cublas_vector_f64_host --parameter-size 40 \
    --ptx "$TEMP_DIR/vectors_double$PTXSUF.ptx" --cubin "$TEMP_DIR/vectors_double.sm_$SM.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cublas_vector_f64_device --parameter-size 40 \
    --ptx "$TEMP_DIR/vectors_double$PTXSUF.ptx" --cubin "$TEMP_DIR/vectors_double.sm_$SM.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cublas_gemv_f64_host --parameter-size 64 \
    --ptx "$TEMP_DIR/vectors_double$PTXSUF.ptx" --cubin "$TEMP_DIR/vectors_double.sm_$SM.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cublas_gemv_f64_device --parameter-size 64 \
    --ptx "$TEMP_DIR/vectors_double$PTXSUF.ptx" --cubin "$TEMP_DIR/vectors_double.sm_$SM.cubin"
mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/vectors_double$PTXSUF.ptx" "$TEMP_DIR/vectors_double.sm_$SM.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/vectors_double.ptx" "$OUTPUT_DIR/vectors_double.sm_$SM.cubin"
