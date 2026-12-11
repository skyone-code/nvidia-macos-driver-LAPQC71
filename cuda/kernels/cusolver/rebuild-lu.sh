#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-80}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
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
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/lu$PTXSUF.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/lu.sm_$SM.cubin"}

for tool in "$CLANG" "$LLC" "$PTXJIT"; do
    if [ ! -x "$tool" ]; then
        echo "missing executable: $tool" >&2
        exit 1
    fi
done
if [ ! -f "$NVJITLINK" ]; then
    echo "missing nvJitLink library: $NVJITLINK" >&2
    exit 1
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-lu.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/lu.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/lu$PTXSUF.ptx"

if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))' \
    "$TEMP_DIR/lu$PTXSUF.ptx"; then
    echo "LU PTX unexpectedly has external symbols or function calls" >&2
    exit 1
fi
if grep -Eq '\.local|%SP' "$TEMP_DIR/lu$PTXSUF.ptx"; then
    echo "LU PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi

"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$TEMP_DIR/lu$PTXSUF.ptx" "$TEMP_DIR/lu.sm_$SM.cubin"
for entry in nvk_cusolver_sgetrf nvk_cusolver_dgetrf \
             nvk_cusolver_cgetrf nvk_cusolver_zgetrf; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
        --entry "$entry" --parameter-size 40 \
        --ptx "$TEMP_DIR/lu$PTXSUF.ptx" --cubin "$TEMP_DIR/lu.sm_$SM.cubin"
done
for entry in nvk_cusolver_sgetrs nvk_cusolver_dgetrs \
             nvk_cusolver_cgetrs nvk_cusolver_zgetrs; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM" \
        --entry "$entry" --parameter-size 56 \
        --ptx "$TEMP_DIR/lu$PTXSUF.ptx" --cubin "$TEMP_DIR/lu.sm_$SM.cubin"
done

cp "$TEMP_DIR/lu$PTXSUF.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/lu.sm_$SM.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
