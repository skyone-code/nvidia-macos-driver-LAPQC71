#!/bin/sh
set -eu

NVK_TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-}
LLC=${LLC:-}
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

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-legacy.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h \
    -I "$script_dir" -O2 -S -emit-llvm "$script_dir/legacy.cu" -o "$tmp/legacy.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$tmp/legacy.ll" -o "$tmp/legacy$PTXSUF.ptx"
if grep -Eq '\.local|%SP' "$tmp/legacy$PTXSUF.ptx"; then
    echo 'legacy PTX unexpectedly uses thread-local storage' >&2
    exit 1
fi
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$tmp/legacy$PTXSUF.ptx" "$tmp/legacy.sm_$SM.cubin"
for spec in identity_permutation:16 xcoo2csr:32 csrgeam2_count:64 csrgeam2_scan:32 \
    scsrgeam2:152 dcsrgeam2:152 ccsrgeam2:152 zcsrgeam2:152; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" --sm "$SM" \
        --entry "nvk_cusparse_${spec%:*}" --parameter-size "${spec#*:}" \
        --ptx "$tmp/legacy$PTXSUF.ptx" --cubin "$tmp/legacy.sm_$SM.cubin"
done
mkdir -p "$output_dir"
cp "$tmp/legacy$PTXSUF.ptx" "$tmp/legacy.sm_$SM.cubin" "$output_dir/"
