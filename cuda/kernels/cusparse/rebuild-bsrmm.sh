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

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
output_dir=${1:-$script_dir}
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
work=$(mktemp -d "${TMPDIR:-/tmp}/nvk-bsrmm.XXXXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM
fixture="$work/bsrmm_expand.sm_$SM"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h -O2 -S -emit-llvm \
    "$script_dir/bsrmm_expand.cu" -o "$work/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$work/device.ll" -o "$fixture.ptx"
if grep -Eq '\.local|%SP|^\s*\.extern' "$fixture.ptx"; then
    echo 'BSRMM PTX uses unsupported local storage or external symbols' >&2
    exit 1
fi
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$fixture.ptx" "$fixture.cubin"
for spec in validate_row_offsets:8,8,4,4,4 expand_row_offsets:8,8,8,4,4,4,4 \
    expand_values_f32:8,8,8,8,8,8,8,4,4,4,4,4,4 \
    expand_values_f64:8,8,8,8,8,8,8,4,4,4,4,4,4; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" --sm "$SM" \
        --entry "nvk_cusparse_bsrmm_${spec%:*}" --scalar-widths "${spec#*:}" \
        --ptx "$fixture.ptx" --cubin "$fixture.cubin"
done
for precision in f32 f64 c32 c64; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" --sm "$SM" \
        --entry "nvk_cusparse_bsr_product_$precision" --parameter-size 128 \
        --ptx "$fixture.ptx" --cubin "$fixture.cubin"
done
mkdir -p "$output_dir"
cp "$fixture.ptx" "$fixture.cubin" "$output_dir/"
