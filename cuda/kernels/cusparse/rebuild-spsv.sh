#!/bin/sh
set -eu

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
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-spsv.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:?set CLANG to an LLVM clang with the CUDA frontend}" \
    --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    '-D__forceinline__=inline' -include __clang_cuda_builtin_vars.h \
    -I "$script_dir" -O2 -ffp-contract=off -S -emit-llvm \
    "$script_dir/spsv.cu" -o "$tmp/spsv.ll"
"${LLC:?set LLC to LLVM llc with NVPTX support}" \
    -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$tmp/spsv.ll" -o "$tmp/spsv$PTXSUF.ptx"
grep -Fqx ".version $PTXVER_STR" "$tmp/spsv$PTXSUF.ptx"
grep -Fqx ".target sm_$SM" "$tmp/spsv$PTXSUF.ptx"
if grep -Eq '\.local|%SP|^[[:space:]]*\.extern' "$tmp/spsv$PTXSUF.ptx"; then
    echo 'SpSV PTX has local storage or unresolved external symbols' >&2
    exit 1
fi
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$tmp/spsv$PTXSUF.ptx" "$tmp/spsv.sm_$SM.cubin"
for entry in nvk_cusparse_spsv_host nvk_cusparse_spsv_device; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" --sm "$SM" \
        --entry "$entry" --parameter-size 96 \
        --ptx "$tmp/spsv$PTXSUF.ptx" --cubin "$tmp/spsv.sm_$SM.cubin"
done
mkdir -p "$output_dir"
cp "$tmp/spsv$PTXSUF.ptx" "$tmp/spsv.sm_$SM.cubin" "$output_dir/"
shasum -a 256 "$output_dir/spsv.ptx" "$output_dir/spsv.sm_$SM.cubin"
