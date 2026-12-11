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
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-spgemm.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:?set CLANG to an LLVM clang with the CUDA frontend}" \
    --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    '-D__forceinline__=inline' -include __clang_cuda_builtin_vars.h \
    -I "$script_dir" -O2 -ffp-contract=off -S -emit-llvm \
    "$script_dir/spgemm.cu" -o "$tmp/spgemm.ll"
"${LLC:?set LLC to LLVM llc with NVPTX support}" \
    -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$tmp/spgemm.ll" -o "$tmp/spgemm$PTXSUF.ptx"
grep -Fqx ".version $PTXVER_STR" "$tmp/spgemm$PTXSUF.ptx"
grep -Fqx ".target sm_$SM" "$tmp/spgemm$PTXSUF.ptx"
if grep -Eq '\.local|%SP|^[[:space:]]*\.extern' "$tmp/spgemm$PTXSUF.ptx"; then
    echo 'SpGEMM PTX has local storage or unresolved external symbols' >&2
    exit 1
fi
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$tmp/spgemm$PTXSUF.ptx" "$tmp/spgemm.sm_$SM.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" --sm "$SM" \
    --entry nvk_cusparse_spgemm --parameter-size 248 \
    --ptx "$tmp/spgemm$PTXSUF.ptx" --cubin "$tmp/spgemm.sm_$SM.cubin"
mkdir -p "$output_dir"
cp "$tmp/spgemm$PTXSUF.ptx" "$tmp/spgemm.sm_$SM.cubin" "$output_dir/"
shasum -a 256 "$output_dir/spgemm.ptx" "$output_dir/spgemm.sm_$SM.cubin"
