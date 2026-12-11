#!/bin/sh
# Build one Hackintosh-cuda device kernel for sm_75 (TU104) on an Intel Mac.
#
#   build-kernel-sm75.sh <clang> <ptxjit> <libnvJitLink> <source.cu> <out.cubin> [clang args...]
#
# The upstream scripts hardcode sm_86 and their repository PTX ships with
# ".target sm_86", which nvJitLink refuses to lower to sm_75 (ptxas: "SM version
# specified by .target is higher than default SM version assumed"). The device
# code therefore has to be recompiled from source with the Turing target.
#
# The clang used here must have the NVPTX backend; LLVM 19's clang emits PTX
# directly, so no llc step is needed. Set LLC=<path> to lower via llc instead
# (needed when the clang has no NVPTX backend but can still emit device IR).
set -eu

if [ "$#" -lt 5 ]; then
    echo "usage: $0 <clang> <ptxjit> <libnvJitLink> <source.cu> <out.cubin> [clang args...]" >&2
    exit 64
fi

CLANG=$1; PTXJIT=$2; NVJITLINK=$3; SOURCE=$4; OUTPUT=$5
shift 5

SM=${SM:-75}
NVPTX_ISA=${NVPTX_ISA:-70}
SRC_DIR=$(CDPATH= cd -- "$(dirname -- "$SOURCE")" && pwd -P)
COMPAT="${COMPAT:-$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)/sm75_compat.h}"

WORK=$(mktemp -d "${TMPDIR:-/tmp}/sm${SM}-kernel.XXXXXX")
trap 'rm -rf "$WORK"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$OUTPUT")"

echo "== $("$CLANG" --version | sed -n '1p')"
if [ -n "${LLC:-}" ]; then
    "$CLANG" --cuda-device-only --cuda-gpu-arch=sm_${SM} -nocudainc -nocudalib \
        '-D__global__=__attribute__((global))' \
        -include __clang_cuda_builtin_vars.h -include "$COMPAT" -I "$SRC_DIR" \
        -O2 -S -emit-llvm "$SOURCE" -o "$WORK/device.ll" "$@"
    "$LLC" -march=nvptx64 -mcpu=sm_${SM} -mattr="+ptx${NVPTX_ISA}" -O=2 \
        "$WORK/device.ll" -o "$WORK/kernel.ptx"
else
    "$CLANG" --cuda-device-only --cuda-gpu-arch=sm_${SM} -nocudainc -nocudalib \
        '-D__global__=__attribute__((global))' \
        -include __clang_cuda_builtin_vars.h -include "$COMPAT" -I "$SRC_DIR" \
        -O2 -S "$SOURCE" -o "$WORK/kernel.ptx" "$@"
fi

PTX_VER=$(sed -n 's/^\.version[[:space:]]*//p' "$WORK/kernel.ptx" | head -1)
PTX_TARGET=$(sed -n 's/^\.target[[:space:]]*//p' "$WORK/kernel.ptx" | head -1)
echo "== ptx: .version $PTX_VER .target $PTX_TARGET"
case "$PTX_TARGET" in
    sm_${SM}|sm_${SM}*) : ;;
    *) echo "generated PTX does not target sm_${SM}: $PTX_TARGET" >&2; exit 1 ;;
esac

echo "== ptxjit -> $OUTPUT"
DYLD_LIBRARY_PATH= "$PTXJIT" --arch=sm_${SM} "$NVJITLINK" "$WORK/kernel.ptx" "$OUTPUT"

shasum -a 256 "$OUTPUT"
