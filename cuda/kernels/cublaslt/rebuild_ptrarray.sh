#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output-directory]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
OUTPUT_DIR=${3:-"$SCRIPT_DIR"}
mkdir -p "$OUTPUT_DIR"
PTX="$OUTPUT_DIR/gemm_batched_ptrarray.ptx"
CUBIN="$OUTPUT_DIR/gemm_batched_ptrarray.sm_$SM.cubin"

"$SCRIPT_DIR/build_ptrarray_ptx.sh" "$PTX"
"$SCRIPT_DIR/build_ptrarray_cubin.sh" "$1" "$2" "$CUBIN" "$PTX"
