#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/gnn_mha_gat_v2_backward_f32.sm_$SM.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/gnn_mha_gat_v2_backward_f32$PTXSUF.ptx"}
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM"

DYLD_LIBRARY_PATH= "$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
for ENTRY in \
    nvk_cudnn_gnn_mha_gat_v2_backward_zero_f32_v1 \
    nvk_cudnn_gnn_mha_gat_v2_backward_scores_f32_v1 \
    nvk_cudnn_gnn_mha_gat_v2_backward_features_f32_v1 \
    nvk_cudnn_gnn_mha_gat_v2_backward_reduce_source_f32_v1 \
    nvk_cudnn_gnn_mha_gat_v2_backward_reduce_weights_f32_v1; do
    python3 "$VERIFY" --entry "$ENTRY" --parameter-size 248 \
        --ptx "$PTX_INPUT" --cubin "$OUTPUT"
done
shasum -a 256 "$OUTPUT"
