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
OUTPUT=${3:-"$SCRIPT_DIR/spatial_transformer_f32.sm_$SM.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/spatial_transformer_f32$PTXSUF.ptx"}
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM"

"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_grid_forward_f32_v1 --parameter-size 32 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_grid_backward_f32_v1 --parameter-size 32 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_forward_f32_v1 --parameter-size 80 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_init_f32_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_f32_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
