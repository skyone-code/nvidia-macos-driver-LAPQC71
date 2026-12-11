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
OUTPUT=${3:-"$SCRIPT_DIR/op_tensor_f32.sm_$SM.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/op_tensor_f32$PTXSUF.ptx"}

"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"

MAGIC=$(od -An -N6 -tx1 "$OUTPUT" | tr -d ' \n')
MACHINE=$(od -An -j18 -N2 -tx1 "$OUTPUT" | tr -d ' \n')
ABI_VERSION=$(od -An -j8 -N1 -tx1 "$OUTPUT" | tr -d ' \n')
SM_FLAG=$(od -An -j48 -N1 -tx1 "$OUTPUT" | tr -d ' \n')

[ "$MAGIC" = "7f454c460201" ] || {
    echo "output is not a little-endian ELF64 cubin" >&2
    exit 1
}
[ "$MACHINE" = "be00" ] || {
    echo "ELF machine is not NVIDIA CUDA" >&2
    exit 1
}
[ "$ABI_VERSION" = "07" ] || {
    echo "ELF ABI version is 0x$ABI_VERSION, expected ABI 7" >&2
    exit 1
}
[ "$SM_FLAG" = "$SM_HEX" ] || {
    echo "ELF physical SM flag is 0x$SM_FLAG, expected 0x$SM_HEX for sm_$SM" >&2
    exit 1
}

PYTHON="${PYTHON:-python3}"
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM"
"$PYTHON" "$VERIFY" --entry nvk_cudnn_op_tensor_f32 --parameter-size 136 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
"$PYTHON" "$VERIFY" --entry nvk_cudnn_tensor_fill_f32 --parameter-size 64 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
"$PYTHON" "$VERIFY" --entry nvk_cudnn_tensor_update_f32 --parameter-size 96 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"

shasum -a 256 "$OUTPUT"
