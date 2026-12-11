#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTX=${1:-"$SCRIPT_DIR/bn_finalize_f32$PTXSUF.ptx"}
CUBIN=${2:-"$SCRIPT_DIR/bn_finalize_f32.sm_$SM.cubin"}
VERIFY_CUBIN="$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM"
EXPECTED_PTX_SHA256=da842c5b71e9019bc033b668c7957d5d333d2b3326421c066c4ebd153e05c0a4
EXPECTED_CUBIN_SHA256=66467f7a4dd5c38ff3297f67a49401bc2797ccc494acf18a41a3bbaa58948662

if grep -Eq '^[[:space:]]*\.local([[:space:]]|$)|%SP|\b(ld|st|cvta)\.local\b' "$PTX"; then
  echo "PTX contains local-memory/stack storage" >&2
  exit 1
fi
python3 "$VERIFY_CUBIN" \
  --entry nvk_cudnn_bn_finalize_statistics_inference_f32_v1 \
  --parameter-size 64 --ptx "$PTX" --cubin "$CUBIN"
PTX_SHA256=$(shasum -a 256 "$PTX" | awk '{print $1}')
CUBIN_SHA256=$(shasum -a 256 "$CUBIN" | awk '{print $1}')
[ "$PTX_SHA256" = "$EXPECTED_PTX_SHA256" ] || {
  echo "PTX hash changed: $PTX_SHA256" >&2
  exit 1
}
[ "$CUBIN_SHA256" = "$EXPECTED_CUBIN_SHA256" ] || {
  echo "cubin hash changed: $CUBIN_SHA256" >&2
  exit 1
}
echo "cuDNN BN finalize PTX/cubin ABI fixture passed"
