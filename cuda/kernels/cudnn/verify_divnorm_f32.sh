#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTX=${1:-"$SCRIPT_DIR/divnorm_f32$PTXSUF.ptx"}
CUBIN=${2:-"$SCRIPT_DIR/divnorm_f32.sm_$SM.cubin"}
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py" --sm "$SM"
EXPECTED_PTX_SHA256=dd8503dfae11b1d4d76149095b672477309fea9e90737b7de6449def01f36213
EXPECTED_CUBIN_SHA256=f70300412788f57f6e386783f7888a2587176895f0f8aaf676ca562a7b8796fe

if grep -Eq '^[[:space:]]*\.local([[:space:]]|$)|%SP|\b(ld|st|cvta)\.local\b' "$PTX"; then
  echo "PTX contains local-memory/stack storage" >&2
  exit 1
fi
for entry in residual variance forward backward; do
  python3 "$VERIFY" \
    --entry "nvk_cudnn_divnorm_${entry}_f32_v1" --parameter-size 200 \
    --ptx "$PTX" --cubin "$CUBIN"
done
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
echo "cuDNN DivisiveNormalization PTX/cubin ABI fixture passed"
