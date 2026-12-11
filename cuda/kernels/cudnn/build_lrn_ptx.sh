#!/bin/sh
set -eu

SM=${SM:-86}
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
OUTPUT=${1:-"$SCRIPT_DIR/lrn_f32$PTXSUF.ptx"}
"$SCRIPT_DIR/build_ptx.sh" "$SCRIPT_DIR/lrn_f32.cu" "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_lrn_f32([ (]|$)' "$OUTPUT"
