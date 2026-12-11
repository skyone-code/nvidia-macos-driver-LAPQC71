#!/bin/bash
# RmMsg fault-visibility test — run with: sudo bash run-fault-test.sh
# Enables RM debug rules via 0x121, runs the fault probe, captures the RM log.
set -u

RMMSGCTL=/Library/NullMoth/rmmsgctl
PROBE=/Users/skyone/nvidia-macos/driver-repo/tools-sm75/probes/faultprobe
OUT=/tmp/rmmsg-fault-test.log

RULES='kgmmu@1,kernelgmmu@1,faultbuf@1,intr@1'

echo "== 1. enable RmMsg rules =="
"$RMMSGCTL" SET "$RULES" || { echo "SET failed ($?)"; exit 1; }
echo "GET now: $("$RMMSGCTL" GET)"

echo
echo "== 2. capture baseline (idle, 3s) =="
log show --last 5s --style syslog --predicate 'sender == "kernel"' > "$OUT" 2>&1
echo "baseline lines: $(wc -l < "$OUT")"

echo
echo "== 3. run fault probe =="
# faultprobe needs the sm_75 CUDA userland (no embedded rpath)
CUDA_ROOT=/Users/skyone/nvkcuda/sm75
[ -d "$CUDA_ROOT" ] || CUDA_ROOT="/Library/SkyOneCode/cuda-sm75"
. "$CUDA_ROOT/env.sh" 2>/dev/null || true
export DYLD_LIBRARY_PATH="$CUDA_ROOT/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
"$PROBE" 2>&1 | tee -a "$OUT"
sleep 3

echo
echo "== 4. capture post-fault kernel log =="
log show --last 30s --style syslog --predicate 'sender == "kernel"' > "$OUT.all" 2>&1
# keep only RM-ish lines for the focused log
grep -iE "rm|gmmu|fault|intr|xid|nv" "$OUT.all" > "$OUT.filtered" || true

echo
echo "== 5. results =="
echo "full kernel log : $OUT.all ($(wc -l < "$OUT.all") lines)"
echo "RM-focused lines: $OUT.filtered ($(wc -l < "$OUT.filtered") lines)"
echo
echo "--- first 40 RM-focused lines ---"
head -40 "$OUT.filtered"

echo
echo "restore silence when done: sudo $RMMSGCTL SET ''"
