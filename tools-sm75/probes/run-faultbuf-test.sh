#!/bin/bash
# Fault visibility test — run with: sudo bash run-faultbuf-test.sh
#
# 3.4.4-diag lets root register as the non-replayable fault consumer
# (RMCTRL_FLAGS_PRIVILEGED on 0xc3690101..104). With a consumer registered RM
# services fault packets and prints them (kgmmuPrintFaultInfo, LEVEL_ERROR):
#   MMU Fault: ENGINE 0x.. (...) faulted @ 0x...._........ type 0x.. (...)  access 0x..
# This script registers, runs faultprobe, and shows both the buffer pointers and
# the kernel lines RM produced.
set -u

TOOLS=/Users/skyone/nvidia-macos/driver-repo/tools-sm75
CUDA_ROOT=/Library/SkyOneCode/cuda-sm75
OUT=/tmp/faultbuf-test.log

echo "== driver =="
cat /Library/NullMoth/driver-version 2>/dev/null

echo
echo "== baseline RM fault lines (before) =="
log show --last 1m --style syslog --predicate 'sender == "kernel"' 2>/dev/null | grep -c "MMU Fault" || true

echo
echo "== register consumer + run probe =="
set +u
. "$CUDA_ROOT/env.sh" >/dev/null 2>&1 || true
set +e
export DYLD_LIBRARY_PATH="$CUDA_ROOT/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
"$TOOLS/faultbufctl" WATCH 60 -x "$TOOLS/probes/faultprobe" 2>&1 | tee "$OUT"

echo
echo "== RM fault lines (after) =="
log show --last 3m --style syslog --predicate 'sender == "kernel"' 2>/dev/null \
  | grep -E "MMU Fault|Xid|MMU non-replayable" | tail -20

echo
echo "full tool output: $OUT"
