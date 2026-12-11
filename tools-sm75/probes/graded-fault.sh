#!/bin/bash
# Graded fault probe: each spec runs in a fresh process (context quarantine is
# per-process). Reports ISR deltas and any RM fault-side lines in that window.
set +u
P=/Users/skyone/nvidia-macos/driver-repo/tools-sm75/probes
export DYLD_LIBRARY_PATH="/Library/SkyOneCode/cuda-sm75/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"

for spec in "$@"; do
    a=$(sysctl -n debug.nvrm_isr_count); h=$(sysctl -n debug.nvrm_isr_handled)
    ts=$(date "+%Y-%m-%d %H:%M:%S")
    echo "=================== $spec  (t=$ts)"
    "$P/faultprobe2" "$spec" 2>&1 | grep -vE "^nvrm_xnu: CPU mappings|^nvrm: upload queue|^nvk: command-pool" | head -6
    b=$(sysctl -n debug.nvrm_isr_count); g=$(sysctl -n debug.nvrm_isr_handled)
    echo "ISR: $a -> $b (delta $((b-a))), handled $h -> $g"
    sleep 1
    echo "--- RM lines mentioning fault/xid/mmu (this window):"
    log show --start "$ts" --style syslog --predicate 'sender == "kernel"' 2>/dev/null \
      | grep "NVRM:" | grep -iE "xid|fault|PriFault|MMU" | grep -viE "gmmuWalkCBFillEntries|_mmuPrint|MMUTRACE" | sed 's/.*NVRM:/NVRM:/' | sort | uniq -c | head -10
done
