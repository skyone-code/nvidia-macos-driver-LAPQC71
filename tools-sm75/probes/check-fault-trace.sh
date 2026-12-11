#!/bin/bash
# After reboot with 3.4.5-diag: prove what the GPU/RM does on a fault.
set +u
echo "== driver =="; cat /Library/NullMoth/driver-version
echo
echo "== boot-time fault buffer enable traces =="
log show --last 30m --style syslog --predicate 'sender == "kernel"' 2>/dev/null \
  | grep "NVRM:" | grep -i "dialog:" | sed 's/.*NVRM:/NVRM:/' | head -10
echo
echo "== fault =="
export DYLD_LIBRARY_PATH="/Library/SkyOneCode/cuda-sm75/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
/Users/skyone/nvidia-macos/driver-repo/tools-sm75/probes/faultprobe2 abs:0x10 2>&1 \
  | grep -vE "^nvrm_xnu: CPU|^nvrm: upload|^nvk: command" | head -5
sleep 2
echo
echo "== after fault: dialog traces / any fault text =="
log show --last 2m --style syslog --predicate 'sender == "kernel"' 2>/dev/null \
  | grep "NVRM:" | grep -iE "dialog:|xid|MMU Fault|faulted @|PriFault" | sed 's/.*NVRM:/NVRM:/' | head -20
