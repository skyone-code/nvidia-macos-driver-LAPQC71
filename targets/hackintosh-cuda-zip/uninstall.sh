#!/bin/bash
# Hackintosh-cuda uninstaller (ships inside the installed tree at
# /Library/SkyOneCode/hackintosh-cuda-sm75/uninstall.sh): removes that tree and the
# retired original-3.4.2 home-dir install. The driver-owned /Library/SkyOneCode/cuda-sm75
# and the kext/driver itself are not touched — use the driver package's uninstall.sh.
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "STOP: run with sudo: sudo bash uninstall.sh" >&2; exit 1; }

rm -rf /Library/SkyOneCode/hackintosh-cuda-sm75
rmdir /Library/SkyOneCode 2>/dev/null || true   # survives while the driver userland is installed
if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
  rm -rf "$(eval echo "~$SUDO_USER")/nvk-cuda/hackintosh-cuda-sm75" 2>/dev/null || true
fi

echo "Hackintosh-cuda removed. The CUDA sm_75 driver userland, if present, is managed by the driver uninstall."
