#!/bin/bash
# Hackintosh-cuda-llama uninstaller (ships inside the installed tree at
# /Library/SkyOneCode/hackintosh-cuda-sm75/uninstall.sh): removes that tree and the
# retired original-3.4.2 home-dir install. The shared CUDA userland
# (/Library/SkyOneCode/cuda-sm75) and the kext/driver are not touched — use the
# userland package's own uninstall.sh / the driver package's uninstall.sh.
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "STOP: run with sudo: sudo bash uninstall.sh" >&2; exit 1; }

rm -rf /Library/SkyOneCode/hackintosh-cuda-sm75
rmdir /Library/SkyOneCode 2>/dev/null || true   # survives while other packages are installed
if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
  rm -rf "$(eval echo "~$SUDO_USER")/nvk-cuda/hackintosh-cuda-sm75" 2>/dev/null || true
fi

echo "Hackintosh-cuda llama removed. The shared CUDA userland (/Library/SkyOneCode/cuda-sm75),"
echo "if present, is managed by Hackintosh-cuda-userland's own uninstall.sh."
