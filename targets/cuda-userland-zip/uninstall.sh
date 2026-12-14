#!/bin/bash
# Hackintosh-cuda-userland uninstaller (ships inside the installed tree at
# /Library/SkyOneCode/cuda-sm75/uninstall.sh): removes the CUDA userland tree
# and the nvJitLink blob it prepared under /Library/SkyOneCode/NVK-CUDA.
# Consumer trees (hackintosh-cuda-sm75, pytorch-sm75) and the LAPQC71 driver
# itself are not touched — remove them with their own uninstallers.
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "STOP: run with sudo: sudo bash uninstall.sh" >&2; exit 1; }

dest="/Library/SkyOneCode/cuda-sm75"

if [ -d "$dest" ]; then
  rm -rf "$dest"
  echo "removed $dest"
else
  echo "nothing to remove ($dest absent)"
fi
if [ -d /Library/SkyOneCode/NVK-CUDA ]; then
  rm -rf /Library/SkyOneCode/NVK-CUDA
  echo "removed /Library/SkyOneCode/NVK-CUDA"
fi
rmdir /Library/SkyOneCode 2>/dev/null || true

echo "note: consumer packages (hackintosh-cuda-sm75, pytorch-sm75) and the LAPQC71"
echo "      driver were left in place; CUDA consumers need this package reinstalled."
