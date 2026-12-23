#!/bin/bash
# stage_nvmtl.sh <pkgroot> <nvmtl build dir>: stage nvmtl-smi, nvidia-smi, libnvidia-ml.dylib and
# the nvmtl-hud app into a package tree. The build dir is what tools/nvmtl-smi/build.sh produces.
set -euo pipefail
ROOT=${1:?pkgroot}; BIN=${2:?nvmtl build directory}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../tools/nvmtl-smi" && pwd)
for f in "$BIN/nvmtl-smi" "$BIN/nvidia-smi" "$BIN/libnvidia-ml.dylib" "$BIN/nvmtl-hud.app/Contents/MacOS/nvmtl-hud"; do
  [ -f "$f" ] || { echo "STOP: $f is missing (run tools/nvmtl-smi/build.sh first)" >&2; exit 1; }
done
for f in "$BIN/nvmtl-smi" "$BIN/nvidia-smi" "$BIN/libnvidia-ml.dylib" "$BIN/nvmtl-hud.app/Contents/MacOS/nvmtl-hud"; do
  lipo -archs "$f" | grep -qx x86_64 || { echo "STOP: $f is not x86_64" >&2; exit 1; }
done
T="$ROOT/Library/NullMoth/tools"; V="$ROOT/Library/NullMoth/nvml"; H="$ROOT/Library/NullMoth/hud"
rm -rf "$T" "$V" "$H"
mkdir -p "$T" "$V/include" "$H"
cp "$BIN/nvmtl-smi" "$T/nvmtl-smi"
cp "$BIN/nvidia-smi" "$T/nvidia-smi"
cp "$BIN/libnvidia-ml.dylib" "$V/libnvidia-ml.dylib"
cp "$SRC/nvml.h" "$V/include/nvml.h"
ditto "$BIN/nvmtl-hud.app" "$H/nvmtl-hud.app"
chmod 755 "$T/nvmtl-smi" "$T/nvidia-smi" "$V/libnvidia-ml.dylib" "$H/nvmtl-hud.app/Contents/MacOS/nvmtl-hud"
chmod 644 "$V/include/nvml.h"
for f in "$T/nvmtl-smi" "$T/nvidia-smi" "$V/libnvidia-ml.dylib"; do
  codesign -f -s - "$f" >/dev/null 2>&1 || { echo "STOP: could not sign $f" >&2; exit 1; }
done
codesign --force -s - --deep "$H/nvmtl-hud.app" >/dev/null 2>&1 || { echo "STOP: could not seal nvmtl-hud.app" >&2; exit 1; }
while IFS= read -r f; do
  bash "$HERE/sums_refresh.sh" "$ROOT" "$f"
done < <(cd "$ROOT" && find Library/NullMoth/tools Library/NullMoth/nvml Library/NullMoth/hud -type f | LC_ALL=C sort)
echo "staged nvmtl tools: nvmtl-smi $(shasum -a 256 "$T/nvmtl-smi" | cut -c1-8), nvidia-smi $(shasum -a 256 "$T/nvidia-smi" | cut -c1-8), libnvidia-ml $(shasum -a 256 "$V/libnvidia-ml.dylib" | cut -c1-8)"