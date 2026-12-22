#!/bin/bash
# build.sh <out dir>  (or the old two-argument form: build.sh <mesa tree> <out file>)
#
# Builds the whole user-space telemetry suite as x86_64 macOS 15 binaries:
#   <out>/nvmtl-smi                 text/JSON/CSV GPU telemetry
#   <out>/nvidia-smi                NVIDIA-SMI-compatible table/query front end
#   <out>/libnvidia-ml.dylib        read-only NVML compatibility subset
#   <out>/nvmtl-hud.app             borderless always-on-top telemetry overlay
#
# Nothing here needs a Mesa tree any more: the tools read the sample NVAccel already
# publishes from RUSD, so IOKit and CoreFoundation are the only dependencies.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
if [ "$#" -ge 2 ]; then OUT=$2; else OUT=${1:?output directory}; fi
mkdir -p "$OUT"
CC="xcrun clang"
ARCH="-arch x86_64 -mmacosx-version-min=15.0"
WARN="-O2 -Wall -Wextra -Wno-unused-parameter"
IOKIT="-framework IOKit -framework CoreFoundation"

# nvmtl-smi
$CC $ARCH $WARN -I"$H" -o "$OUT/nvmtl-smi" "$H/nvmtl_smi.c" "$H/nvmtl_metrics.c" $IOKIT
# nvidia-smi
$CC $ARCH $WARN -I"$H" -o "$OUT/nvidia-smi" "$H/nvidia_smi.c" "$H/nvmtl_metrics.c" $IOKIT
# libnvidia-ml.dylib
$CC $ARCH $WARN -I"$H" -dynamiclib \
  -install_name /Library/NullMoth/nvml/libnvidia-ml.dylib \
  -current_version 1.0.0 -compatibility_version 1.0.0 \
  -o "$OUT/libnvidia-ml.dylib" "$H/libnvidia_ml.c" "$H/nvmtl_metrics.c" $IOKIT
# HUD application bundle
HUD="$OUT/nvmtl-hud.app"
rm -rf "$HUD"
mkdir -p "$HUD/Contents/MacOS"
cp "$H/Info.plist" "$HUD/Contents/Info.plist"
$CC $ARCH $WARN -fobjc-arc -I"$H" -o "$HUD/Contents/MacOS/nvmtl-hud" "$H/nvmtl_hud.m" "$H/nvmtl_metrics.c" \
  -framework Cocoa -framework IOKit -framework CoreFoundation

for f in "$OUT/nvmtl-smi" "$OUT/nvidia-smi" "$OUT/libnvidia-ml.dylib" "$HUD/Contents/MacOS/nvmtl-hud"; do
  codesign -f -s - "$f" >/dev/null 2>&1 || { echo "STOP: could not sign $f" >&2; exit 1; }
done
codesign --force -s - --deep "$HUD" >/dev/null 2>&1 || { echo "STOP: could not seal $HUD" >&2; exit 1; }
echo "built nvmtl-smi, nvidia-smi, libnvidia-ml.dylib and nvmtl-hud.app in $OUT"