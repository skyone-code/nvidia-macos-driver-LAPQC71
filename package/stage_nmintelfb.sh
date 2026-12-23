#!/bin/bash
# stage_nmintelfb.sh <pkgroot> <NMIntelFB.kext>: stage the LAPQC71 hybrid panel driver into a package tree.
# install.sh installs the copy in Library/Extensions; Library/NullMoth/kexts keeps the same signed copy for the
# optional-kext cache layout the package already uses.
set -euo pipefail
ROOT=${1:?pkgroot}; SRC=${2:?NMIntelFB.kext}
[ -f "$SRC/Contents/MacOS/NMIntelFB" ] && [ -f "$SRC/Contents/Info.plist" ] || {
  echo "STOP: $SRC is not a complete NMIntelFB.kext" >&2; exit 1;
}
[ "$(plutil -extract CFBundleIdentifier raw -o - "$SRC/Contents/Info.plist" 2>/dev/null)" = com.nullmoth.NMIntelFB ] || {
  echo "STOP: $SRC is not com.nullmoth.NMIntelFB" >&2; exit 1;
}
lipo -archs "$SRC/Contents/MacOS/NMIntelFB" | grep -qx x86_64 || {
  echo "STOP: $SRC/Contents/MacOS/NMIntelFB is not x86_64" >&2; exit 1;
}
HERE=$(cd "$(dirname "$0")" && pwd)
DST="$ROOT/Library/Extensions/NMIntelFB.kext"
CACHE="$ROOT/Library/NullMoth/kexts/NMIntelFB.kext"
rm -rf "$DST" "$CACHE"
mkdir -p "$(dirname "$DST")" "$(dirname "$CACHE")"
ditto "$SRC" "$DST"
chmod -R 755 "$DST"
codesign --force --sign - "$DST" >/dev/null 2>&1 || { echo "STOP: could not sign NMIntelFB.kext" >&2; exit 1; }
codesign --verify --strict "$DST" >/dev/null 2>&1 || { echo "STOP: NMIntelFB.kext signature does not verify" >&2; exit 1; }
ditto "$DST" "$CACHE"
chmod -R 755 "$CACHE"
while IFS= read -r f; do
  bash "$HERE/sums_refresh.sh" "$ROOT" "$f"
done < <(cd "$ROOT" && find Library/Extensions/NMIntelFB.kext Library/NullMoth/kexts/NMIntelFB.kext -type f | LC_ALL=C sort)
echo "staged NMIntelFB: $(shasum -a 256 "$DST/Contents/MacOS/NMIntelFB" | cut -c1-8)"