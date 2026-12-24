#!/bin/bash
# Stage a cuda-triton release tree and cut the distributable zip.
# Run this on the build machine after unpacking a freshly built Triton wheel
# into pyroot/ (see scripts/unpack-wheel.sh).
#
# Decoupled from the PyTorch build number: the package only aligns with the
# PyTorch 2.16.0 series at the Inductor/Triton Python API level.  Rebuilding
# torch for a bug fix changes its "+git<hash>" suffix and needs NO Triton
# repack.  Likewise this bundle does not bundle or version-pair the CUDA
# userland; it only needs some Hackintosh-cuda-userland installed at runtime.
#
# Usage:  bash package/stage-triton.sh <version>
#         <version>  e.g. 3.9.0 (used in dir/zip name and VERSION; the Triton
#                    wheel build id, e.g. 3.9.0+gitf7963ff9, is recorded in
#                    VERSION for traceability)
#
# Output: dist/cuda-triton-v<version>-x86_64/  (staged tree + SHA256SUMS)
#         dist/cuda-triton-v<version>-x86_64.zip
#         dist/cuda-triton-v<version>-x86_64.zip.sha256
#
# The zip carries ONLY the triton package + dist-info + env/install/smoke/
# uninstall scripts.  No CUDA userland libraries or workers: those live in
# /Library/SkyOneCode/cuda-sm75 and are resolved at runtime through env.sh.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
version=${1:?usage: stage-triton.sh <version>}
stage="$repo_root/dist/cuda-triton-v$version-x86_64"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ -d "$repo_root/pyroot/triton" ] || die "pyroot/triton missing; run scripts/unpack-wheel.sh first"
dist_info=$(ls -d "$repo_root"/pyroot/triton-*.dist-info 2>/dev/null | head -1 || true)
[ -n "$dist_info" ] && [ -d "$dist_info" ] || die "pyroot/triton-*.dist-info missing; rerun scripts/unpack-wheel.sh"

step "triton build id from pyroot"
triton_ver=$(awk -F': ' '/^Version:/{print $2; exit}' "$dist_info/METADATA")
[ -n "$triton_ver" ] || die "could not read Version from $dist_info/METADATA"
echo "triton $triton_ver"

step "stage tree at $stage"
rm -rf "$stage"
mkdir -p "$stage/triton"

# template + runtime scripts
for f in env.sh install.sh uninstall.sh smoke.py; do
  cp "$repo_root/package/$f" "$stage/$f"
done
chmod 755 "$stage/install.sh" "$stage/uninstall.sh" "$stage/env.sh"
chmod 644 "$stage/smoke.py"

# triton package + dist-info
ditto "$repo_root/pyroot/triton" "$stage/triton/triton"
ditto "$dist_info" "$stage/triton/$(basename "$dist_info")"
find "$stage/triton" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$stage/triton" -name "*.pyc" -type f -delete 2>/dev/null || true

step "consistency guards"
if grep -q 'TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0' "$stage/env.sh"; then
  die "env.sh must not disable Inductor's static CUDA launcher; NVK supports its driver API"
fi
grep -q 'CUDA_USERLAND="\${NVK_CUDA_USERLAND:-/Library/SkyOneCode/cuda-sm75}"' "$stage/env.sh" \
  || die "env.sh lost the default CUDA userland install path"
grep -q 'libcuda_nvk.dylib' "$stage/install.sh" \
  || die "install.sh lost the CUDA userland presence check"
[ -x "$stage/triton/triton/backends/nvidia/bin/ptxas" ] \
  || die "ptxas shim missing or not executable; Triton cannot assemble PTX"
[ -f "$stage/triton/triton/_C/libtriton.so" ] \
  || die "libtriton.so missing; Triton cannot import"
[ -f "$stage/triton/$(basename "$dist_info")/entry_points.txt" ] \
  || die "triton dist-info entry_points.txt missing; backend discovery would fail"
# Guard: this zip must not carry CUDA userland libraries or workers.
if find "$stage" \( -name 'libcuda_nvk.dylib' -o -name 'ptxjit' \
     -o -name 'libnvJitLink*' -o -name '*.sm_75.cubin' \) | grep -q .; then
  die "staged tree contains CUDA userland files; they belong in Hackintosh-cuda-userland"
fi

step "sign Mach-O files"
signed=0
while IFS= read -r f; do
  case "$(/usr/bin/file -b "$f" 2>/dev/null)" in
    *Mach-O*) ;;
    *) continue ;;
  esac
  if [ -L "$f" ]; then continue; fi
  /usr/bin/codesign -f -s - "$f" >/dev/null 2>&1 || die "could not sign $f"
  /usr/bin/codesign --verify --strict "$f" >/dev/null 2>&1 || die "signature check failed: $f"
  signed=$((signed + 1))
done < <(/usr/bin/find "$stage/triton" -type f | /usr/bin/sort)
[ "$signed" -gt 0 ] || die "no Mach-O files found to sign"
echo "signed $signed Mach-O files"

step "VERSION"
cat > "$stage/VERSION" <<EOF
version: $version
triton: $triton_ver
torch: 2.16.0 series (tested with 2.16.0a0+gitffbfc06; not pinned to a build hash)
python: cp313 (user-provided)
targets: sm_75
install: triton + dist-info into official Python 3.13 site-packages;
         helper scripts into site-packages/cuda_triton_runtime
cuda userland: external, /Library/SkyOneCode/cuda-sm75 (Hackintosh-cuda-userland);
               not bundled and not version-paired (any installed userland works)
kernels: ptxas shim assembles PTX at runtime via userland ptxjit + libnvJitLink
         (not bundled); sm_75 only
EOF
cat "$stage/VERSION"

step "SHA256SUMS"
( cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z \
    | xargs -0 shasum -a 256 > SHA256SUMS )
( cd "$stage" && shasum -a 256 -c SHA256SUMS --quiet ) && echo "SHA256SUMS verified"

step "cut zip"
mkdir -p "$repo_root/dist"
zip_path="$repo_root/dist/cuda-triton-v$version-x86_64.zip"
rm -f "$zip_path" "$zip_path.sha256"
ditto -c -k --sequesterRsrc --keepParent "$stage" "$zip_path"
echo "zip: $zip_path ($(du -h "$zip_path" | cut -f1))"
( cd "$repo_root/dist" && shasum -a 256 "cuda-triton-v$version-x86_64.zip" | tee "cuda-triton-v$version-x86_64.zip.sha256" )

cat <<NOTE

Staging complete. Before publishing remember:
- this zip does not bundle CUDA libs/cubins/workers; users must have a
  Hackintosh-cuda-userland package installed at /Library/SkyOneCode/cuda-sm75
  (install.sh checks the path and stops when missing)
- no torch build-hash pairing: repack cuda-triton only when Triton itself changes
NOTE