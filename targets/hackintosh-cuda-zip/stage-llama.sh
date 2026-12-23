#!/bin/bash
# Stage Hackintosh-cuda-llama-<build>-sm75 from a llama.cpp build bin directory
# and cut the zip. Keeps the package version tied to the llama.cpp build number.
#
# Usage: stage-llama.sh <build-number> <bin-dir> [out-dir]
#   build-number  e.g. b12921 (used in dir/zip name)
#   bin-dir       directory containing the llama.cpp binaries/libraries to ship
#   out-dir       default: <repo>/dist
#
# Every Mach-O shipped in bin/ is ad-hoc signed before SHA256SUMS is generated,
# and install.sh verifies those signatures before deploying the package.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
workspace=$(cd "$repo/../.." && pwd -P)

build=${1:?usage: stage-llama.sh <build-number> <bin-dir> [out-dir]}
bin_dir=${2:?usage: stage-llama.sh <build-number> <bin-dir> [out-dir]}
out_dir=${3:-$repo/dist}
bin_dir=$(cd "$bin_dir" && pwd -P)

name="Hackintosh-cuda-llama-${build}-sm75"
stage="$out_dir/$name"
license_llama="$workspace/03-llama包/cuda-userland/llama.cpp/LICENSE"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ -d "$bin_dir" ] || die "bin directory not found: $bin_dir"
[ -f "$license_llama" ] || die "llama.cpp LICENSE not found: $license_llama"

step "stage tree at $stage"
rm -rf "$stage"
mkdir -p "$stage/bin"

for f in \
  libggml-base.1.1.1.dylib libggml-base.1.dylib libggml-base.dylib \
  libggml-cpu-cannonlake.so libggml-cpu-haswell.so libggml-cpu-skylakex.so libggml-cpu-x64.so \
  libggml-cuda.dylib libggml-cuda.so \
  libggml.1.1.1.dylib libggml.1.dylib libggml.dylib \
  libllama-batched-bench-impl.dylib libllama-bench-impl.dylib libllama-cli-impl.dylib \
  libllama-common.1.1.0.dylib libllama-common.1.dylib libllama-common.dylib \
  libllama-completion-impl.dylib libllama-fit-params-impl.dylib libllama-perplexity-impl.dylib \
  libllama-quantize-impl.dylib libllama-server-impl.dylib \
  libllama.1.1.0.dylib libllama.1.dylib libllama.dylib \
  libmtmd.1.1.0.dylib libmtmd.1.dylib libmtmd.dylib \
  llama-bench llama-cli llama-completion llama-perplexity llama-server; do
  [ -e "$bin_dir/$f" ] || [ -L "$bin_dir/$f" ] || die "missing $f in $bin_dir"
  cp -Pp "$bin_dir/$f" "$stage/bin/$f"
done

for f in env.sh install.sh uninstall.sh llama-infer README.md; do
  cp "$here/$f" "$stage/$f"
done
cp "$repo/LICENSE" "$stage/LICENSE"
cp "$repo/NOTICE" "$stage/NOTICE"
cp "$license_llama" "$stage/LICENSE.llama.cpp"
chmod 755 "$stage/install.sh" "$stage/uninstall.sh" "$stage/env.sh" "$stage/llama-infer"

# Regular-name aliases that the binaries resolve via @rpath must stay symlinks.
while IFS=: read -r link target; do
  rm -f "$stage/bin/$link"
  ln -s "$target" "$stage/bin/$link"
done <<'LINKS'
libggml-base.dylib:libggml-base.1.dylib
libggml-base.1.dylib:libggml-base.1.1.1.dylib
libggml.dylib:libggml.1.dylib
libggml.1.dylib:libggml.1.1.1.dylib
libggml-cuda.so:libggml-cuda.dylib
libllama-common.dylib:libllama-common.1.dylib
libllama-common.1.dylib:libllama-common.1.1.0.dylib
libllama.dylib:libllama.1.dylib
libllama.1.dylib:libllama.1.1.0.dylib
libmtmd.1.dylib:libmtmd.1.1.0.dylib
libmtmd.dylib:libmtmd.1.dylib
LINKS
for f in libggml-base.1.1.1.dylib libggml.1.1.1.dylib libggml-cuda.dylib \
         libllama-common.1.1.0.dylib libllama.1.1.0.dylib libmtmd.1.1.0.dylib; do
  [ -f "$stage/bin/$f" ] || die "missing real library $f after copy"
done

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
done < <(/usr/bin/find "$stage/bin" -type f | /usr/bin/sort)
[ "$signed" -gt 0 ] || die "no Mach-O files found to sign"
echo "signed $signed Mach-O files"

step "SHA256SUMS"
( cd "$stage" && find . \( -type f -o -type l \) ! -name SHA256SUMS -print0 | sort -z \
    | xargs -0 shasum -a 256 > SHA256SUMS )
( cd "$stage" && shasum -a 256 -c SHA256SUMS --quiet ) && echo "SHA256SUMS verified"

step "cut zip"
mkdir -p "$out_dir"
zip_path="$out_dir/$name.zip"
rm -f "$zip_path"
ditto -c -k --sequesterRsrc --keepParent "$stage" "$zip_path"
echo "zip: $zip_path ($(du -h "$zip_path" | cut -f1))"
( cd "$out_dir" && shasum -a 256 "$name.zip" | tee "$name.zip.sha256" )

cat <<NOTE

Staging complete: $stage
- install.sh checks SHA256SUMS and verifies every Mach-O signature before install
- CUDA libraries come from /Library/SkyOneCode/cuda-sm75 (Hackintosh-cuda-userland)
NOTE