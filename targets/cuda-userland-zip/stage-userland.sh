#!/bin/bash
# Stage Hackintosh-cuda-userland-v<version>-sm75 from targets/sm_75 and cut the zip.
#
# Usage: stage-userland.sh <version> [out-dir] [targets-dir]
#   out-dir      default: <repo>/dist
#   targets-dir  default: <repo>/targets/sm_75 (lib + bin + share/nvk-cuda/kernels, same round)
#
# The staged tree is what gets installed to /Library/SkyOneCode/cuda-sm75:
#   lib/      13 CUDA libs (plain names are symlinks to the *_nvk real files) + ptxjit + nvrtc_compile
#   bin/      vector_add / cublaslt_matmul / gemm_ex / cublas_gemm_batched_ex
#   share/    sm_75 cubins (dylibs resolve <dylib dir>/../share/nvk-cuda/kernels/...)
#   env.sh / verify.sh / README.md / LICENSE / NOTICE / VERSION
#   install.sh / uninstall.sh / SHA256SUMS
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
version=${1:?usage: stage-userland.sh <version> [out-dir] [targets-dir]}
out_dir=${2:-$repo/dist}
targets=${3:-$repo/targets/sm_75}

name="Hackintosh-cuda-userland-v$version-sm75"
stage="$out_dir/$name"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ -d "$targets/lib" ] || die "targets lib dir not found: $targets"
[ -d "$targets/bin" ] || die "targets bin dir not found: $targets"
kernels="$targets/share/nvk-cuda/kernels"
[ -d "$kernels" ] || die "kernels dir missing: $kernels"
[ -f "$targets/verify.sh" ] || die "verify.sh missing in $targets"

step "stage tree at $stage"
rm -rf "$stage"
mkdir -p "$stage"

# lib: copy preserving symlinks. Plain names MUST stay symlinks to the *_nvk real
# files; a dereferenced copy makes a process hold two shim instances (LazyNVRTC
# dlopens both the macOS and the Linux name and the un-initialized one answers).
cp -R "$targets/lib" "$stage/lib"
for n in libcuda libcudart libcublas libcublasLt libcudnn libcufft libcurand libcusolver libcusparse libcupti libnvrtc libnvvm libnvJitLink; do
  [ -L "$stage/lib/$n.dylib" ] || die "lib/$n.dylib is not a symlink after copy; refusing a dereferenced lib set"
  [ -f "$stage/lib/$n.dylib" ] || die "lib/$n.dylib target missing"
done
for s in libcuda.so.1 libnvrtc.so.12; do
  [ -L "$stage/lib/$s" ] || die "lib/$s symlink missing (torch LazyNVRTC dlopens the Linux name)"
done
# Runtime workers live next to the libs: ptxjit beside libcuda_nvk, nvrtc_compile beside libnvrtc_nvk.
for f in ptxjit nvrtc_compile; do
  [ -f "$stage/lib/$f" ] || die "missing $f in targets lib dir (must ship with the libs)"
  chmod 755 "$stage/lib/$f"
done

cp -R "$targets/bin" "$stage/bin"
cp -R "$targets/share" "$stage/share"
cp "$targets/verify.sh" "$stage/verify.sh"

for f in install.sh uninstall.sh env.sh README.md; do cp "$here/$f" "$stage/$f"; done
cp "$repo/LICENSE" "$stage/LICENSE"
cp "$repo/NOTICE" "$stage/NOTICE"
chmod 755 "$stage/install.sh" "$stage/uninstall.sh" "$stage/env.sh" "$stage/verify.sh"

step "kernel images"
cubin_count=$(find "$stage/share/nvk-cuda/kernels" -name "*.sm_75.cubin" | wc -l | tr -d ' ')
[ "$cubin_count" -ge 90 ] || die "only $cubin_count sm_75 cubins staged; kernels tree looks truncated"
echo "staged $cubin_count sm_75 cubins"

step "sign Mach-O files"
# CUDA userland is ordinary userspace (it does not belong in NMTrustList), but
# every Mach-O in the package should carry a valid ad-hoc signature before the
# manifest is generated, so checksums cover the signed bytes and install.sh can
# verify the tree before deploying it.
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
done < <(/usr/bin/find "$stage/lib" "$stage/bin" -type f | /usr/bin/sort)
[ "$signed" -gt 0 ] || die "no Mach-O files found to sign"
echo "signed $signed Mach-O files"

step "VERSION provenance"
# The commit that last touched the CUDA sources or the sm_75 library set.
# Build output (cuda/build-sm75) is tracked for historical reasons; its object
# churn must not mark a clean source round as dirty or shadow the real commit.
drv_commit=$(git -C "$repo" log -1 --format=%h -- cuda targets/sm_75 ':(exclude)cuda/build-sm75' 2>/dev/null || echo unknown)
if ! git -C "$repo" diff --quiet -- cuda targets/sm_75 ':(exclude)cuda/build-sm75' 2>/dev/null; then
  drv_commit="$drv_commit-dirty"
fi
cat > "$stage/VERSION" <<EOF
version: $version
component: CUDA userland (NVK-CUDA sm_75)
targets: sm_75
driver-repo commit of CUDA lib round: $drv_commit
libcuda_nvk: $(shasum -a 256 "$stage/lib/libcuda_nvk.dylib" | cut -d' ' -f1)
cubins: $cubin_count sm_75 cubins
nvJitLink: 12.9.86 (ELF blob prepared by install.sh under /Library/SkyOneCode/NVK-CUDA)
install prefix: /Library/SkyOneCode/cuda-sm75
consumers: Hackintosh-cuda-llama, Hackintosh-cuda-pytorch (resolve CUDA libs from the install prefix)
EOF
cat "$stage/VERSION"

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
- install.sh checks SHA256SUMS, installs to /Library/SkyOneCode/cuda-sm75 and
  prepares /Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86
- lib/ must stay this round's build: consumers (llama / pytorch) no longer bundle
  CUDA libraries; they resolve everything from the install prefix
NOTE
