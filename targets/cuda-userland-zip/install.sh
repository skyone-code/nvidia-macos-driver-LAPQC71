#!/bin/bash
# Hackintosh-cuda-userland installer: verify integrity, install the sm_75 CUDA
# userland to /Library/SkyOneCode/cuda-sm75 (root:wheel), prepare the nvJitLink
# ELF blob under /Library/SkyOneCode/NVK-CUDA, then run a GPU smoke test.
# Requires the LAPQC71 NVIDIA driver (kext + renderer) for the smoke test.
# Consumer packages (llama / pytorch / ...) link against this install tree, so
# install this package before them.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
dest="/Library/SkyOneCode/cuda-sm75"
jit_dir="/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86"
jit_lib="$jit_dir/libnvJitLink.so.12"
JITLINK_VERSION="12.9.86"
URL_WHEEL="https://files.pythonhosted.org/packages/46/0c/c75bbfb967457a0b7670b8ad267bfc4fffdf341c074e0a80db06c24ccfd4/nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
SHA_WHEEL="e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9"
JITLINK_MEMBER="nvidia/nvjitlink/lib/libnvJitLink.so.12"
SHA_JITLINK="02d3acb5fe598dd20f0fca3cc03734ad164037a22747a01900561a42d0b8448f"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

[ "$(id -u)" = 0 ] || die "run with sudo: sudo bash install.sh (the target /Library/SkyOneCode is root-owned)"

step "integrity check"
[ -f "$here/SHA256SUMS" ] || die "SHA256SUMS missing; package is incomplete"
cd "$here"
shasum -a 256 -c SHA256SUMS --quiet || die "integrity check failed; do not install a modified package"

step "target sanity"
[ "$(uname)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || die "Intel x86_64 macOS required"
# Plain names must stay symlinks to the *_nvk real files. A dereferenced copy makes
# a process hold two shim instances (LazyNVRTC dlopens both the macOS and Linux name).
for n in libcuda libcudart libcublas libcublasLt libcudnn libcufft libcurand libcusolver libcusparse libcupti libnvrtc libnvvm libnvJitLink; do
  [ -L "$here/lib/$n.dylib" ] || die "lib/$n.dylib is not a symlink; package corrupted"
done

step "signature check"
signed=0
while IFS= read -r f; do
  case "$(/usr/bin/file -b "$f" 2>/dev/null)" in
    *Mach-O*) ;;
    *) continue ;;
  esac
  if [ -L "$f" ]; then continue; fi
  /usr/bin/codesign --verify --strict "$f" >/dev/null 2>&1 || die "unsigned or invalid Mach-O signature: ${f#"$here/"}"
  signed=$((signed + 1))
done < <(/usr/bin/find "$here/lib" "$here/bin" -type f | /usr/bin/sort)
[ "$signed" -gt 0 ] || die "no Mach-O files found to verify"
echo "ok  $signed Mach-O files carry valid signatures"

step "install to $dest"
mkdir -p /Library/SkyOneCode
rm -rf "$dest"
ditto "$here" "$dest"
rm -f "$dest/install.sh" "$dest/SHA256SUMS"
chown -R root:wheel "$dest"

step "nvJitLink ELF blob ($JITLINK_VERSION) under /Library/SkyOneCode/NVK-CUDA"
if [ -f "$jit_lib" ] && [ "$(sha256 "$jit_lib")" = "$SHA_JITLINK" ]; then
  echo "ok  existing $jit_lib matches the pinned SHA-256"
else
  src=
  for home in "$(eval echo "~${SUDO_USER:-$USER}")" "$HOME"; do
    [ -n "$home" ] || continue
    cand="$home/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-$JITLINK_VERSION/libnvJitLink.so.12"
    if [ -f "$cand" ] && [ "$(sha256 "$cand")" = "$SHA_JITLINK" ]; then src=$cand; break; fi
  done
  if [ -n "$src" ]; then
    echo "migrating from $src"
    mkdir -p "$jit_dir"
    install -m 0644 -o root -g wheel "$src" "$jit_lib"
  else
    echo "fetching nvidia-nvjitlink-cu12 $JITLINK_VERSION from PyPI"
    tmp=$(mktemp -d /var/tmp/nvk-jitlink.XXXXXX)
    curl -fL --proto '=https' --tlsv1.2 --retry 3 --connect-timeout 20 -sS -o "$tmp/w.whl" "$URL_WHEEL" \
      || { rm -rf "$tmp"; die "download failed: $URL_WHEEL"; }
    [ "$(sha256 "$tmp/w.whl")" = "$SHA_WHEEL" ] || { rm -rf "$tmp"; die "wheel SHA-256 mismatch"; }
    unzip -p "$tmp/w.whl" "$JITLINK_MEMBER" > "$tmp/libnvJitLink.so.12"
    [ "$(sha256 "$tmp/libnvJitLink.so.12")" = "$SHA_JITLINK" ] || { rm -rf "$tmp"; die "nvJitLink SHA-256 mismatch"; }
    mkdir -p "$jit_dir"
    install -m 0644 -o root -g wheel "$tmp/libnvJitLink.so.12" "$jit_lib"
    printf 'Source: nvidia-nvjitlink-cu12 %s\nPyPI wheel SHA-256: %s\nMember: %s\nExtracted library SHA-256: %s\n' \
      "$JITLINK_VERSION" "$SHA_WHEEL" "$JITLINK_MEMBER" "$SHA_JITLINK" > "$jit_dir/PROVENANCE.txt"
    chown root:wheel "$jit_dir/PROVENANCE.txt"
    chmod 644 "$jit_dir/PROVENANCE.txt"
    rm -rf "$tmp"
  fi
  chown root:wheel "$jit_dir" "$jit_lib"
fi
# The old driver-installed tree came from a 0700 per-user cache; make the blob
# readable so ptxjit works for every user.
chmod 755 /Library/SkyOneCode/NVK-CUDA "$jit_dir"
chmod 644 "$jit_lib"
if [ -e "$jit_dir/PROVENANCE.txt" ]; then chmod 644 "$jit_dir/PROVENANCE.txt"; fi
echo "ok  $jit_lib"

step "GPU smoke test"
if /usr/sbin/kextstat -l 2>/dev/null | grep -q NVRM; then
  # shellcheck disable=SC1091
  source "$dest/env.sh"
  "$dest/bin/vector_add" "$dest/share/nvk-cuda/kernels/general/vector_add.sm_75.cubin" >/dev/null \
    || die "GPU smoke test failed; check the LAPQC71 driver is installed and loaded"
  echo "OK: vector_add ran on the GPU."
  # Informational: full suite counts (test coverage depends on the lib round).
  "$dest/verify.sh" 2>/dev/null | grep -E 'PASS=' || true
else
  echo "NOTE: NVRM kext is not loaded; skipping the GPU smoke test."
  echo "      After installing/loading the driver, run: $dest/verify.sh"
fi

cat <<'USAGE'

Installed. Quick start:

  source /Library/SkyOneCode/cuda-sm75/env.sh
  /Library/SkyOneCode/cuda-sm75/verify.sh                 # CUDA layer smoke tests

Consumer packages (Hackintosh-cuda-llama, Hackintosh-cuda-pytorch, ...) pick their
CUDA libraries up from /Library/SkyOneCode/cuda-sm75/lib automatically once installed.
To remove: sudo bash /Library/SkyOneCode/cuda-sm75/uninstall.sh
USAGE
