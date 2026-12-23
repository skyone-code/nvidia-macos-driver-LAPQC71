#!/bin/bash
# Hackintosh-cuda-llama installer template: verify integrity, then install the
# llama.cpp package to /Library/SkyOneCode/hackintosh-cuda-sm75 (root:wheel; sudo
# required). CUDA libraries are NOT bundled: they come from the separate
# Hackintosh-cuda-userland package at /Library/SkyOneCode/cuda-sm75, which must
# be installed first. Requires the LAPQC71 NVIDIA driver (or a compatible NVRM).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
dest="/Library/SkyOneCode/hackintosh-cuda-sm75"
CUDA_USERLAND="/Library/SkyOneCode/cuda-sm75"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo: sudo bash install.sh (the target /Library/SkyOneCode is root-owned)"

step "integrity check"
[ -f "$here/SHA256SUMS" ] || die "SHA256SUMS missing; package is incomplete"
cd "$here"
shasum -a 256 -c SHA256SUMS --quiet || die "integrity check failed; do not install a modified package"

step "target sanity"
[ "$(uname)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || die "Intel x86_64 macOS required"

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
done < <(/usr/bin/find "$here/bin" -type f | /usr/bin/sort)
[ "$signed" -gt 0 ] || die "no Mach-O files found to verify"
echo "ok  $signed Mach-O files carry valid signatures"

step "CUDA userland check"
[ -f "$CUDA_USERLAND/lib/libcuda_nvk.dylib" ] \
    || die "CUDA userland missing at $CUDA_USERLAND; install Hackintosh-cuda-userland-v*-sm75 first (this package no longer bundles CUDA libraries)"

step "install to $dest"
mkdir -p /Library/SkyOneCode
rm -rf "$dest"
ditto "$here" "$dest"
rm -f "$dest/install.sh" "$dest/SHA256SUMS"
chown -R root:wheel "$dest"
# retire the original 3.4.2 home-dir install
if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
  rm -rf "$(eval echo "~$SUDO_USER")/nvk-cuda/hackintosh-cuda-sm75" 2>/dev/null || true
fi

step "smoke test"
source "$dest/env.sh"
"$CUDA_USERLAND/bin/vector_add" "$CUDA_USERLAND/share/nvk-cuda/kernels/general/vector_add.sm_75.cubin" >/dev/null \
    || die "GPU smoke test failed; check the CUDA userland package and the NVRM driver are installed and loaded"
echo "OK: vector_add ran on the GPU through the shared CUDA userland."

cat <<'USAGE'

Installed. Quick start:

  source /Library/SkyOneCode/hackintosh-cuda-sm75/env.sh
  /Library/SkyOneCode/hackintosh-cuda-sm75/llama-infer -m model.gguf -ngl 99 -p "你好"

Bring your own GGUF model. GGML_CUDA_PDL=0 and LLAMA_ARG_DEVICE=CUDA0 are preset
by env.sh / llama-infer; both are required on sm_75.
CUDA libraries are provided by /Library/SkyOneCode/cuda-sm75 (Hackintosh-cuda-userland).
To remove: sudo bash /Library/SkyOneCode/hackintosh-cuda-sm75/uninstall.sh
USAGE
