#!/bin/bash
# Hackintosh-cuda installer template (v3.4.3+): verify integrity, then install to
# /Library/SkyOneCode/hackintosh-cuda-sm75 (root:wheel; sudo required).
# Requires the LAPQC71 NVIDIA driver (or a compatible NVRM) already installed.
# 3.4.3+: root-owned location under the fork's own /Library/SkyOneCode root — the
# pre-3.4.3 home-dir install (~/nvk-cuda/hackintosh-cuda-sm75) is retired on the way.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
dest="/Library/SkyOneCode/hackintosh-cuda-sm75"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo: sudo bash install.sh (the target /Library/SkyOneCode is root-owned)"

step "integrity check"
[ -f "$here/SHA256SUMS" ] || die "SHA256SUMS missing; package is incomplete"
cd "$here"
shasum -a 256 -c SHA256SUMS --quiet || die "integrity check failed; do not install a modified package"

step "target sanity"
[ "$(uname)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || die "Intel x86_64 macOS required"

step "install to $dest"
mkdir -p /Library/SkyOneCode
rm -rf "$dest"
ditto "$here" "$dest"
rm -f "$dest/install.sh" "$dest/SHA256SUMS"
chown -R root:wheel "$dest"
# retire the pre-3.4.3 home-dir install
if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
  rm -rf "$(eval echo "~$SUDO_USER")/nvk-cuda/hackintosh-cuda-sm75" 2>/dev/null || true
fi

step "smoke test"
source "$dest/env.sh"
"$dest/bin/vector_add" "$dest/share/nvk-cuda/kernels/general/vector_add.sm_75.cubin" >/dev/null \
    || die "GPU smoke test failed; check the NVRM driver is installed and loaded"
echo "OK: vector_add ran on the GPU."

cat <<'USAGE'

Installed. Quick start:

  source /Library/SkyOneCode/hackintosh-cuda-sm75/env.sh
  /Library/SkyOneCode/hackintosh-cuda-sm75/verify.sh            # CUDA layer smoke tests
  /Library/SkyOneCode/hackintosh-cuda-sm75/llama-infer -m model.gguf -ngl 99 -p "你好"

Bring your own GGUF model. GGML_CUDA_PDL=0 and LLAMA_ARG_DEVICE=CUDA0 are preset
by env.sh / llama-infer; both are required on sm_75.
To remove: sudo bash /Library/SkyOneCode/hackintosh-cuda-sm75/uninstall.sh
USAGE
