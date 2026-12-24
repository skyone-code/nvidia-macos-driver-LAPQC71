#!/bin/bash
# cuda-triton installer: verify integrity, install triton + its dist-info into
# the official Python 3.13 site-packages tree, install helper scripts into
# site-packages/cuda_triton_runtime/, then run a Triton + torch.compile GPU
# smoke test as the invoking user.
# Requires: the LAPQC71 NVIDIA driver (kext + renderer) and the Hackintosh-cuda
# userland package at /Library/SkyOneCode/cuda-sm75.  Torch is optional: this
# package is decoupled from the torch build number, and is tested against the
# PyTorch 2.16.0 series.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo: sudo bash install.sh (writes to the Python 3.13 site-packages)"

step "integrity check"
[ -f "$here/SHA256SUMS" ] || die "SHA256SUMS missing; package is incomplete"
cd "$here"
shasum -a 256 -c SHA256SUMS --quiet || die "integrity check failed; do not install a modified package"
cd "$OLDPWD"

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
done < <(/usr/bin/find "$here/triton" -type f | /usr/bin/sort)
[ "$signed" -gt 0 ] || die "no Mach-O files found to verify"
echo "ok  $signed Mach-O files carry valid signatures"

step "CUDA userland check"
[ -f /Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib ] \
  || die "CUDA userland missing at /Library/SkyOneCode/cuda-sm75; install Hackintosh-cuda-userland-v*-sm75 first (this package does not bundle CUDA libraries)"

# Run a command as the invoking (non-root) user, with its own HOME.
run_as_user() {
  if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    sudo -H -u "$SUDO_USER" "$@"
  else
    "$@"
  fi
}

step "python3.13 check"
find_py313() {
  local c
  for c in /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 \
           /usr/local/bin/python3.13 \
           /opt/homebrew/bin/python3.13 \
           "$(run_as_user /bin/zsh -lc 'command -v python3.13' 2>/dev/null || true)"; do
    [ -x "$c" ] || continue
    "$c" -c 'import sys; assert sys.version_info[:2] == (3, 13), sys.version' 2>/dev/null || continue
    printf '%s' "$c"; return 0
  done
  return 1
}
PY3=$(find_py313) || die "python3.13 not found; install the official python.org 3.13 macOS pkg first"
printf 'ok  python3.13: %s\n' "$PY3"

[ -f "$here/VERSION" ] || die "VERSION missing; package is incomplete"
version=$(awk -F': ' '/^version:/{print $2}' "$here/VERSION")
[ -n "$version" ] || die "could not read version from VERSION"
site_dest=$("$PY3" -c 'import site; print(site.getsitepackages()[0])')
[ -d "$site_dest" ] || die "Python 3.13 official site-packages not found: $site_dest"
support_dir="$site_dest/cuda_triton_runtime"
printf 'ok  official site-packages: %s\n' "$site_dest"

step "torch compatibility note (not a dependency)"
torch_ver=$("$PY3" - <<'PY' 2>/dev/null || true
try:
    import importlib.metadata as m
    print(m.version("torch"))
except Exception:
    pass
PY
)
if [ -z "$torch_ver" ]; then
  echo "note: torch not installed in this Python; cuda-triton installs standalone"
elif [ "${torch_ver%%.*}" = "2" ] && [ "$(printf '%s' "$torch_ver" | cut -d. -f2)" = "16" ]; then
  echo "ok  torch $torch_ver (2.16.0 series; build hash not pinned)"
else
  echo "note: torch $torch_ver found; this cuda-triton release targets the PyTorch 2.16.0 series"
fi

step "install runtime helpers to $support_dir"
rm -rf "$support_dir"
mkdir -p "$support_dir"
for f in env.sh smoke.py uninstall.sh VERSION; do
  cp "$here/$f" "$support_dir/$f"
done
chmod 755 "$support_dir/env.sh" "$support_dir/uninstall.sh"
chmod 644 "$support_dir/smoke.py" "$support_dir/VERSION"

step "install triton into official site-packages ($site_dest)"
[ -d "$here/triton/triton" ] || die "staged triton tree missing"
site_manifest="$support_dir/installed-site-packages.txt"
: > "$site_manifest"
# Legacy layout from before cuda-triton was packaged: a .pth pointing at the
# project tree.  Leave no stale copy behind that could shadow site-packages.
if [ -e "$site_dest/triton-sm75.pth" ] || [ -L "$site_dest/triton-sm75.pth" ]; then
  rm -f "$site_dest/triton-sm75.pth"
  echo "removed legacy $site_dest/triton-sm75.pth"
fi
# Clean any previously installed triton tree / dist-info (including the old
# build-hash dist-info when re-installing a newer Triton build).
rm -rf "$site_dest/triton"
for old in "$site_dest"/triton-*.dist-info; do
  [ -d "$old" ] || continue
  rm -rf "$old"
done
for entry in "$here"/triton/*; do
  [ -e "$entry" ] || die "staged triton/ is empty"
  name=$(basename "$entry")
  rm -rf "$site_dest/$name"
  ditto "$entry" "$site_dest/$name"
  chown -R root:wheel "$site_dest/$name"
  printf '%s\n' "$site_dest/$name" >> "$site_manifest"
done
chown -R root:wheel "$support_dir"

step "smoke test (Triton kernel + torch.compile when torch is available)"
run_as_user /bin/zsh -lc "source '$support_dir/env.sh' && '$PY3' '$support_dir/smoke.py'" \
  || die "GPU smoke test failed; check the LAPQC71 driver is installed and loaded"

cat <<USAGE

Installed. Quick start:

  source $support_dir/env.sh
  python3.13 -c 'import triton; print(triton.__version__)'

Triton and its dist-info were installed into the official Python 3.13
site-packages tree:
  $site_dest
Helper scripts (env.sh, smoke.py, uninstall.sh, VERSION) are in:
  $support_dir
CUDA libraries, sm_75 cubins and the ptxjit worker are provided by
/Library/SkyOneCode/cuda-sm75 (Hackintosh-cuda-userland package).
To remove: sudo bash $support_dir/uninstall.sh
USAGE