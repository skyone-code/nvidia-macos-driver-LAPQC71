#!/bin/bash
# finish_package.sh <pkgroot> --nvencvt <libnvencvt.dylib> --air-dis <nvmtl-air-dis> --nmsmn <NMSMN.kext> <ryzenadj> <sha256>
#                   [--boost <nvmtl-boost>] [--vulkan-loader <loader out dir>] [--ai <Hackintosh-cuda zip>] [--trust <NMTrust.kext>]
#                   [--nvmtl <dir built by tools/nvmtl-smi/build.sh>] [--nmintelfb <NMIntelFB.kext>]
# The package build's last stage, in one fixed order: the video codec library, the Ryzen power parts, the optional boost
# daemon and Vulkan loader, then sums_complete.sh, then check_package.sh. Each staging script refreshes its own SHA256SUMS
# lines; nothing here rewrites the whole list, so a file the base tree carries without a line still fails the check instead
# of being blessed. Stops at the first failure. The tree's install.sh must be this folder's install.sh (a stale installer
# would not run the completeness check).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:?usage: finish_package.sh <pkgroot> --nvencvt <lib> --air-dis <bin> --nmsmn <kext> <ryzenadj> <sha256> [--boost <bin>] [--vulkan-loader <dir>]}
shift
NVENC=; AIRDIS=; NKEXT=; NBIN=; NSHA=; BOOST=; VLOAD=; AIZIP=; TRUST=; NVMTL=; NMINTELFB=
while [ $# -gt 0 ]; do
  case "$1" in
    --nvencvt) NVENC=${2:?}; shift 2;;
    --air-dis) AIRDIS=${2:?}; shift 2;;
    --nmsmn) NKEXT=${2:?}; NBIN=${3:?}; NSHA=${4:?}; shift 4;;
    --boost) BOOST=${2:?}; shift 2;;
    --vulkan-loader) VLOAD=${2:?}; shift 2;;
    --ai) AIZIP=${2:?}; shift 2;;
    --trust) TRUST=${2:?}; shift 2;;
    --nvmtl) NVMTL=${2:?}; shift 2;;
    --nmintelfb) NMINTELFB=${2:?}; shift 2;;
    *) echo "finish_package: unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$NVENC" ] || { echo "finish_package: --nvencvt is required" >&2; exit 2; }
[ -n "$AIRDIS" ] || { echo "finish_package: --air-dis is required" >&2; exit 2; }
[ -n "$NKEXT" ] || { echo "finish_package: --nmsmn is required" >&2; exit 2; }
[ -f "$ROOT/SHA256SUMS" ] || { echo "finish_package: $ROOT has no SHA256SUMS (the base tree is not built)" >&2; exit 1; }
cmp -s "$ROOT/install.sh" "$HERE/install.sh" || { echo "finish_package: $ROOT/install.sh is not package/install.sh" >&2; exit 1; }
bash "$HERE/stage_nvencvt.sh" "$ROOT" "$NVENC"
# the plugin's out-of-process AIR decoder (build/build_air_dis.sh), beside air-runtime in the plugin bundle
AD="Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/nvmtl-air-dis"
lipo -archs "$AIRDIS" | grep -qx x86_64 || { echo "finish_package: $AIRDIS is not x86_64" >&2; exit 1; }
cp "$AIRDIS" "$ROOT/$AD" && chmod 755 "$ROOT/$AD"
codesign -f -s - "$ROOT/$AD" >/dev/null 2>&1 || { echo "finish_package: could not sign nvmtl-air-dis" >&2; exit 1; }
bash "$HERE/sums_refresh.sh" "$ROOT" "$AD"
# The two files above went into a bundle that was sealed before they existed. Seal it again and check the seal, then
# refresh the lines of the seal's own files and of files that already had a line (signing rewrites a Mach-O's signature);
# a file with no line stays without one, so the completeness check below still refuses it.
B="Library/GPUBundles/NVMTLDriver.bundle"
if [ -f "$ROOT/$B/Contents/MacOS/NVMTLDriver" ]; then
  codesign --force -s - --deep "$ROOT/$B" >/dev/null 2>&1 || { echo "finish_package: could not seal $B" >&2; exit 1; }
  codesign --verify --deep --strict "$ROOT/$B" >/dev/null 2>&1 || { echo "finish_package: the seal of $B does not verify" >&2; exit 1; }
  listed=$(sed -E 's/^[0-9a-f]{64} [ *](\.\/)?//' "$ROOT/SHA256SUMS")
  while IFS= read -r f; do
    case "$f" in "$B/Contents/_CodeSignature/"*) bash "$HERE/sums_refresh.sh" "$ROOT" "$f";;
      *) ! printf '%s\n' "$listed" | grep -qxF "$f" || bash "$HERE/sums_refresh.sh" "$ROOT" "$f";; esac
  done < <(cd "$ROOT" && find "$B" -type f | LC_ALL=C sort)
fi
bash "$HERE/stage_nmsmn.sh" "$NKEXT" "$NBIN" "$NSHA" "$ROOT"
# NMIntelFB is the LAPQC71 hybrid panel driver; a release build puts it beside NMSMN in <out>/kexts/nmintel.
if [ -z "$NMINTELFB" ]; then
  guess="$(dirname "$NKEXT")/../nmintel/NMIntelFB.kext"
  [ ! -d "$guess" ] || NMINTELFB=$guess
fi
if [ -n "$NMINTELFB" ]; then bash "$HERE/stage_nmintelfb.sh" "$ROOT" "$NMINTELFB"
else echo "finish_package: NOTE no NMIntelFB.kext given or found beside NMSMN: this package will not carry the LAPQC71 panel driver"; fi
[ -z "$BOOST" ] || bash "$HERE/stage_boost.sh" "$ROOT" "$BOOST"
[ -z "$VLOAD" ] || bash "$HERE/stage_vulkan_loader.sh" "$ROOT" "$VLOAD"
[ -z "$AIZIP" ] || bash "$HERE/stage_ai.sh" "$ROOT" "$AIZIP"
# NMTrust (code signing on): build_release_inputs.sh builds it beside NMSMN (<out>/kexts/nmtrust), so a release build that
# passes --nmsmn from there carries it without naming it. A build without it still installs and works: its setup keeps
# the 3.2 settings and never offers code signing on.
if [ -z "$TRUST" ]; then
  guess="$(dirname "$(dirname "$NKEXT")")/nmtrust/NMTrust.kext"
  [ ! -f "$guess/Contents/MacOS/NMTrust" ] || TRUST=$guess
fi
if [ -n "$TRUST" ]; then bash "$HERE/stage_nmtrust.sh" "$ROOT" "$TRUST"
else echo "finish_package: NOTE no NMTrust.kext given or found beside NMSMN: this package cannot offer code signing on"; fi
# build_release_inputs.sh builds the telemetry suite into <out>/nvmtl; accept --nvmtl or find it beside
# the kexts directory (<out>/nvmtl from <out>/kexts/nmsmn/NMSMN.kext).
if [ -z "$NVMTL" ]; then
  guess="$(dirname "$(dirname "$(dirname "$NKEXT")")")/nvmtl"
  [ ! -x "$guess/nvmtl-smi" ] || NVMTL=$guess
fi
if [ -n "$NVMTL" ]; then bash "$HERE/stage_nvmtl.sh" "$ROOT" "$NVMTL"
else echo "finish_package: NOTE no nvmtl build directory given or found: this package will not carry nvmtl-smi/nvidia-smi/libnvidia-ml"; fi
cp "$HERE/sums_complete.sh" "$ROOT/sums_complete.sh"
bash "$HERE/sums_refresh.sh" "$ROOT" sums_complete.sh
bash "$HERE/check_package.sh" "$ROOT"
