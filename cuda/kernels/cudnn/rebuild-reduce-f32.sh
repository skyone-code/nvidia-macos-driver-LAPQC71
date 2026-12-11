#!/bin/sh
set -eu

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
CLANG=${CLANG:-}
LLC=${LLC:-}
NVK_TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
if [ -z "$CLANG" ]; then
    for c in "$NVK_TOOLCHAIN/clang" "/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19/bin/clang-19"; do
        [ -x "$c" ] && { CLANG=$c; break; }
    done
fi
if [ -z "$LLC" ]; then
    for c in "$NVK_TOOLCHAIN/llc" "$HOME/nvidia-macos/cuda-userland/sdk/bin/llc-shim"; do
        [ -x "$c" ] && { LLC=$c; break; }
    done
fi
[ -n "$CLANG" ] || CLANG=clang
[ -n "$LLC" ] || LLC=llc
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/reduce_f32$PTXSUF.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/reduce_f32.sm_$SM.cubin"}
EXPECTED_PTX_SHA256=6042dd5172f57807c130e3164cf97d7774bd2fce25809b855d69940f57a95328
EXPECTED_CUBIN_SHA256=ffa97a60de0d78d8927b168c2181d1cd5e5b9134dda778f49f54402e93395803

if [ ! -x "$PTXJIT" ]; then
    echo "missing PTXJIT helper: $PTXJIT" >&2
    exit 1
fi
if [ ! -f "$NVJITLINK" ]; then
    echo "missing NVJITLINK library: $NVJITLINK" >&2
    exit 1
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-reduce.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/reduce_f32.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 \
    "$TEMP_DIR/device.ll" -o "$PTX_OUTPUT"

grep -Fqx ".target sm_$SM" "$PTX_OUTPUT"
grep -Eq "^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_reduce_f32_v3" \
    "$PTX_OUTPUT"
grep -Eq '\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+\.b8[[:space:]]+[^[:space:]]+\[160\]' \
    "$PTX_OUTPUT"
if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
    "$PTX_OUTPUT"; then
    echo "reduction PTX unexpectedly contains calls or external symbols" >&2
    exit 1
fi

"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$PTX_OUTPUT" "$CUBIN_OUTPUT"

MAGIC=$(od -An -N6 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')
MACHINE=$(od -An -j18 -N2 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')
ABI_VERSION=$(od -An -j8 -N1 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')
SM_FLAG=$(od -An -j48 -N1 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')
[ "$MAGIC" = "7f454c460201" ] || { echo "output is not a little-endian ELF64 cubin" >&2; exit 1; }
[ "$MACHINE" = "be00" ] || { echo "ELF machine is not NVIDIA CUDA" >&2; exit 1; }
[ "$ABI_VERSION" = "07" ] || { echo "ELF ABI version is 0x$ABI_VERSION, expected ABI 7" >&2; exit 1; }
[ "$SM_FLAG" = "$SM_HEX" ] || { echo "ELF physical SM flag is 0x$SM_FLAG, expected 0x$SM_HEX for sm_$SM" >&2; exit 1; }

PTX_SHA256=$(shasum -a 256 "$PTX_OUTPUT" | awk '{print $1}')
CUBIN_SHA256=$(shasum -a 256 "$CUBIN_OUTPUT" | awk '{print $1}')
[ "$PTX_SHA256" = "$EXPECTED_PTX_SHA256" ] || {
    echo "PTX hash differs from the checked-in fixture: $PTX_SHA256" >&2
    exit 1
}
[ "$CUBIN_SHA256" = "$EXPECTED_CUBIN_SHA256" ] || {
    echo "sm_$SM cubin hash differs from the checked-in fixture: $CUBIN_SHA256" >&2
    exit 1
}
printf 'PTX SHA-256: %s\n' "$PTX_SHA256"
printf 'sm_$SM cubin SHA-256: %s\n' "$CUBIN_SHA256"
