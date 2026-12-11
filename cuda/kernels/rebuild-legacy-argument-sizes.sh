#!/usr/bin/env bash
set -euo pipefail

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")

usage() {
    cat <<'EOF'
Usage: rebuild-legacy-argument-sizes.sh [output-directory]

Rebuild the legacy parameter-size test cubin and NVIDIA fatbin from the
checked-in PTX using nvJitLink and nvFatbin.

Required environment:
  NVJITLINK       path to compatible libnvJitLink.so.12
  NVFATBIN        path to NVIDIA libnvfatbin.so.12

Optional environment:
  PTXJIT           path to the SDK PTX-to-cubin helper
  MAKE_NVFATBIN    path to the SDK cubin-to-fatbin helper
EOF
}

if (($# > 1)); then
    usage >&2
    exit 64
fi
if (($# == 1)) && [[ $1 == -h || $1 == --help ]]; then
    usage
    exit 0
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd -P)
OUT_DIR=${1:-$SCRIPT_DIR}
[[ $OUT_DIR == /* ]] || OUT_DIR="$PWD/$OUT_DIR"
mkdir -p -- "$OUT_DIR"
OUT_DIR=$(cd -- "$OUT_DIR" && pwd -P)

PTXJIT=${PTXJIT:-$REPO_ROOT/cuda/build/ptxjit}
MAKE_NVFATBIN=${MAKE_NVFATBIN:-$REPO_ROOT/cuda/build/make_nvfatbin}
[[ -x $PTXJIT ]] || { echo "missing PTXJIT helper: $PTXJIT" >&2; exit 1; }
[[ -x $MAKE_NVFATBIN ]] || { echo "missing MAKE_NVFATBIN helper: $MAKE_NVFATBIN" >&2; exit 1; }
[[ -f ${NVJITLINK:-} ]] || { echo 'set NVJITLINK to compatible libnvJitLink.so.12' >&2; exit 1; }
[[ -f ${NVFATBIN:-} ]] || { echo 'set NVFATBIN to NVIDIA libnvfatbin.so.12' >&2; exit 1; }

cubin="$OUT_DIR/legacy_argument_sizes.sm_$SM.cubin"
fatbin="$OUT_DIR/legacy_argument_sizes.sm_$SM.nvfatbin"

# 这个内核是手写 PTX（只用了最基础的 ld/st/mov，无版本特性）。仓库里的是
# sm_86/.version 8.7 参照件；其他 SM 用时重写版本头，JIT 到目标架构。
ptx_input="$SCRIPT_DIR/legacy_argument_sizes.ptx"
if [ "$SM" != 86 ]; then
    ptx_input="$OUT_DIR/legacy_argument_sizes.sm_$SM.ptx"
    sed -e 's/^\.version [0-9.][0-9.]*/.version 7.1/' \
        -e 's/^\.target sm_[0-9][0-9]*/.target sm_'"$SM"'/' \
        "$SCRIPT_DIR/legacy_argument_sizes.ptx" > "$ptx_input"
fi
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$ptx_input" "$cubin"
"$MAKE_NVFATBIN" "$NVFATBIN" "$cubin" "$fatbin" legacy_argument_sizes
shasum -a 256 "$cubin" "$fatbin"
