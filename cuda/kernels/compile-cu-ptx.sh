#!/bin/sh
# 把一个 .cu 编译成指定 SM 的 PTX。
#
# 这个脚本是 kernels/ 下所有内核的编译入口。SM 只能通过环境变量给，
# 不允许在脚本里写死——历史上 60 多个 build_*.sh 各自写死 sm_86，
# 换一张卡就得逐个改，漏一个就是运行期 "no kernel image"。
#
# 用法：
#   SM=75 ./compile-cu-ptx.sh source.cu output.ptx [-I dir ...]
#   NVPTX_ISA=71 SM=75 ...        # 显式指定 PTX ISA
set -eu

if [ "$#" -lt 2 ]; then
  echo "Usage: SM=<arch> $0 <source.cu> <output.ptx> [extra clang arguments...]" >&2
  exit 64
fi

source=$1
output=$2
shift 2

if [ ! -f "$source" ]; then
  echo "CUDA source not found: $source" >&2
  exit 66
fi

SM=${SM:-86}
case "$SM" in
  ''|*[!0-9]*)
    echo "SM must be a bare architecture number such as 75 or 86 (got '$SM')" >&2
    exit 64
    ;;
esac

# SM75 的 PTX ISA 上限是 7.1；sm_80 及以上才允许 7.2/8.x。
if [ -z "${NVPTX_ISA:-}" ]; then
  case "$SM" in
    75) NVPTX_ISA=71 ;;
    *)  NVPTX_ISA=70 ;;
  esac
fi

CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
if [ "$CLANG" = clang ]; then
  # 本机的 NVPTX 能力在 llvm19 工具链里；系统 /usr/bin/clang 没有 NVPTX。
  for candidate in \
    "/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19/bin/clang-19" \
    "$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin/clang"; do
    [ -x "$candidate" ] && { CLANG=$candidate; break; }
  done
fi
if [ "$LLC" = llc ]; then
  for candidate in \
    "$HOME/nvidia-macos/cuda-userland/sdk/bin/llc-shim" \
    "$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin/llc"; do
    [ -x "$candidate" ] && { LLC=$candidate; break; }
  done
fi
if ! command -v "$CLANG" >/dev/null 2>&1; then
  echo "Clang not found; set CLANG to an LLVM clang executable" >&2
  exit 127
fi
if ! command -v "$LLC" >/dev/null 2>&1; then
  echo "llc not found; set LLC to an LLVM llc executable with NVPTX support" >&2
  exit 127
fi

tmp_root=${TMPDIR:-/tmp}
work_dir=$(mktemp -d "${tmp_root%/}/cuda-sm${SM}.XXXXXX")
trap 'rm -rf "$work_dir"' EXIT HUP INT TERM
mkdir -p "$(dirname "$output")"

echo "Compiling CUDA device source for sm_$SM to LLVM IR: $source"

# This small-header path uses Clang's CUDA builtins. It does not provide CUDA
# runtime headers, libdevice, host compilation, ptxas, or cubin generation.
"$CLANG" \
  --cuda-device-only \
  --cuda-gpu-arch=sm_"$SM" \
  -nocudainc \
  -nocudalib \
  '-D__global__=__attribute__((global))' \
  '-D__device__=__attribute__((device))' \
  '-D__forceinline__=inline' \
  -include __clang_cuda_builtin_vars.h \
  "$@" \
  -O2 \
  -S \
  -emit-llvm \
  "$source" \
  -o "$work_dir/device.ll"

echo "Lowering LLVM IR to NVPTX sm_$SM: $output"
"$LLC" \
  -march=nvptx64 \
  -mcpu=sm_"$SM" \
  -mattr="+ptx${NVPTX_ISA}" \
  -O=2 \
  -o "$output" \
  "$work_dir/device.ll"

if ! grep -Fqx ".target sm_$SM" "$output"; then
  echo "Generated PTX does not target sm_$SM: $output" >&2
  exit 1
fi
if ! grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+' "$output"; then
  echo "Generated PTX has no visible kernel entry: $output" >&2
  exit 1
fi

echo "PTX generated successfully: $output"
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$output"
elif command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$output"
fi
