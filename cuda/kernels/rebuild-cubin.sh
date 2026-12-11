#!/bin/sh
# 通用内核构建器：.cu -> PTX -> cubin，架构由 SM 环境变量决定。
#
# 存在的理由：仓库里 cublas/cublaslt/cufft/curand/cusparse/macuda 各自带着
# 一套 build_*.sh，每套都把 sm_86 写死在 clang/llc/ptxjit 和输出文件名里。
# 换架构时改不过来，漏一处就是运行期 CUDA_ERROR_NO_BINARY_FOR_GPU。
#
# 用法：
#   SM=75 ./rebuild-cubin.sh ./spmv.cu
#   SM=75 ./rebuild-cubin.sh ./spmv.cu -I .
#   SM=75 VERIFY_ENTRY=nvk_cusparse_spmv VERIFY_PARAM=120 ./rebuild-cubin.sh ./spmv.cu
#
# 输出：<source 同目录>/<base>.sm_<SM>.ptx 与 .cubin
#
# 环境变量：
#   SM            目标架构（必给，默认取 KERNEL_SM，再缺省 86）
#   CLANG / LLC   LLVM 工具；缺省用 GeekAudio CUDA-LLVM-Toolchain
#   PTXJIT        SDK 的 ptxjit
#   NVJITLINK     libnvJitLink.so.12
#   VERIFY_ENTRY  可选，交给 cublaslt/verify_cubin.py 校验入口参数大小
#   VERIFY_PARAM  与 VERIFY_ENTRY 搭配的参数字节数
set -eu

if [ "$#" -lt 1 ]; then
  echo "usage: SM=<arch> $0 <source.cu> [extra clang arguments...]" >&2
  exit 64
fi

src=$1
shift

test -f "$src" || { echo "no such source: $src" >&2; exit 66; }

KERNELS_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$KERNELS_DIR/../.." && pwd -P)
SRC_DIR=$(CDPATH='' cd -- "$(dirname -- "$src")" && pwd -P)
base=$(basename "$src" .cu)

TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
# 只有调用方显式给了 CLANG/LLC 才往下传，否则交给 compile-cu-ptx.sh 自己找。
if [ -z "${CLANG:-}" ] && [ -x "$TOOLCHAIN/clang" ]; then CLANG="$TOOLCHAIN/clang"; fi
if [ -z "${LLC:-}" ] && [ -x "$TOOLCHAIN/llc" ]; then LLC="$TOOLCHAIN/llc"; fi

# ptxjit：优先 cuda/build（make 产物），再退 sdk/bin 与 build-sm75 里的预编副本。
if [ -z "${PTXJIT:-}" ]; then
  for candidate in "$REPO_ROOT/cuda/build/ptxjit" \
                   "$HOME/nvidia-macos/cuda-userland/sdk/bin/ptxjit" \
                   "$REPO_ROOT/build-sm75/ptxjit"; do
    [ -x "$candidate" ] && { PTXJIT=$candidate; break; }
  done
  PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
fi

# nvJitLink 没有 macOS 构建，用 Linux .so 走 ptxjit 的 ELF 加载器。
if [ -z "${NVJITLINK:-}" ]; then
  if [ -n "${NVK_CUDA_NVJITLINK:-}" ]; then
    NVJITLINK=$NVK_CUDA_NVJITLINK
  else
    NVJITLINK="$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
  fi
fi

SM=${SM:-${KERNEL_SM:-86}}

for tool in ${CLANG:+"$CLANG"} ${LLC:+"$LLC"} "$PTXJIT"; do
  test -x "$tool" || { echo "missing executable: $tool" >&2; exit 1; }
done
test -f "$NVJITLINK" || { echo "missing nvJitLink library: $NVJITLINK" >&2; exit 1; }

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-kernel-${base}.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

env SM="$SM" ${CLANG:+CLANG="$CLANG"} ${LLC:+LLC="$LLC"} \
  "$KERNELS_DIR/compile-cu-ptx.sh" "$src" "$TEMP_DIR/$base.ptx" -I "$SRC_DIR" "$@" >/dev/null

# 设备端代码不允许外部调用、线程局部存储或栈指针泄漏——这些在 JIT 后
# 会在加载期失败，晚发现不如早发现。
if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))|\.local|%SP' \
    "$TEMP_DIR/$base.ptx"; then
  echo "$base PTX unexpectedly has external calls or thread-local memory" >&2
  grep -En '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))|\.local|%SP' \
    "$TEMP_DIR/$base.ptx" | head -5 >&2
  exit 1
fi

"$PTXJIT" --arch=sm_"$SM" "$NVJITLINK" "$TEMP_DIR/$base.ptx" "$TEMP_DIR/$base.sm_$SM.cubin"

# ELF 头校验：魔数、machine、物理 SM 字节（offset 48，等于 SM 的十六进制）
magic=$(od -An -N6 -tx1 "$TEMP_DIR/$base.sm_$SM.cubin" | tr -d ' \n')
machine=$(od -An -j18 -N2 -tx1 "$TEMP_DIR/$base.sm_$SM.cubin" | tr -d ' \n')
sm_flag=$(od -An -j48 -N1 -tx1 "$TEMP_DIR/$base.sm_$SM.cubin" | tr -d ' \n')
expected=$(printf '%02x' "$SM")
[ "$magic" = "7f454c460201" ] || { echo "$base: not a little-endian ELF64 cubin" >&2; exit 1; }
[ "$machine" = "be00" ] || { echo "$base: not an NVIDIA CUDA cubin" >&2; exit 1; }
[ "$sm_flag" = "$expected" ] || {
  echo "$base: ELF physical SM is 0x$sm_flag, expected 0x$expected (sm_$SM)" >&2
  exit 1
}

if [ -n "${VERIFY_ENTRY:-}" ]; then
  python3 "$KERNELS_DIR/cublaslt/verify_cubin.py" --entry "$VERIFY_ENTRY" \
    ${VERIFY_PARAM:+--parameter-size "$VERIFY_PARAM"} --sm "$SM" \
    --ptx "$TEMP_DIR/$base.ptx" --cubin "$TEMP_DIR/$base.sm_$SM.cubin"
fi

cp "$TEMP_DIR/$base.ptx"          "$SRC_DIR/$base.sm_$SM.ptx"
cp "$TEMP_DIR/$base.sm_$SM.cubin" "$SRC_DIR/$base.sm_$SM.cubin"

printf '%-28s sm_%-3s ptx=%sB cubin=%sB sm=0x%s\n' "$base" "$SM" \
  "$(stat -f%z "$SRC_DIR/$base.sm_$SM.ptx")" \
  "$(stat -f%z "$SRC_DIR/$base.sm_$SM.cubin")" "$sm_flag"
