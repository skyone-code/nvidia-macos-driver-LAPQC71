#!/bin/sh
# 第三方库探测通用构建：clang(device-only) -> llc -> ptxjit，产出 sm_75 cubin
# 用法: ./build_probe.sh [源文件.cu] [输出前缀]   默认 cub_probe
set -u
SD=/Users/skyone/nvidia-macos/cuda-userland/deps/nvidia
SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CLANG=${CLANG:-/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19/bin/clang}
LLC=${LLC:-/Users/skyone/nvidia-macos/cuda-userland/sdk/bin/llc-shim}
PTXJIT=${PTXJIT:-/Users/skyone/nvidia-macos/cuda-userland/sdk/bin/ptxjit}
NJL=${NJL:-$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12}
SM=${SM:-75}
SRC=${1:-$SCRIPT_DIR/cub_probe.cu}
BASE=${2:-$(basename "$SRC" .cu)}
OUT=${OUT:-$SCRIPT_DIR/.build}
mkdir -p "$OUT"

INC="-I$SCRIPT_DIR"
INC="$INC -I/Users/skyone/nvidia-macos/driver-repo/cuda/include"  # 本项目的 cuda_runtime.h / cuda_runtime_api.h 子集
INC="$INC -I/Users/skyone/nvidia-macos/pytorch-probe/include-shim"
INC="$INC -I$SD/cuda_cccl/include"     # cub + thrust + libcu++(cuda/std)
INC="$INC -I$SD/curand/include"        # curand_kernel.h 等（纹理类型已在项目 cuda_runtime_api.h 内）
INC="$INC -I$SD/cutlass/include"

echo "== [$BASE] clang -> ll" >&2
perl -e 'alarm 300; exec @ARGV' "$CLANG" -x cuda --cuda-device-only \
    --cuda-gpu-arch=sm_$SM -nocudainc --cuda-path=$SD/cuda_nvcc \
    '-D__global__=__attribute__((global))' \
    '-D__shared__=__attribute__((shared))' \
    '-D__device__=__attribute__((device))' \
    '-D__constant__=__attribute__((constant))' \
    '-D__forceinline__=inline __attribute__((always_inline))' \
    '-D__host__=__attribute__((host))' \
    '-DCUDA_VERSION=12020' '-D__CUDACC__=1' '-DNVK_HAVE_LIBDEVICE=1' '-DNVK_CCCL_NEEDS_PRINTF=1' \
    -include /Users/skyone/nvidia-macos/pytorch-probe/include-shim/nvk_cuda_inject.h \
    -std=c++17 -nostdinc++ -isystem "$(xcrun --show-sdk-path)/usr/include/c++/v1" -isystem "$(xcrun --show-sdk-path)/usr/include" \
    -Xclang -target-feature -Xclang +ptx60 -Xclang -fcuda-allow-variadic-functions \
    $INC -O2 -ffp-contract=off -S -emit-llvm "$SRC" -o "$OUT/$BASE.ll" || { echo "clang FAIL"; exit 1; }

echo "== [$BASE] llc -> ptx" >&2
perl -e 'alarm 300; exec @ARGV' "$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx71 -O=2 \
    "$OUT/$BASE.ll" -o "$OUT/$BASE.ptx" || { echo "llc FAIL"; exit 1; }

echo "== [$BASE] ptxjit -> cubin" >&2
perl -e 'alarm 300; exec @ARGV' "$PTXJIT" --arch=sm_$SM "$NJL" "$OUT/$BASE.ptx" "$OUT/$BASE.sm_$SM.cubin" \
    || { echo "ptxjit FAIL"; exit 1; }

SM_FLAG=$(od -An -j48 -N1 -tx1 "$OUT/$BASE.sm_$SM.cubin" | tr -d ' \n')
printf "%-16s ptx=%-9s cubin=%-9s SMFLAG=0x%s (期望 0x4b)\n" "$BASE" \
    "$(stat -f%z "$OUT/$BASE.ptx")B" "$(stat -f%z "$OUT/$BASE.sm_$SM.cubin")B" "$SM_FLAG"
grep -c '^[[:space:]]*\.visible[[:space:]]*\.entry' "$OUT/$BASE.ptx" | xargs echo "  入口数:"
