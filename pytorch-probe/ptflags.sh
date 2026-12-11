#!/bin/bash
# PyTorch 设备端编译可行性测试：统一的编译参数（v2，含 CUB / cuRAND / CUTLASS）
#
# 依赖的临时树（重启会清空，重建方法见本目录 README）：
#   PT      = /tmp/pt/pytorch-2.2.2          源码包（GitHub v2.2.2 tarball）
#   PTWHEEL = $NM/pytorch-probe/torch-root   官方 wheel 解出的 torch/include（已固化，含 Scalar 补丁）
# 固化的第三方头（重启不丢）：
#   $NM/cuda-userland/deps/nvidia/{cuda_cccl,curand,cutlass,cuda_nvcc}
NM=$HOME/nvidia-macos
PT=${PT:-/tmp/pt/pytorch-2.2.2}
PTWHEEL=${PTWHEEL:-$NM/pytorch-probe/torch-root}

CLANG=${CLANG:-/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19/bin/clang}
SDK=$(xcrun --show-sdk-path)
SD=$NM/cuda-userland/deps/nvidia
SHIM=$NM/pytorch-probe/include-shim

PT_DEFS=(
  '-D__global__=__attribute__((global))'
  '-D__shared__=__attribute__((shared))'
  '-D__device__=__attribute__((device))'
  '-D__constant__=__attribute__((constant))'
  '-D__forceinline__=inline __attribute__((always_inline))'
  '-D__host__=__attribute__((host))'
  '-D__CUDACC__=1'
  '-DCUDA_VERSION=12020'
  '-DNVK_HAVE_LIBDEVICE=1'
  '-DNVK_CCCL_NEEDS_PRINTF=1'
  # PyTorch 官方构建在 CMake 里定这两个宏（CUB 1.13.1+ 的包装命名空间机制）。
  # 缺了它，ATen/cuda/cub.cuh 会走已废弃的 CUB_NS_PREFIX 老路径，与 CCCL 2.2 冲突
  # （表现为 at_cuda_detail::cub::Debug 不存在）。
  # clang 19 定义了 __cpp_pack_indexing 但依赖包索引仍有 bug（libcu++ 的
  # type_list 里 `_Ts...[_Ip]` 报 invalid index），退回老实现。
  '-U__cpp_pack_indexing'
  '-DCUB_WRAPPED_NAMESPACE=at_cuda_detail'
  '-DC10_CUDA_NO_CMAKE_CONFIGURE_FILE'
)

# 注入 clang 自带的 device 数学补丁 + 本项目 shim，替代 CUDA SDK 的 runtime wrapper
PT_INJECT=(
  -include "$SHIM/nvk_cuda_inject.h"
)

PT_INC=(
  -I"$SHIM"                              # vector_types / cuda_fp16 / cuda_bf16 / cuda_fp8 / thrust 补齐
  -I"$SD/curand/include"                 # 官方 curand.h / curand_kernel.h（必须早于下面的 ABI 子集，
                                         # 否则 curandStatus/curandRngType 会被两处各定义一次）
  -I"$NM/driver-repo/cuda/include"       # 本项目的 cuda_runtime.h / cuda_runtime_api.h（含纹理类型）
  -I"$SD/cuda_cccl/include"              # CUB + libcu++(cuda/std)
  -I"$SD/cutlass/include"                # CUTLASS 3.4.1（本地补丁：set_slice3x3 拼写）
  -I"$PTWHEEL/torch/include"             # 代码生成/CMake 生成的头（必须先于源码树）
  -I"$PT/aten/src"
  -I"$PT"
  -I"$PT/c10"
)

# libdevice：--cuda-path 指向 cuda_nvcc 解包树即可让 clang 内联
# nvvm/libdevice/libdevice.10.bc（精确 sqrt/log/exp/isnan），无需 -nocudalib。
PT_LIBDEVICE=( --cuda-path="$SD/cuda_nvcc" )

pt_build() { # $1=源文件 $2=输出 .ll
  perl -e 'alarm 300; exec @ARGV' $CLANG \
    -x cuda --cuda-device-only --cuda-gpu-arch=sm_75 -nocudainc \
    "${PT_LIBDEVICE[@]}" \
    -Xclang -target-feature -Xclang +ptx60 \
    -Xclang -fcuda-allow-variadic-functions \
    "${PT_DEFS[@]}" "${PT_INJECT[@]}" \
    -std=c++17 -include __clang_cuda_builtin_vars.h \
    -nostdinc++ -isystem "$SDK/usr/include/c++/v1" -isystem "$SDK/usr/include" \
    "${PT_INC[@]}" \
    -O2 -ffp-contract=off -S -emit-llvm "$1" -o "$2"
}
