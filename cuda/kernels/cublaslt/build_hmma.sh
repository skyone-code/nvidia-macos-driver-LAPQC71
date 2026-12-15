#!/bin/sh
# 生成 HMMA 内核 → PTX → cubin → 校验 → 部署到两份 runtime。
# 用法：HMMA_PREFETCH=0 ./build_hmma.sh
set -eu
cd "$(dirname "$0")"
PTXJIT="$HOME/nvidia-macos/cuda-userland/sdk/bin/ptxjit"
NVJITLINK="$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
python3 gen_hmma.py
SM=75 ./build_ptx.sh >/dev/null
SM=75 ./build_cubin.sh "$PTXJIT" "$NVJITLINK" gemm.sm_75.cubin gemm.sm_75.ptx >/dev/null
python3 verify_cubin.py --ptx gemm.sm_75.ptx --cubin gemm.sm_75.cubin --sm 75 \
    --entry nvk_cublaslt_gemm_hmma >/dev/null
for RUNTIME in \
    "$HOME/Desktop/MSST-GUI-1.3.0-macOS/.runtime/Hackintosh-cuda-pytorch-v2.8.0-sm75" \
    "$HOME/msst-test/Hackintosh-cuda-pytorch-v2.8.0-sm75"; do
    cp gemm.sm_75.cubin "$RUNTIME/kernels/cublaslt/gemm.sm_75.cubin"
done
echo "hmma cubin:" "$(shasum -a 256 gemm.sm_75.cubin | cut -d' ' -f1)"
