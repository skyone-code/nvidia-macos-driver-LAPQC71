#!/bin/sh
# Regenerate the tiled GEMM, build PTX+cubin, and push the cubin into both
# runtimes. The host-side dylib only changes when the tile shape changes.
#
#   ./build_variant.sh                 # normal kernel
#   DIAG=no_global ./build_variant.sh  # diagnostic variants, see gen_tiled.py
set -eu
cd "$(dirname "$0")"

PTXJIT="$HOME/nvidia-macos/cuda-userland/sdk/bin/ptxjit"
NVJITLINK="$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"

NVK_TILED_DIAG="${DIAG:-}" python3 gen_tiled.py > gemm_tiled.cu
SM=75 ./build_ptx.sh >/dev/null
SM=75 ./build_cubin.sh "$PTXJIT" "$NVJITLINK" gemm.sm_75.cubin gemm.sm_75.ptx >/dev/null
python3 verify_cubin.py --ptx gemm.sm_75.ptx --cubin gemm.sm_75.cubin --sm 75 \
    --entry nvk_cublaslt_gemm_tiled >/dev/null

for RUNTIME in \
    "$HOME/Desktop/MSST-GUI-1.3.0-macOS/.runtime/Hackintosh-cuda-pytorch-v2.8.0-sm75" \
    "$HOME/msst-test/Hackintosh-cuda-pytorch-v2.8.0-sm75"; do
    cp gemm.sm_75.cubin "$RUNTIME/kernels/cublaslt/gemm.sm_75.cubin"
done

echo "built${DIAG:+ (diag=$DIAG)}:" "$(shasum -a 256 gemm.sm_75.cubin | cut -d' ' -f1)"
