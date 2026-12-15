#!/bin/sh
# 重生成 bat64 内核并重建 cubin。用法：./rebuild_bat64.sh [TR] [THREADS]
# TR=8 THREADS=128（8x4 每线程，4 warps）；TR=4 THREADS=256（4x4，8 warps）。
set -e
cd "$(dirname "$0")"
TR=${1:-8}
TH=${2:-128}
cp tinyblas_gemm_f32.cu.bak-prebat64 tinyblas_gemm_f32.cu
BAT64_TR=$TR BAT64_T=$TH python3 gen_bat64.py tinyblas_gemm_bat64.inc
cat tinyblas_gemm_bat64.inc >> tinyblas_gemm_f32.cu
echo "bat64: TR=$TR threads=$TH"