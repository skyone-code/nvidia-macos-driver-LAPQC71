#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { cudnnStatus_t _s = (x); if (_s != CUDNN_STATUS_SUCCESS) { \
  fprintf(stderr, "cudnn fail %d line %d\n", (int)_s, __LINE__); exit(2); } } while (0)
#define CU(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
  fprintf(stderr, "cuda fail %s line %d\n", cudaGetErrorString(_e), __LINE__); exit(2); } } while (0)

static void bench(cudnnHandle_t h, const char *label, cudnnDataType_t type,
                  int n, int c, int ih, int iw, int k, int fh, int fw,
                  int sh, int sw, int ph, int pw, int g, int iters) {
  int oh = (ih + 2 * ph - (fh - 1) - 1) / sh + 1;
  int ow = (iw + 2 * pw - (fw - 1) - 1) / sw + 1;
  int cpg = c / g;
  size_t es = type == CUDNN_DATA_FLOAT ? 4 : 2;
  size_t xn = (size_t)n * c * ih * iw, yn = (size_t)n * k * oh * ow;
  size_t wn = (size_t)k * cpg * fh * fw;
  void *x, *dy, *dw;
  CU(cudaMalloc(&x, xn * es)); CU(cudaMemset(x, 1, xn * es));
  CU(cudaMalloc(&dy, yn * es)); CU(cudaMemset(dy, 1, yn * es));
  CU(cudaMalloc(&dw, wn * es)); CU(cudaMemset(dw, 0, wn * es));
  cudnnTensorDescriptor_t xd, yd; cudnnFilterDescriptor_t wd;
  cudnnConvolutionDescriptor_t conv;
  CK(cudnnCreateTensorDescriptor(&xd)); CK(cudnnCreateTensorDescriptor(&yd));
  CK(cudnnCreateFilterDescriptor(&wd)); CK(cudnnCreateConvolutionDescriptor(&conv));
  CK(cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NCHW, type, n, c, ih, iw));
  CK(cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NCHW, type, n, k, oh, ow));
  CK(cudnnSetFilter4dDescriptor(wd, type, CUDNN_TENSOR_NCHW, k, cpg, fh, fw));
  CK(cudnnSetConvolution2dDescriptor(conv, ph, pw, sh, sw, 1, 1,
                                     CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CK(cudnnSetConvolutionGroupCount(conv, g));
  float a = 1.0f, b = 0.0f;
  for (int i = 0; i < 3; ++i)
    CK(cudnnConvolutionBackwardFilter(h, &a, xd, x, yd, dy, conv,
                                      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, NULL, 0,
                                      &b, wd, dw));
  CU(cudaDeviceSynchronize());
  cudaEvent_t s, e; CU(cudaEventCreate(&s)); CU(cudaEventCreate(&e));
  CU(cudaEventRecord(s, NULL));
  for (int i = 0; i < iters; ++i)
    CK(cudnnConvolutionBackwardFilter(h, &a, xd, x, yd, dy, conv,
                                      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, NULL, 0,
                                      &b, wd, dw));
  CU(cudaEventRecord(e, NULL)); CU(cudaEventSynchronize(e));
  float ms = 0; CU(cudaEventElapsedTime(&ms, s, e));
  printf("%s: %.3f ms/iter (%d iters)\n", label, ms / iters, iters);
  cudaEventDestroy(s); cudaEventDestroy(e);
  cudnnDestroyTensorDescriptor(xd); cudnnDestroyTensorDescriptor(yd);
  cudnnDestroyFilterDescriptor(wd); cudnnDestroyConvolutionDescriptor(conv);
  cudaFree(x); cudaFree(dy); cudaFree(dw);
}

int main(void) {
  cudnnHandle_t h; CK(cudnnCreate(&h));
  bench(h, "f16 dw 2d 8x64x224x224 k3 g1", CUDNN_DATA_HALF, 8, 64, 224, 224, 64, 3, 3, 1, 1, 1, 1, 1, 20);
  bench(h, "f16 dw 2d depthwise 1x64x224x224 k3 g64", CUDNN_DATA_HALF, 1, 64, 224, 224, 64, 3, 3, 1, 1, 1, 1, 64, 20);
  bench(h, "f16 dw 1d 8x512x200 k7 g1", CUDNN_DATA_HALF, 8, 512, 1, 200, 512, 1, 7, 1, 1, 0, 3, 1, 20);
  bench(h, "f32 dw 2d 2x64x56x56 k3 g1", CUDNN_DATA_FLOAT, 2, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, 1, 20);
  CK(cudnnDestroy(h));
  return 0;
}
