#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct FwdCtx {
  cudnnTensorDescriptor_t xd, yd;
  cudnnFilterDescriptor_t wd;
  cudnnConvolutionDescriptor_t conv;
  void *x, *w, *y;
  float alpha, beta;
} FwdCtx;

typedef struct DxCtx {
  cudnnTensorDescriptor_t dyd, dxd;
  cudnnFilterDescriptor_t wd;
  cudnnConvolutionDescriptor_t conv;
  void *dy, *w, *dx;
  float alpha, beta;
} DxCtx;

static cudnnStatus_t fwd_launch(cudnnHandle_t handle, void *arg) {
  FwdCtx *c = (FwdCtx *)arg;
  return cudnnConvolutionForward(handle, &c->alpha, c->xd, c->x, c->wd, c->w,
                                 c->conv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
                                 NULL, 0, &c->beta, c->yd, c->y);
}

static cudnnStatus_t dx_launch(cudnnHandle_t handle, void *arg) {
  DxCtx *c = (DxCtx *)arg;
  return cudnnConvolutionBackwardData(handle, &c->alpha, c->wd, c->w, c->dyd,
                                      c->dy, c->conv,
                                      CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, NULL,
                                      0, &c->beta, c->dxd, c->dx);
}

static int out_dim(int in, int pad, int f, int d, int s) {
  return (in + 2 * pad - d * (f - 1) - 1) / s + 1;
}

static float bench_loop(cudnnHandle_t handle,
                        cudnnStatus_t (*fn)(cudnnHandle_t, void *), void *ctx) {
  cudaEvent_t start = NULL, stop = NULL;
  float single = 0.0f, total = 0.0f;
  int iters = 10;
  if (fn(handle, ctx) != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "bench launch failed\n");
    return -1.0f;
  }
  cudaDeviceSynchronize();
  if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)
    return -1.0f;
  cudaEventRecord(start, NULL);
  fn(handle, ctx);
  cudaEventRecord(stop, NULL);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&single, start, stop);
  if (single <= 0.0f)
    single = 0.001f;
  iters = (int)(60.0f / single);
  if (iters < 1) iters = 1;
  if (iters > 100) iters = 100;
  cudaEventRecord(start, NULL);
  for (int i = 0; i < iters; ++i)
    fn(handle, ctx);
  cudaEventRecord(stop, NULL);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&total, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return total / (float)iters;
}

static FwdCtx *make_fwd(cudnnHandle_t handle, const char *label,
                        cudnnDataType_t dtype, int n, int c, int h, int w,
                        int k, int fh, int fw, int sh, int sw, int ph, int pw,
                        int dh, int dw, int groups, int do_bench_base) {
  FwdCtx *ctx = calloc(1, sizeof(*ctx));
  if (!ctx) return NULL;
  const int out_h = out_dim(h, ph, fh, dh, sh);
  const int out_w = out_dim(w, pw, fw, dw, sw);
  const int cpg = c / groups;
  const size_t es = dtype == CUDNN_DATA_FLOAT ? 4u : 2u;
  const size_t xn = (size_t)n * c * h * w;
  const size_t wn = (size_t)k * cpg * fh * fw;
  const size_t yn = (size_t)n * k * out_h * out_w;
  ctx->alpha = 1.0f;
  ctx->beta = 0.0f;
  if (cudnnCreateTensorDescriptor(&ctx->xd) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateTensorDescriptor(&ctx->yd) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateFilterDescriptor(&ctx->wd) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateConvolutionDescriptor(&ctx->conv) != CUDNN_STATUS_SUCCESS)
    return NULL;
  cudnnSetTensor4dDescriptor(ctx->xd, CUDNN_TENSOR_NCHW, dtype, n, c, h, w);
  cudnnSetTensor4dDescriptor(ctx->yd, CUDNN_TENSOR_NCHW, dtype, n, k, out_h, out_w);
  cudnnSetFilter4dDescriptor(ctx->wd, dtype, CUDNN_TENSOR_NCHW, k, cpg, fh, fw);
  cudnnSetConvolution2dDescriptor(ctx->conv, ph, pw, sh, sw, dh, dw,
                                  CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
  cudnnSetConvolutionGroupCount(ctx->conv, groups);
  if (cudaMalloc(&ctx->x, xn * es) != cudaSuccess ||
      cudaMalloc(&ctx->w, wn * es) != cudaSuccess ||
      cudaMalloc(&ctx->y, yn * es) != cudaSuccess) {
    fprintf(stderr, "%s: alloc failed\n", label);
    return NULL;
  }
  cudaMemset(ctx->x, 0, xn * es);
  cudaMemset(ctx->w, 0, wn * es);
  cudaMemset(ctx->y, 0, yn * es);
  (void)do_bench_base;
  return ctx;
}

static DxCtx *make_dx(cudnnHandle_t handle, const char *label,
                      cudnnDataType_t dtype, int n, int dyc, int dyh, int dyw,
                      int dxc, int dxh, int dxw, int fh, int fw, int sh, int sw,
                      int ph, int pw, int dh, int dw) {
  DxCtx *ctx = calloc(1, sizeof(*ctx));
  if (!ctx) return NULL;
  const size_t es = dtype == CUDNN_DATA_FLOAT ? 4u : 2u;
  const size_t dyn = (size_t)n * dyc * dyh * dyw;
  const size_t wn = (size_t)dyc * dxc * fh * fw;
  const size_t dxn = (size_t)n * dxc * dxh * dxw;
  ctx->alpha = 1.0f;
  ctx->beta = 0.0f;
  if (cudnnCreateTensorDescriptor(&ctx->dyd) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateTensorDescriptor(&ctx->dxd) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateFilterDescriptor(&ctx->wd) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateConvolutionDescriptor(&ctx->conv) != CUDNN_STATUS_SUCCESS)
    return NULL;
  cudnnSetTensor4dDescriptor(ctx->dyd, CUDNN_TENSOR_NCHW, dtype, n, dyc, dyh, dyw);
  cudnnSetTensor4dDescriptor(ctx->dxd, CUDNN_TENSOR_NCHW, dtype, n, dxc, dxh, dxw);
  cudnnSetFilter4dDescriptor(ctx->wd, dtype, CUDNN_TENSOR_NCHW, dyc, dxc, fh, fw);
  cudnnSetConvolution2dDescriptor(ctx->conv, ph, pw, sh, sw, dh, dw,
                                  CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
  if (cudaMalloc(&ctx->dy, dyn * es) != cudaSuccess ||
      cudaMalloc(&ctx->w, wn * es) != cudaSuccess ||
      cudaMalloc(&ctx->dx, dxn * es) != cudaSuccess) {
    fprintf(stderr, "%s: alloc failed\n", label);
    return NULL;
  }
  cudaMemset(ctx->dy, 0, dyn * es);
  cudaMemset(ctx->w, 0, wn * es);
  cudaMemset(ctx->dx, 0, dxn * es);
  return ctx;
}

static void report_fwd(cudnnHandle_t handle, const char *label, FwdCtx *ctx,
                       const char *base_env, int run_base) {
  float t_new = bench_loop(handle, fwd_launch, ctx);
  float t_base = -1.0f;
  if (run_base) {
    if (base_env) setenv(base_env, "0", 1);
    t_base = bench_loop(handle, fwd_launch, ctx);
    if (base_env) unsetenv(base_env);
  }
  if (t_base > 0.0f)
    printf("BENCH fwd %-28s new %8.3f ms  fallback %8.3f ms  speedup %5.2fx\n",
           label, t_new, t_base, t_base / t_new);
  else
    printf("BENCH fwd %-28s new %8.3f ms\n", label, t_new);
}

static void report_dx(cudnnHandle_t handle, const char *label, DxCtx *ctx,
                      const char *base_env, int run_base) {
  float t_new = bench_loop(handle, dx_launch, ctx);
  float t_base = -1.0f;
  if (run_base) {
    if (base_env) setenv(base_env, "0", 1);
    t_base = bench_loop(handle, dx_launch, ctx);
    if (base_env) unsetenv(base_env);
  }
  if (t_base > 0.0f)
    printf("BENCH dx  %-28s new %8.3f ms  fallback %8.3f ms  speedup %5.2fx\n",
           label, t_new, t_base, t_base / t_new);
  else
    printf("BENCH dx  %-28s new %8.3f ms\n", label, t_new);
}

int main(void) {
  cudnnHandle_t handle = NULL;
  if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "cudnnCreate failed\n");
    return 2;
  }

  /* Mark benchmark timing in stdout. */
  {
    FwdCtx *c = make_fwd(handle, "f16_conv1d_512x200_k7", CUDNN_DATA_HALF,
                         1, 512, 1, 200, 512, 1, 7, 1, 1, 0, 3, 1, 1, 1, 0);
    report_fwd(handle, "f16_conv1d_512x200_k7", c, "NVK_CUDNN_CONV_F16_IGEMM", 0);
    FwdCtx *cf = make_fwd(handle, "f32_conv1d_512x200_k7", CUDNN_DATA_FLOAT,
                          1, 512, 1, 200, 512, 1, 7, 1, 1, 0, 3, 1, 1, 1, 0);
    float tf = bench_loop(handle, fwd_launch, cf);
    float tn = bench_loop(handle, fwd_launch, c);
    printf("BENCH cmp %-28s f16 %8.3f ms  f32_igemm %8.3f ms  ratio %5.2fx\n",
           "conv1d_512x200_k7", tn, tf, tf / tn);
  }
  {
    FwdCtx *c = make_fwd(handle, "f16_conv1d_1024x110_k11", CUDNN_DATA_HALF,
                         1, 1024, 1, 110, 1024, 1, 11, 1, 1, 0, 5, 1, 1, 1, 0);
    report_fwd(handle, "f16_conv1d_1024x110_k11", c, "NVK_CUDNN_CONV_F16_IGEMM", 0);
    FwdCtx *cf = make_fwd(handle, "f32_conv1d_1024x110_k11", CUDNN_DATA_FLOAT,
                          1, 1024, 1, 110, 1024, 1, 11, 1, 1, 0, 5, 1, 1, 1, 0);
    float tf = bench_loop(handle, fwd_launch, cf);
    float tn = bench_loop(handle, fwd_launch, c);
    printf("BENCH cmp %-28s f16 %8.3f ms  f32_igemm %8.3f ms  ratio %5.2fx\n",
           "conv1d_1024x110_k11", tn, tf, tf / tn);
  }
  {
    FwdCtx *c = make_fwd(handle, "f16_hubert_512x400_k10_s5", CUDNN_DATA_HALF,
                         1, 512, 1, 400, 512, 1, 10, 1, 5, 0, 5, 1, 1, 1, 0);
    report_fwd(handle, "f16_hubert_512x400_k10_s5", c, "NVK_CUDNN_CONV_F16_IGEMM", 0);
  }
  {
    FwdCtx *c = make_fwd(handle, "f16_conv2d_8x64x224x224_k3", CUDNN_DATA_HALF,
                         8, 64, 224, 224, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
    report_fwd(handle, "f16_conv2d_8x64x224x224_k3", c, "NVK_CUDNN_CONV_F16_IGEMM", 1);
  }
  {
    DxCtx *c = make_dx(handle, "f16_convT1d_128to64_k16_s8", CUDNN_DATA_HALF,
                       1, 128, 1, 1723, 64, 1, 13784, 1, 16, 1, 8, 0, 4, 1, 1);
    report_dx(handle, "f16_convT1d_128to64_k16_s8", c, "NVK_CUDNN_CONV_F16_IGEMM", 0);
  }
  {
    DxCtx *c = make_dx(handle, "f16_convT1d_64to32_k16_s8", CUDNN_DATA_HALF,
                       1, 64, 1, 13784, 32, 1, 110272, 1, 16, 1, 8, 0, 4, 1, 1);
    report_dx(handle, "f16_convT1d_64to32_k16_s8", c, "NVK_CUDNN_CONV_F16_IGEMM", 0);
  }
  {
    DxCtx *c = make_dx(handle, "f16_convT2d_2x64x64x64_k4_s2", CUDNN_DATA_HALF,
                       2, 64, 64, 64, 64, 128, 128, 4, 4, 2, 2, 1, 1, 1, 1);
    report_dx(handle, "f16_convT2d_2x64x64x64_k4_s2", c, "NVK_CUDNN_CONV_F16_IGEMM", 1);
  }
  {
    FwdCtx *c = make_fwd(handle, "f16_dw1d_512x4000_k7", CUDNN_DATA_HALF,
                         1, 512, 1, 4000, 512, 1, 7, 1, 1, 0, 3, 1, 1, 512, 0);
    report_fwd(handle, "f16_dw1d_512x4000_k7", c, "NVK_CUDNN_CONV_DW", 1);
  }
  {
    FwdCtx *c = make_fwd(handle, "f16_dw2d_1x64x224x224_k3", CUDNN_DATA_HALF,
                         1, 64, 224, 224, 64, 3, 3, 1, 1, 1, 1, 1, 1, 64, 1);
    report_fwd(handle, "f16_dw2d_1x64x224x224_k3", c, "NVK_CUDNN_CONV_DW", 1);
  }
  {
    /* HuBERT feature-extractor stack, 1.0 s @ 16 kHz. */
    const int T = 16000;
    FwdCtx *c1 = make_fwd(handle, "hubert_l1", CUDNN_DATA_HALF, 1, 16, 1, T, 64, 1, 41, 1, 4, 0, 20, 1, 1, 4, 0);
    const int t1 = out_dim(T, 20, 41, 1, 4);
    FwdCtx *c2 = make_fwd(handle, "hubert_l2", CUDNN_DATA_HALF, 1, 64, 1, t1, 256, 1, 41, 1, 4, 0, 20, 1, 1, 16, 0);
    const int t2 = out_dim(t1, 20, 41, 1, 4);
    FwdCtx *c3 = make_fwd(handle, "hubert_l3", CUDNN_DATA_HALF, 1, 256, 1, t2, 1024, 1, 41, 1, 4, 0, 20, 1, 1, 64, 0);
    const int t3 = out_dim(t2, 20, 41, 1, 4);
    FwdCtx *c4 = make_fwd(handle, "hubert_l4", CUDNN_DATA_HALF, 1, 1024, 1, t3, 1024, 1, 41, 1, 4, 0, 20, 1, 1, 256, 0);
    const int t4 = out_dim(t3, 20, 41, 1, 4);
    FwdCtx *c5 = make_fwd(handle, "hubert_l5", CUDNN_DATA_HALF, 1, 1024, 1, t4, 1, 1, 3, 1, 1, 0, 1, 1, 1, 1, 0);
    FwdCtx *layers[5] = {c1, c2, c3, c4, c5};
    for (int li = 0; li < 5; ++li) {
      float tn = bench_loop(handle, fwd_launch, layers[li]);
      setenv("NVK_CUDNN_CONV_IGEMM", "0", 1);
      float tb = bench_loop(handle, fwd_launch, layers[li]);
      unsetenv("NVK_CUDNN_CONV_IGEMM");
      printf("BENCH hubert_layer%d              new %8.3f ms  fallback %8.3f ms\n",
             li + 1, tn, tb);
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    float new_ms = 0, base_ms = 0;
    for (int mode = 0; mode < 2; ++mode) {
      if (mode == 1) setenv("NVK_CUDNN_CONV_IGEMM", "0", 1);
      cudaEventRecord(a, NULL);
      for (int it = 0; it < 20; ++it) {
        fwd_launch(handle, c1); fwd_launch(handle, c2); fwd_launch(handle, c3);
        fwd_launch(handle, c4); fwd_launch(handle, c5);
      }
      cudaEventRecord(b, NULL);
      cudaEventSynchronize(b);
      float ms = 0;
      cudaEventElapsedTime(&ms, a, b);
      ms /= 20.0f;
      if (mode == 0) new_ms = ms; else base_ms = ms;
      if (mode == 1) unsetenv("NVK_CUDNN_CONV_IGEMM");
    }
    printf("BENCH hubert5 %-28s new %8.3f ms  fallback %8.3f ms  speedup %5.2fx\n",
           "1x16000_f16", new_ms, base_ms, base_ms / new_ms);
    cudaEventDestroy(a); cudaEventDestroy(b);
  }
  cudnnDestroy(handle);
  return 0;
}