#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDA(expr)                                                       \
  do {                                                                         \
    cudaError_t e_ = (expr);                                                   \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA %s failed: %s\n", #expr, cudaGetErrorString(e_));  \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(expr)                                                      \
  do {                                                                         \
    cudnnStatus_t e_ = (expr);                                                 \
    if (e_ != CUDNN_STATUS_SUCCESS) {                                          \
      fprintf(stderr, "cuDNN %s failed: %s (%d)\n", #expr,                    \
              cudnnGetErrorString(e_), (int)e_);                               \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static uint16_t encode16(cudnnDataType_t type, float value) {
  if (type == CUDNN_DATA_HALF) {
    _Float16 half = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
  }
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u)
    return (uint16_t)((bits >> 16) | 0x40u);
  return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static float decode16(cudnnDataType_t type, uint16_t bits) {
  if (type == CUDNN_DATA_HALF) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float)half;
  }
  uint32_t bits32 = (uint32_t)bits << 16;
  float value;
  memcpy(&value, &bits32, sizeof(value));
  return value;
}

static size_t elem_count(int n, int c, int h, int w) {
  return (size_t)n * (size_t)c * (size_t)h * (size_t)w;
}
static int out_dim(int in, int pad, int f, int d, int s) {
  return (in + 2 * pad - d * (f - 1) - 1) / s + 1;
}
static void fill_typed(void *dst, cudnnDataType_t type, size_t count, int seed,
                       float scale) {
  for (size_t i = 0; i < count; ++i) {
    int v = (int)((i * 37u + (unsigned)seed * 17u + 11u) % 41u) - 20;
    float value = (float)v * scale;
    if (type == CUDNN_DATA_FLOAT)
      ((float *)dst)[i] = value;
    else
      ((uint16_t *)dst)[i] = encode16(type, value);
  }
}
static float load_typed(const void *src, cudnnDataType_t type, size_t i) {
  if (type == CUDNN_DATA_FLOAT) return ((const float *)src)[i];
  return decode16(type, ((const uint16_t *)src)[i]);
}
static void ref_conv_dw(float *dw, const float *x, const float *dy,
                        int n, int c, int h, int width, int k, int fh, int fw,
                        int out_h, int out_w, int sh, int sw, int ph, int pw,
                        int dh, int dwd, int groups, float alpha, float beta) {
  const int cpg = c / groups, kpg = k / groups;
  const size_t count = elem_count(k, cpg, fh, fw);
  for (size_t i = 0; i < count; ++i)
    dw[i] = beta != 0.0f ? beta * dw[i] : 0.0f;
  for (int ko = 0; ko < k; ++ko) {
    const int g = ko / kpg;
    for (int cl = 0; cl < cpg; ++cl) {
      const int ci = g * cpg + cl;
      for (int r = 0; r < fh; ++r)
        for (int s = 0; s < fw; ++s) {
          double sum = 0.0;
          for (int b = 0; b < n; ++b)
            for (int oh = 0; oh < out_h; ++oh) {
              const int ih = oh * sh - ph + r * dh;
              if (ih < 0 || ih >= h) continue;
              for (int ow = 0; ow < out_w; ++ow) {
                const int iw = ow * sw - pw + s * dwd;
                if (iw < 0 || iw >= width) continue;
                const size_t yi = (((size_t)b * k + ko) * out_h + oh) * out_w + ow;
                const size_t xi = (((size_t)b * c + ci) * h + ih) * width + iw;
                sum += (double)dy[yi] * (double)x[xi];
              }
            }
          const size_t wi = (((size_t)ko * cpg + cl) * fh + r) * fw + s;
          dw[wi] += alpha * (float)sum;
        }
    }
  }
}

static int run_dw_case(cudnnHandle_t handle, const char *label,
                       cudnnDataType_t type, int n, int c, int h, int width,
                       int k, int fh, int fw, int sh, int sw, int ph, int pw,
                       int dh, int dwd, int groups, float alpha, float beta,
                       float tol) {
  int passed = 0;
  const int out_h = out_dim(h, ph, fh, dh, sh);
  const int out_w = out_dim(width, pw, fw, dwd, sw);
  const int cpg = c / groups;
  const size_t xcount = elem_count(n, c, h, width);
  const size_t ycount = elem_count(n, k, out_h, out_w);
  const size_t dwcount = elem_count(k, cpg, fh, fw);
  const size_t esize = type == CUDNN_DATA_FLOAT ? 4u : 2u;
  void *x = NULL, *dy = NULL, *dw = NULL;
  float *xf = NULL, *dyf = NULL, *dwf = NULL, *dwref = NULL;
  void *d_x = NULL, *d_dy = NULL, *d_dw = NULL;
  cudnnTensorDescriptor_t xd = NULL, yd = NULL;
  cudnnFilterDescriptor_t wd = NULL;
  cudnnConvolutionDescriptor_t conv = NULL;

  if (out_h <= 0 || out_w <= 0) return 0;
  x = malloc(xcount * esize);
  dy = malloc(ycount * esize);
  dw = malloc(dwcount * esize);
  xf = malloc(xcount * sizeof(float));
  dyf = malloc(ycount * sizeof(float));
  dwf = malloc(dwcount * sizeof(float));
  dwref = malloc(dwcount * sizeof(float));
  if (!x || !dy || !dw || !xf || !dyf || !dwf || !dwref) goto cleanup;
  fill_typed(x, type, xcount, 11, 0.025f);
  fill_typed(dy, type, ycount, 13, 0.02f);
  fill_typed(dw, type, dwcount, 17, 0.01f);
  for (size_t i = 0; i < xcount; ++i) xf[i] = load_typed(x, type, i);
  for (size_t i = 0; i < ycount; ++i) dyf[i] = load_typed(dy, type, i);
  for (size_t i = 0; i < dwcount; ++i) dwref[i] = load_typed(dw, type, i);
  if (alpha == 1.0f && beta == 0.0f) memset(dwref, 0, dwcount * sizeof(float));
  ref_conv_dw(dwref, xf, dyf, n, c, h, width, k, fh, fw, out_h, out_w, sh, sw,
              ph, pw, dh, dwd, groups, alpha, beta);

  CHECK_CUDNN(cudnnCreateTensorDescriptor(&xd));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&yd));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&wd));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NCHW, type, n, c, h, width));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NCHW, type, n, k, out_h, out_w));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(wd, type, CUDNN_TENSOR_NCHW, k, cpg, fh, fw));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(conv, ph, pw, sh, sw, dh, dwd,
                                              CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv, groups));
  CHECK_CUDA(cudaMalloc(&d_x, xcount * esize));
  CHECK_CUDA(cudaMalloc(&d_dy, ycount * esize));
  CHECK_CUDA(cudaMalloc(&d_dw, dwcount * esize));
  CHECK_CUDA(cudaMemcpy(d_x, x, xcount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_dy, dy, ycount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_dw, dw, dwcount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDNN(cudnnConvolutionBackwardFilter(
      handle, &alpha, xd, d_x, yd, d_dy, conv,
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, NULL, 0, &beta, wd, d_dw));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(dw, d_dw, dwcount * esize, cudaMemcpyDeviceToHost));
  {
    float max_err = 0.0f;
    size_t bad = 0;
    for (size_t i = 0; i < dwcount; ++i) {
      const float got = load_typed(dw, type, i);
      const float exp = dwref[i];
      const float err = fabsf(got - exp);
      if (!isfinite(got) || err > tol + tol * fabsf(exp)) {
        if (bad < 8)
          fprintf(stderr, "  dw bad[%zu]: exp %.6g got %.6g\n", i, exp, got);
        ++bad;
      }
      if (err > max_err) max_err = err;
    }
    if (bad) {
      fprintf(stderr, "FAIL dw %s: %zu/%zu mismatch max_err=%.6g\n",
              label, bad, dwcount, max_err);
      goto cleanup;
    }
    printf("PASS dw %s: max_err=%.3g\n", label, max_err);
    passed = 1;
  }
  cudaFree(d_x); cudaFree(d_dy); cudaFree(d_dw);
  free(x); free(dy); free(dw); free(xf); free(dyf); free(dwf); free(dwref);
  x = dy = dw = xf = dyf = dwf = dwref = NULL;
cleanup:
  if (d_x) cudaFree(d_x); if (d_dy) cudaFree(d_dy); if (d_dw) cudaFree(d_dw);
  if (x) free(x); if (dy) free(dy); if (dw) free(dw);
  if (xf) free(xf); if (dyf) free(dyf); if (dwf) free(dwf); if (dwref) free(dwref);
  if (xd) cudnnDestroyTensorDescriptor(xd);
  if (yd) cudnnDestroyTensorDescriptor(yd);
  if (wd) cudnnDestroyFilterDescriptor(wd);
  if (conv) cudnnDestroyConvolutionDescriptor(conv);
  return passed;
}

static int run_dbias_case(cudnnHandle_t handle, const char *label,
                          cudnnDataType_t type, int n, int k, int h, int w,
                          float tol) {
  int passed = 0;
  const size_t ycount = elem_count(n, k, h, w);
  const size_t esize = type == CUDNN_DATA_FLOAT ? 4u : 2u;
  void *dy = NULL, *db = NULL;
  void *d_dy = NULL, *d_db = NULL;
  cudnnTensorDescriptor_t yd = NULL, bd = NULL;
  float *ref = NULL;
  if (!(dy = malloc(ycount * esize)) || !(db = calloc(k, esize)) ||
      !(ref = calloc(k, sizeof(float)))) goto cleanup;
  fill_typed(dy, type, ycount, 21, 0.02f);
  for (size_t i = 0; i < ycount; ++i) {
    const size_t c = (i / ((size_t)h * w)) % (size_t)k;
    ref[c] += load_typed(dy, type, i);
  }
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&yd));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&bd));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NCHW, type, n, k, h, w));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(bd, CUDNN_TENSOR_NCHW, type, 1, k, 1, 1));
  CHECK_CUDA(cudaMalloc(&d_dy, ycount * esize));
  CHECK_CUDA(cudaMalloc(&d_db, k * esize));
  CHECK_CUDA(cudaMemcpy(d_dy, dy, ycount * esize, cudaMemcpyHostToDevice));
  {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnConvolutionBackwardBias(handle, &alpha, yd, d_dy, &beta,
                                              bd, d_db));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(db, d_db, k * esize, cudaMemcpyDeviceToHost));
  {
    float max_err = 0.0f;
    size_t bad = 0;
    for (int i = 0; i < k; ++i) {
      const float got = load_typed(db, type, (size_t)i);
      const float exp = ref[i];
      const float err = fabsf(got - exp);
      if (!isfinite(got) || err > tol + tol * fabsf(exp)) ++bad;
      if (err > max_err) max_err = err;
    }
    if (bad) {
      fprintf(stderr, "FAIL dbias %s: %zu/%d mismatch max_err=%.6g\n",
              label, bad, k, max_err);
      goto cleanup;
    }
    printf("PASS dbias %s: max_err=%.3g\n", label, max_err);
    passed = 1;
  }
  cudaFree(d_dy); cudaFree(d_db);
  free(dy); free(db); free(ref);
  dy = db = ref = NULL;
cleanup:
  if (d_dy) cudaFree(d_dy); if (d_db) cudaFree(d_db);
  if (dy) free(dy); if (db) free(db); if (ref) free(ref);
  if (yd) cudnnDestroyTensorDescriptor(yd);
  if (bd) cudnnDestroyTensorDescriptor(bd);
  return passed;
}

int main(int argc, char **argv) {
  cudnnHandle_t handle = NULL;
  int failed = 0;
  int only_fast = argc > 1 && strcmp(argv[1], "--quick") == 0;
  if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "cudnnCreate failed\n");
    return 2;
  }
#define DW(label, type, n, c, h, w, k, fh, fw, sh, sw, ph, pw, dh, dwd, g, a, b, tol) \
  do { if (!run_dw_case(handle, label, type, n, c, h, w, k, fh, fw, sh, sw, ph, pw, dh, dwd, g, a, b, tol)) ++failed; } while (0)
#define DB(label, type, n, k, h, w, tol) \
  do { if (!run_dbias_case(handle, label, type, n, k, h, w, tol)) ++failed; } while (0)

  DW("f32_2d_k3", CUDNN_DATA_FLOAT, 1, 3, 7, 6, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-4f);
  DW("f32_2d_stride_grp_beta", CUDNN_DATA_FLOAT, 2, 8, 9, 11, 32, 3, 5, 2, 2, 1, 2, 1, 1, 2, 1.0f, 0.5f, 1e-4f);
  DW("f32_2d_dilation", CUDNN_DATA_FLOAT, 1, 4, 8, 9, 16, 3, 3, 1, 1, 2, 2, 2, 2, 1, 1.0f, 0.0f, 1e-4f);
  DW("f16_2d_k3", CUDNN_DATA_HALF, 1, 3, 7, 6, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 2e-2f);
  DW("f16_dw_k3", CUDNN_DATA_HALF, 2, 8, 8, 9, 8, 3, 3, 1, 1, 1, 1, 1, 1, 8, 1.0f, 0.0f, 2e-2f);
  if (!only_fast) {
    DW("f16_2d_s2_grp_beta", CUDNN_DATA_HALF, 2, 16, 8, 13, 32, 3, 3, 2, 2, 1, 1, 1, 1, 2, 1.0f, 0.5f, 2e-2f);
    DW("f16_2d_dilation", CUDNN_DATA_HALF, 1, 4, 8, 9, 4, 3, 3, 1, 1, 2, 2, 2, 2, 1, 1.0f, 0.0f, 2e-2f);
    DW("f16_1d_k7", CUDNN_DATA_HALF, 2, 8, 1, 41, 16, 1, 7, 1, 2, 0, 3, 1, 1, 1, 1.0f, 0.0f, 2e-2f);
    DW("bf16_2d_k3", CUDNN_DATA_BFLOAT16, 1, 4, 7, 5, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-1f);
    DW("bf16_2d_grp", CUDNN_DATA_BFLOAT16, 2, 8, 6, 9, 32, 3, 3, 2, 2, 1, 1, 1, 1, 2, 1.0f, 0.0f, 1e-1f);
  }
  DB("dbias_f32", CUDNN_DATA_FLOAT, 2, 7, 5, 9, 1e-4f);
  DB("dbias_f16", CUDNN_DATA_HALF, 2, 7, 5, 9, 2e-2f);
  DB("dbias_bf16", CUDNN_DATA_BFLOAT16, 2, 7, 5, 9, 1e-1f);
  if (cudnnDestroy(handle) != CUDNN_STATUS_SUCCESS) ++failed;
  printf(failed ? "BWD FAILED=%d\n" : "BWD ALL PASS\n", failed);
  return failed ? 1 : 0;
}
