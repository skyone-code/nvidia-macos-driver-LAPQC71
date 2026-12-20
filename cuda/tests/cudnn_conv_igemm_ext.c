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

static void fill_float(float *dst, size_t count, int seed, float scale) {
  for (size_t i = 0; i < count; ++i) {
    int v = (int)((i * 37u + (unsigned)seed * 17u + 11u) % 41u) - 20;
    dst[i] = (float)v * scale;
  }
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
  if (type == CUDNN_DATA_FLOAT)
    return ((const float *)src)[i];
  return decode16(type, ((const uint16_t *)src)[i]);
}

static void store_typed(void *dst, cudnnDataType_t type, size_t i, float value) {
  if (type == CUDNN_DATA_FLOAT)
    ((float *)dst)[i] = value;
  else
    ((uint16_t *)dst)[i] = encode16(type, value);
}

static void ref_conv_fwd(float *y, const float *x, const float *w,
                         int n, int c, int h, int width, int k, int fh, int fw,
                         int out_h, int out_w, int sh, int sw, int ph, int pw,
                         int dh, int dw, int groups, float alpha, float beta) {
  const int cpg = c / groups;
  const int kpg = k / groups;
  const size_t ycount = elem_count(n, k, out_h, out_w);
  for (size_t i = 0; i < ycount; ++i)
    y[i] = beta != 0.0f ? beta * y[i] : 0.0f;
  for (int b = 0; b < n; ++b)
    for (int ko = 0; ko < k; ++ko) {
      const int g = ko / kpg;
      for (int oh = 0; oh < out_h; ++oh)
        for (int ow = 0; ow < out_w; ++ow) {
          double sum = 0.0;
          for (int cl = 0; cl < cpg; ++cl) {
            const int ci = g * cpg + cl;
            for (int r = 0; r < fh; ++r) {
              const int ih = oh * sh - ph + r * dh;
              if (ih < 0 || ih >= h)
                continue;
              for (int s = 0; s < fw; ++s) {
                const int iw = ow * sw - pw + s * dw;
                if (iw < 0 || iw >= width)
                  continue;
                const size_t xi =
                    (((size_t)b * c + ci) * h + ih) * width + iw;
                const size_t wi =
                    (((size_t)ko * cpg + cl) * fh + r) * fw + s;
                sum += (double)x[xi] * (double)w[wi];
              }
            }
          }
          const size_t yi =
              (((size_t)b * k + ko) * out_h + oh) * out_w + ow;
          y[yi] += alpha * (float)sum;
        }
    }
}

static int run_fwd_case(cudnnHandle_t handle, const char *label,
                        cudnnDataType_t type, int n, int c, int h, int width,
                        int k, int fh, int fw, int sh, int sw, int ph, int pw,
                        int dh, int dw, int groups, float alpha, float beta,
                        float tol) {
  int passed = 0;
  const int out_h = out_dim(h, ph, fh, dh, sh);
  const int out_w = out_dim(width, pw, fw, dw, sw);
  const int cpg = c / groups;
  const size_t xcount = elem_count(n, c, h, width);
  const size_t wcount = elem_count(k, cpg, fh, fw);
  const size_t ycount = elem_count(n, k, out_h, out_w);
  const size_t esize = type == CUDNN_DATA_FLOAT ? 4u : 2u;
  void *x = NULL, *w = NULL, *y = NULL;
  float *xf = NULL, *wf = NULL, *yf = NULL, *yref = NULL;
  cudnnTensorDescriptor_t xd = NULL, yd = NULL;
  cudnnFilterDescriptor_t wd = NULL;
  cudnnConvolutionDescriptor_t conv = NULL;

  if (out_h <= 0 || out_w <= 0)
    return 0;
  x = malloc(xcount * esize);
  w = malloc(wcount * esize);
  y = calloc(ycount, esize);
  yref = calloc(ycount, sizeof(float));
  xf = malloc(xcount * sizeof(float));
  wf = malloc(wcount * sizeof(float));
  yf = malloc(ycount * sizeof(float));
  if (!x || !w || !y || !yref || !xf || !wf || !yf)
    goto cleanup;
  fill_typed(x, type, xcount, 1, 0.025f);
  fill_typed(w, type, wcount, 2, 0.02f);
  fill_typed(y, type, ycount, 3, 0.01f);
  for (size_t i = 0; i < xcount; ++i)
    xf[i] = load_typed(x, type, i);
  for (size_t i = 0; i < wcount; ++i)
    wf[i] = load_typed(w, type, i);
  for (size_t i = 0; i < ycount; ++i)
    yref[i] = load_typed(y, type, i);
  if (alpha == 1.0f && beta == 0.0f)
    memset(yref, 0, ycount * sizeof(float));
  ref_conv_fwd(yref, xf, wf, n, c, h, width, k, fh, fw, out_h, out_w, sh, sw,
               ph, pw, dh, dw, groups, alpha, beta);

  CHECK_CUDNN(cudnnCreateTensorDescriptor(&xd));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&yd));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&wd));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NCHW, type, n, c,
                                         h, width));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NCHW, type, n, k,
                                         out_h, out_w));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(wd, type, CUDNN_TENSOR_NCHW, k, cpg,
                                         fh, fw));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(conv, ph, pw, sh, sw, dh, dw,
                                              CUDNN_CROSS_CORRELATION,
                                              CUDNN_DATA_FLOAT));
  CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv, groups));
  void *d_x_dev = NULL, *d_w_dev = NULL, *d_y_dev = NULL;
  CHECK_CUDA(cudaMalloc(&d_x_dev, xcount * esize));
  CHECK_CUDA(cudaMalloc(&d_w_dev, wcount * esize));
  CHECK_CUDA(cudaMalloc(&d_y_dev, ycount * esize));
  CHECK_CUDA(cudaMemcpy(d_x_dev, x, xcount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_w_dev, w, wcount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_y_dev, y, ycount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDNN(cudnnConvolutionForward(handle, &alpha, xd, d_x_dev, wd, d_w_dev, conv,
                                      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
                                      NULL, 0, &beta, yd, d_y_dev));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(y, d_y_dev, ycount * esize, cudaMemcpyDeviceToHost));
  {
    float max_err = 0.0f;
    size_t bad = 0;
    float worst_exp = 0.0f, worst_act = 0.0f;
    for (size_t i = 0; i < ycount; ++i) {
      const float got = load_typed(y, type, i);
      const float exp = yref[i];
      const float err = fabsf(got - exp);
      if (!isfinite(got) || err > tol + tol * fabsf(exp)) {
        if (bad < 6)
          fprintf(stderr, "  fwd bad[%zu]: exp %.6g got %.6g\n", i, exp, got);
        if (bad == 0) {
          worst_exp = exp;
          worst_act = got;
        }
        ++bad;
      }
      if (err > max_err)
        max_err = err;
    }
    if (bad) {
      fprintf(stderr,
              "FAIL fwd %s: %zu/%zu mismatch, max_err=%.6g (exp %.6g got %.6g)\n",
              label, bad, ycount, max_err, worst_exp, worst_act);
      goto cleanup;
    }
    printf("PASS fwd %s: max_err=%.3g\n", label, max_err);
    passed = 1;
  }
  cudaFree(d_x_dev);
  cudaFree(d_w_dev);
  cudaFree(d_y_dev);
  free(x); free(w); free(y); free(yref); free(xf); free(wf); free(yf);
  x = w = y = yref = xf = wf = yf = NULL;
cleanup:
  if (x) free(x); if (w) free(w); if (y) free(y);
  if (yref) free(yref); if (xf) free(xf); if (wf) free(wf); if (yf) free(yf);
  if (xd) cudnnDestroyTensorDescriptor(xd);
  if (yd) cudnnDestroyTensorDescriptor(yd);
  if (wd) cudnnDestroyFilterDescriptor(wd);
  if (conv) cudnnDestroyConvolutionDescriptor(conv);
  return passed;
}

static void ref_conv_dx(float *dx, const float *dy, const float *w,
                        int n, int dy_c, int dy_h, int dy_w,
                        int dx_c, int dx_h, int dx_w, int fh, int fw,
                        int sh, int sw, int ph, int pw, int dh, int dw,
                        float alpha, float beta) {
  const size_t count = elem_count(n, dx_c, dx_h, dx_w);
  for (size_t i = 0; i < count; ++i)
    dx[i] = beta != 0.0f ? beta * dx[i] : 0.0f;
  for (int b = 0; b < n; ++b)
    for (int ci = 0; ci < dx_c; ++ci)
      for (int hi = 0; hi < dx_h; ++hi)
        for (int wi = 0; wi < dx_w; ++wi) {
          double sum = 0.0;
          for (int co = 0; co < dy_c; ++co)
            for (int r = 0; r < fh; ++r) {
              const int nh = hi + ph - r * dh;
              if (nh < 0 || nh % sh != 0)
                continue;
              const int oh = nh / sh;
              if (oh >= dy_h)
                continue;
              for (int s = 0; s < fw; ++s) {
                const int nw = wi + pw - s * dw;
                if (nw < 0 || nw % sw != 0)
                  continue;
                const int ow = nw / sw;
                if (ow >= dy_w)
                  continue;
                const size_t yi =
                    (((size_t)b * dy_c + co) * dy_h + oh) * dy_w + ow;
                const size_t wi2 =
                    (((size_t)co * dx_c + ci) * fh + r) * fw + s;
                sum += (double)dy[yi] * (double)w[wi2];
              }
            }
          const size_t xi =
              (((size_t)b * dx_c + ci) * dx_h + hi) * dx_w + wi;
          dx[xi] += alpha * (float)sum;
        }
}

static int run_dx_case(cudnnHandle_t handle, const char *label,
                       cudnnDataType_t type, int n, int dy_c, int dy_h,
                       int dy_w, int dx_c, int dx_h, int dx_w, int fh, int fw,
                       int sh, int sw, int ph, int pw, int dh, int dw,
                       float alpha, float beta, float tol) {
  int passed = 0;
  const size_t dycount = elem_count(n, dy_c, dy_h, dy_w);
  const size_t wcount = elem_count(dy_c, dx_c, fh, fw);
  const size_t dxcount = elem_count(n, dx_c, dx_h, dx_w);
  const size_t esize = type == CUDNN_DATA_FLOAT ? 4u : 2u;
  void *dy = NULL, *w = NULL, *dx = NULL;
  float *dyf = NULL, *wf = NULL, *dxf = NULL, *dxref = NULL;
  void *d_dy = NULL, *d_w = NULL, *d_dx = NULL;
  cudnnTensorDescriptor_t dyd = NULL, dxd = NULL;
  cudnnFilterDescriptor_t wd = NULL;
  cudnnConvolutionDescriptor_t conv = NULL;
  dy = malloc(dycount * esize);
  w = malloc(wcount * esize);
  dx = malloc(dxcount * esize);
  dyf = malloc(dycount * sizeof(float));
  wf = malloc(wcount * sizeof(float));
  dxf = malloc(dxcount * sizeof(float));
  dxref = malloc(dxcount * sizeof(float));
  if (!dy || !w || !dx || !dyf || !wf || !dxf || !dxref)
    goto cleanup;
  fill_typed(dy, type, dycount, 4, 0.025f);
  fill_typed(w, type, wcount, 5, 0.02f);
  fill_typed(dx, type, dxcount, 6, 0.01f);
  for (size_t i = 0; i < dycount; ++i) dyf[i] = load_typed(dy, type, i);
  for (size_t i = 0; i < wcount; ++i) wf[i] = load_typed(w, type, i);
  for (size_t i = 0; i < dxcount; ++i) dxref[i] = load_typed(dx, type, i);
  if (alpha == 1.0f && beta == 0.0f)
    memset(dxref, 0, dxcount * sizeof(float));
  ref_conv_dx(dxref, dyf, wf, n, dy_c, dy_h, dy_w, dx_c, dx_h, dx_w, fh, fw,
              sh, sw, ph, pw, dh, dw, alpha, beta);
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&dyd));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&dxd));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&wd));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(dyd, CUDNN_TENSOR_NCHW, type, n,
                                         dy_c, dy_h, dy_w));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(dxd, CUDNN_TENSOR_NCHW, type, n,
                                         dx_c, dx_h, dx_w));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(wd, type, CUDNN_TENSOR_NCHW, dy_c,
                                         dx_c, fh, fw));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(conv, ph, pw, sh, sw, dh, dw,
                                              CUDNN_CROSS_CORRELATION,
                                              CUDNN_DATA_FLOAT));
  CHECK_CUDA(cudaMalloc(&d_dy, dycount * esize));
  CHECK_CUDA(cudaMalloc(&d_w, wcount * esize));
  CHECK_CUDA(cudaMalloc(&d_dx, dxcount * esize));
  CHECK_CUDA(cudaMemcpy(d_dy, dy, dycount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_w, w, wcount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_dx, dx, dxcount * esize, cudaMemcpyHostToDevice));
  CHECK_CUDNN(cudnnConvolutionBackwardData(
      handle, &alpha, wd, d_w, dyd, d_dy, conv,
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, NULL, 0, &beta, dxd, d_dx));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(dx, d_dx, dxcount * esize, cudaMemcpyDeviceToHost));
  {
    float max_err = 0.0f;
    size_t bad = 0;
    for (size_t i = 0; i < dxcount; ++i) {
      const float got = load_typed(dx, type, i);
      const float exp = dxref[i];
      const float err = fabsf(got - exp);
      if (!isfinite(got) || err > tol + tol * fabsf(exp)) {
        if (bad == 0)
          fprintf(stderr, "  first bad[%zu]: exp %.6g got %.6g\n", i, exp, got);
        ++bad;
      }
      if (err > max_err) max_err = err;
    }
    if (bad) {
      fprintf(stderr, "FAIL dx %s: %zu/%zu mismatch max_err=%.6g\n",
              label, bad, dxcount, max_err);
      goto cleanup;
    }
    printf("PASS dx %s: max_err=%.3g\n", label, max_err);
    passed = 1;
  }
  cudaFree(d_dy); cudaFree(d_w); cudaFree(d_dx);
  free(dy); free(w); free(dx); free(dyf); free(wf); free(dxf); free(dxref);
  dy = w = dx = dyf = wf = dxf = dxref = NULL;
cleanup:
  if (d_dy) cudaFree(d_dy);
  if (d_w) cudaFree(d_w);
  if (d_dx) cudaFree(d_dx);
  if (dy) free(dy); if (w) free(w); if (dx) free(dx);
  if (dyf) free(dyf); if (wf) free(wf); if (dxf) free(dxf); if (dxref) free(dxref);
  if (dyd) cudnnDestroyTensorDescriptor(dyd);
  if (dxd) cudnnDestroyTensorDescriptor(dxd);
  if (wd) cudnnDestroyFilterDescriptor(wd);
  if (conv) cudnnDestroyConvolutionDescriptor(conv);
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
#define FWD(label, type, n, c, h, w, k, fh, fw, sh, sw, ph, pw, dh, dw, g, a, b, tol) \
  do { if (!run_fwd_case(handle, label, type, n, c, h, w, k, fh, fw, sh, sw, ph, pw, dh, dw, g, a, b, tol)) ++failed; } while (0)
#define DX(label, type, n, dyc, dyh, dyw, dxc, dxh, dxw, fh, fw, sh, sw, ph, pw, dh, dw, a, b, tol) \
  do { if (!run_dx_case(handle, label, type, n, dyc, dyh, dyw, dxc, dxh, dxw, fh, fw, sh, sw, ph, pw, dh, dw, a, b, tol)) ++failed; } while (0)

  FWD("f16_1d_k3_s1", CUDNN_DATA_HALF, 1, 8, 1, 37, 12, 1, 3, 1, 1, 0, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_1d_k5_s2_b2", CUDNN_DATA_HALF, 2, 6, 1, 29, 10, 1, 5, 1, 2, 0, 2, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_1d_k7_d2_b8", CUDNN_DATA_HALF, 8, 4, 1, 23, 8, 1, 7, 1, 1, 0, 3, 1, 2, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_1d_k10_s3", CUDNN_DATA_HALF, 2, 3, 1, 19, 5, 1, 10, 1, 3, 0, 4, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_1d_k11_s2", CUDNN_DATA_HALF, 2, 3, 1, 41, 7, 1, 11, 1, 2, 0, 5, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_1d_beta", CUDNN_DATA_HALF, 1, 4, 1, 17, 6, 1, 5, 1, 1, 0, 2, 1, 1, 1, 0.75f, -0.5f, 1e-2f);
  FWD("f16_2d_k3", CUDNN_DATA_HALF, 2, 8, 13, 15, 12, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k3_s2", CUDNN_DATA_HALF, 1, 4, 11, 17, 8, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k7", CUDNN_DATA_HALF, 2, 5, 9, 10, 6, 7, 7, 1, 1, 3, 3, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k1", CUDNN_DATA_HALF, 1, 7, 9, 8, 5, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k3_space_tail", CUDNN_DATA_HALF, 8, 4, 40, 40, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k3_space_nt2_beta", CUDNN_DATA_HALF, 8, 9, 32, 40, 80, 3, 3, 1, 1, 2, 2, 1, 1, 1, 0.75f, -0.5f, 1e-2f);
  FWD("f16_2d_k3_sp16_s2_n8", CUDNN_DATA_HALF, 8, 4, 80, 80, 64, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k3_sp16_d2_n8", CUDNN_DATA_HALF, 8, 4, 42, 42, 64, 3, 3, 1, 1, 2, 2, 2, 2, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k3_sp16_n1_nt", CUDNN_DATA_HALF, 1, 4, 50, 52, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("f16_2d_k3_sp16_n2_wt", CUDNN_DATA_HALF, 2, 4, 64, 66, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  if (!only_fast)
    FWD("f16_2d_dil", CUDNN_DATA_HALF, 1, 3, 10, 11, 4, 3, 2, 1, 1, 2, 1, 2, 1, 1, 1.0f, 0.0f, 1e-2f);
  FWD("bf16_1d", CUDNN_DATA_BFLOAT16, 2, 8, 1, 31, 12, 1, 7, 1, 2, 0, 3, 1, 1, 1, 1.0f, 0.0f, 5e-2f);
  FWD("bf16_2d", CUDNN_DATA_BFLOAT16, 1, 4, 9, 11, 6, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1.0f, 0.0f, 5e-2f);
  FWD("dw_1d_f16_n2", CUDNN_DATA_HALF, 2, 8, 1, 31, 8, 1, 3, 1, 1, 0, 1, 1, 2, 8, 1.0f, 0.0f, 1e-2f);
  FWD("grp_1d_f16", CUDNN_DATA_HALF, 1, 8, 1, 45, 16, 1, 7, 1, 2, 0, 2, 1, 1, 4, 1.0f, 0.0f, 1e-2f);
  FWD("grp_1d_f16_k41_s4", CUDNN_DATA_HALF, 1, 16, 1, 64, 64, 1, 41, 1, 4, 0, 20, 1, 1, 4, 1.0f, 0.0f, 1e-2f);
  FWD("grp_1d_f16_n2_k41_s4", CUDNN_DATA_HALF, 2, 8, 1, 80, 16, 1, 41, 1, 4, 0, 20, 1, 1, 4, 1.0f, 0.0f, 1e-2f);
  FWD("grp_1d_f32", CUDNN_DATA_FLOAT, 2, 6, 1, 20, 12, 1, 5, 1, 1, 0, 1, 1, 1, 3, 1.0f, 0.0f, 1e-4f);
  FWD("dw_2d_f16", CUDNN_DATA_HALF, 1, 8, 17, 19, 8, 3, 3, 1, 1, 1, 1, 1, 1, 8, 1.0f, 0.0f, 1e-2f);
  FWD("grp_2d_f32_s2", CUDNN_DATA_FLOAT, 2, 4, 13, 11, 8, 3, 3, 2, 2, 1, 1, 1, 1, 2, 1.0f, 0.0f, 1e-4f);

  DX("f16_dx1d_s2_b2", CUDNN_DATA_HALF, 2, 6, 1, 17, 5, 1, 34, 1, 4, 1, 2, 0, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  DX("f16_dx1d_s4_b2", CUDNN_DATA_HALF, 2, 6, 1, 20, 5, 1, 88, 1, 16, 1, 4, 0, 2, 1, 1, 1.0f, 0.0f, 1e-2f);
  DX("f16_dx1d_s8", CUDNN_DATA_HALF, 1, 8, 1, 13, 7, 1, 112, 1, 16, 1, 8, 0, 0, 1, 1, 1.0f, 0.0f, 1e-2f);
  DX("f16_dx1d_s16", CUDNN_DATA_HALF, 1, 4, 1, 7, 5, 1, 106, 1, 16, 1, 16, 0, 3, 1, 1, 1.0f, 0.0f, 1e-2f);
  DX("f16_dx1d_beta", CUDNN_DATA_HALF, 1, 4, 1, 11, 6, 1, 22, 1, 4, 1, 2, 0, 1, 1, 1, 0.5f, -0.25f, 1e-2f);
  DX("f16_dx2d_k4_s2", CUDNN_DATA_HALF, 1, 6, 8, 9, 5, 16, 18, 4, 4, 2, 2, 1, 1, 1, 1, 1.0f, 0.0f, 1e-2f);
  if (!only_fast)
    DX("f16_dx2d_k3_d2", CUDNN_DATA_HALF, 1, 4, 6, 7, 5, 8, 9, 3, 3, 1, 1, 1, 1, 2, 2, 1.0f, 0.0f, 1e-2f);
  DX("f32_dx1d_b2", CUDNN_DATA_FLOAT, 2, 4, 1, 11, 3, 1, 22, 1, 4, 1, 2, 0, 1, 1, 1, 1.0f, 0.0f, 1e-4f);
  DX("f32_dx2d_k4_s2", CUDNN_DATA_FLOAT, 1, 4, 6, 7, 3, 12, 14, 4, 4, 2, 2, 1, 1, 1, 1, 1.0f, 0.0f, 1e-4f);

  cudnnDestroy(handle);
  if (failed) {
    fprintf(stderr, "%d test(s) failed\n", failed);
    return 1;
  }
  puts("ALL PASS");
  return 0;
}