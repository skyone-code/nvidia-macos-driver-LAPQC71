#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { cudnnStatus_t _s = (x); if (_s != CUDNN_STATUS_SUCCESS) { \
  fprintf(stderr, "cudnn failed %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
  exit(2); } } while (0)
#define CU(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
  fprintf(stderr, "cuda failed %d at %s:%d\n", (int)_e, __FILE__, __LINE__); \
  exit(2); } } while (0)

static uint16_t f16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = u & 0x7fffffu;
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void fill_half(void *dev, size_t count, int seed) {
  uint16_t *h = (uint16_t *)malloc(count * sizeof(uint16_t));
  for (size_t i = 0; i < count; ++i) {
    float v = (float)((int)((i * 37u + seed * 17u) % 19) - 9) * 0.05f;
    h[i] = f16(v);
  }
  CU(cudaMemcpy(dev, h, count * sizeof(uint16_t), cudaMemcpyHostToDevice));
  free(h);
}

static void make_x(int n, int c, int h, int w, void **xp) {
  size_t bytes = (size_t)n * c * h * w * 2u;
  CU(cudaMalloc(xp, bytes));
  CU(cudaMemset(*xp, 0, bytes));
}

typedef struct {
  cudnnTensorDescriptor_t xd, yd, dxd;
  cudnnFilterDescriptor_t wd;
  cudnnConvolutionDescriptor_t conv;
  void *x, *w, *y, *dy, *dx;
  size_t xcount, wcount, ycount, dycount, dxcount;
} Case;

static Case make_fwd(int n, int c, int h, int w, int k, int fh, int fw,
                     int sh, int sw, int ph, int pw, int dh, int dw, int g,
                     int is_dx, int dyc) {
  Case z;
  memset(&z, 0, sizeof(z));
  CK(cudnnCreateTensorDescriptor(&z.xd));
  CK(cudnnCreateTensorDescriptor(&z.yd));
  CK(cudnnCreateFilterDescriptor(&z.wd));
  CK(cudnnCreateConvolutionDescriptor(&z.conv));
  int cpg = c / g;
  if (!is_dx) {
    int oh = (h + 2 * ph - dh * (fh - 1) - 1) / sh + 1;
    int ow = (w + 2 * pw - dw * (fw - 1) - 1) / sw + 1;
    CK(cudnnSetTensor4dDescriptor(z.xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_HALF, n, c, h, w));
    CK(cudnnSetTensor4dDescriptor(z.yd, CUDNN_TENSOR_NCHW, CUDNN_DATA_HALF, n, k, oh, ow));
    CK(cudnnSetFilter4dDescriptor(z.wd, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW, k, cpg, fh, fw));
    CK(cudnnSetConvolution2dDescriptor(z.conv, ph, pw, sh, sw, dh, dw,
                                       CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CK(cudnnSetConvolutionGroupCount(z.conv, g));
    z.xcount = (size_t)n * c * h * w;
    z.wcount = (size_t)k * cpg * fh * fw;
    z.ycount = (size_t)n * k * oh * ow;
    make_x(n, c, h, w, &z.x);
    make_x(k, cpg, fh, fw, &z.w);
    make_x(n, k, oh, ow, &z.y);
    fill_half(z.x, z.xcount, 1);
    fill_half(z.w, z.wcount, 2);
  } else {
    /* dx case: "x" is dx output, "dy" is yd input (dy channel = k). */
    int dxh = (h - 1) * sh - 2 * ph + dh * (fh - 1) + 1;
    int dxw = (w - 1) * sw - 2 * pw + dw * (fw - 1) + 1;
    CK(cudnnCreateTensorDescriptor(&z.dxd));
    CK(cudnnSetTensor4dDescriptor(z.xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_HALF, n, k, h, w));
    CK(cudnnSetTensor4dDescriptor(z.dxd, CUDNN_TENSOR_NCHW, CUDNN_DATA_HALF, n, c, dxh, dxw));
    CK(cudnnSetFilter4dDescriptor(z.wd, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW, k, cpg, fh, fw));
    CK(cudnnSetConvolution2dDescriptor(z.conv, ph, pw, sh, sw, dh, dw,
                                       CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CK(cudnnSetConvolutionGroupCount(z.conv, g));
    z.dycount = (size_t)n * k * h * w;
    z.wcount = (size_t)k * cpg * fh * fw;
    z.dxcount = (size_t)n * c * dxh * dxw;
    make_x(n, k, h, w, &z.dy);
    make_x(k, cpg, fh, fw, &z.w);
    make_x(n, c, dxh, dxw, &z.dx);
    fill_half(z.dy, z.dycount, 3);
    fill_half(z.w, z.wcount, 4);
    (void)dyc;
  }
  return z;
}

static void run_case(cudnnHandle_t h, Case *c, int is_dx) {
  float a = 1.0f, b = 0.0f;
  if (!is_dx) {
    CK(cudnnConvolutionForward(h, &a, c->xd, c->x, c->wd, c->w, c->conv,
                               CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
                               NULL, 0, &b, c->yd, c->y));
  } else {
    CK(cudnnConvolutionBackwardData(h, &a, c->wd, c->w, c->xd, c->dy, c->conv,
                                    CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, NULL, 0,
                                    &b, c->dxd, c->dx));
  }
}

static void read_out(Case *c, int is_dx, uint16_t **host, size_t *count) {
  *count = is_dx ? c->dxcount : c->ycount;
  void *src = is_dx ? c->dx : c->y;
  *host = (uint16_t *)malloc(*count * sizeof(uint16_t));
  CU(cudaMemcpy(*host, src, *count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
}

int main(void) {
  cudnnHandle_t h = NULL;
  CK(cudnnCreate(&h));
  cudaStream_t stream;
  CU(cudaStreamCreate(&stream));
  CK(cudnnSetStream(h, (cudaStream_t)stream));

  /* f16 conv1d k7, f16 conv2d k3, f16 dx1d k16 s8, grouped HMMA, depthwise k3,
   * spatial 16x16 k3 s1 */
  Case c1 = make_fwd(1, 16, 1, 64, 16, 1, 7, 1, 1, 0, 3, 1, 1, 1, 0, 0);
  Case c2 = make_fwd(1, 8, 17, 19, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0, 0);
  Case c3 = make_fwd(1, 8, 1, 16, 8, 1, 8, 1, 8, 0, 2, 1, 1, 1, 1, 0);
  Case c4 = make_fwd(1, 8, 1, 40, 16, 1, 7, 1, 2, 0, 3, 1, 1, 2, 0, 0);
  Case c5 = make_fwd(1, 8, 1, 64, 8, 1, 3, 1, 1, 0, 1, 1, 1, 8, 0, 0);
  Case c6 = make_fwd(8, 4, 40, 40, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0, 0);
  Case cases[6] = {c1, c2, c3, c4, c5, c6};
  int is_dx[6] = {0, 0, 1, 0, 0, 0};

  uint16_t *ref[6];
  size_t refn[6];
  for (int i = 0; i < 6; ++i) run_case(h, &cases[i], is_dx[i]);
  CU(cudaStreamSynchronize(stream));
  for (int i = 0; i < 6; ++i) read_out(&cases[i], is_dx[i], &ref[i], &refn[i]);

  /* Zero outputs then capture the same sequence into a graph. */
  for (int i = 0; i < 6; ++i) {
    if (is_dx[i]) CU(cudaMemset(cases[i].dx, 0, cases[i].dxcount * 2));
    else CU(cudaMemset(cases[i].y, 0, cases[i].ycount * 2));
  }
  CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < 6; ++i) run_case(h, &cases[i], is_dx[i]);
  cudaGraph_t graph = NULL;
  CU(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec = NULL;
  CU(cudaGraphInstantiate(&exec, graph, 0));
  CU(cudaGraphLaunch(exec, stream));
  CU(cudaStreamSynchronize(stream));

  int failed = 0;
  for (int i = 0; i < 6; ++i) {
    uint16_t *got;
    size_t n;
    read_out(&cases[i], is_dx[i], &got, &n);
    int diff = 0, first = -1;
    for (size_t j = 0; j < n; ++j) {
      if (ref[i][j] != got[j]) {
        if (first < 0) first = (int)j;
        ++diff;
      }
    }
    printf("%s graph case %d: %s (n=%zu diff_bits=%d first=%d)\n",
           diff ? "FAIL" : "PASS", i, diff ? "bit mismatch" : "bit exact",
           n, diff, first);
    if (diff) failed++;
    free(got);
    free(ref[i]);
  }
  CK(cudnnSetStream(h, NULL));
  CK(cudnnDestroy(h));
  CU(cudaStreamDestroy(stream));
  for (int i = 0; i < 6; ++i) {
    cudnnDestroyTensorDescriptor(cases[i].xd);
    cudnnDestroyTensorDescriptor(cases[i].yd);
    cudnnDestroyFilterDescriptor(cases[i].wd);
    cudnnDestroyConvolutionDescriptor(cases[i].conv);
    if (cases[i].dxd) cudnnDestroyTensorDescriptor(cases[i].dxd);
    cudaFree(cases[i].x); cudaFree(cases[i].w); cudaFree(cases[i].y);
    cudaFree(cases[i].dy); cudaFree(cases[i].dx);
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  printf(failed ? "GRAPH FAIL\n" : "GRAPH ALL PASS\n");
  return failed ? 1 : 0;
}