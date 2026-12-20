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
  fprintf(stderr, "cuda failed %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
  exit(2); } } while (0)

static uint16_t enc16(cudnnDataType_t t, float v) {
  if (t == CUDNN_DATA_HALF) {
    _Float16 h = (_Float16)v; uint16_t u; memcpy(&u, &h, 2); return u;
  }
  uint32_t u; memcpy(&u, &v, 4);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static void fill_dev(void *dev, size_t n, cudnnDataType_t t, int seed) {
  size_t es = t == CUDNN_DATA_FLOAT ? 4 : 2;
  char *buf = calloc(n, es);
  for (size_t i = 0; i < n; ++i) {
    float v = (float)((int)((i * 29u + (unsigned)seed * 13u) % 17u) - 8) * 0.025f;
    if (t == CUDNN_DATA_FLOAT) ((float *)buf)[i] = v;
    else ((uint16_t *)buf)[i] = enc16(t, v);
  }
  CU(cudaMemcpy(dev, buf, n * es, cudaMemcpyHostToDevice));
  free(buf);
}

typedef struct {
  cudnnTensorDescriptor_t xd, yd;
  cudnnFilterDescriptor_t dwd;
  cudnnConvolutionDescriptor_t conv;
  void *x, *dy, *dw;
  size_t xcount, dycount, dwcount, es;
  cudnnDataType_t type;
  int ok;
} Case;

static Case make_case(cudnnDataType_t type, int n, int c, int h, int w, int k,
                      int fh, int fw, int sh, int sw, int ph, int pw, int dh,
                      int dwd, int g) {
  Case z; memset(&z, 0, sizeof(z)); z.type = type;
  int oh = (h + 2 * ph - dh * (fh - 1) - 1) / sh + 1;
  int ow = (w + 2 * pw - dwd * (fw - 1) - 1) / sw + 1;
  int cpg = c / g;
  z.es = type == CUDNN_DATA_FLOAT ? 4 : 2;
  z.xcount = (size_t)n * c * h * w;
  z.dycount = (size_t)n * k * oh * ow;
  z.dwcount = (size_t)k * cpg * fh * fw;
  CK(cudnnCreateTensorDescriptor(&z.xd));
  CK(cudnnCreateTensorDescriptor(&z.yd));
  CK(cudnnCreateFilterDescriptor(&z.dwd));
  CK(cudnnCreateConvolutionDescriptor(&z.conv));
  CK(cudnnSetTensor4dDescriptor(z.xd, CUDNN_TENSOR_NCHW, type, n, c, h, w));
  CK(cudnnSetTensor4dDescriptor(z.yd, CUDNN_TENSOR_NCHW, type, n, k, oh, ow));
  CK(cudnnSetFilter4dDescriptor(z.dwd, type, CUDNN_TENSOR_NCHW, k, cpg, fh, fw));
  CK(cudnnSetConvolution2dDescriptor(z.conv, ph, pw, sh, sw, dh, dwd,
                                     CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CK(cudnnSetConvolutionGroupCount(z.conv, g));
  CU(cudaMalloc(&z.x, z.xcount * z.es));
  CU(cudaMalloc(&z.dy, z.dycount * z.es));
  CU(cudaMalloc(&z.dw, z.dwcount * z.es));
  fill_dev(z.x, z.xcount, type, 1);
  fill_dev(z.dy, z.dycount, type, 2);
  CU(cudaMemset(z.dw, 0, z.dwcount * z.es));
  z.ok = 1;
  return z;
}

static void run_case(cudnnHandle_t h, Case *c) {
  const float a = 1.0f, b = 0.0f;
  CK(cudnnConvolutionBackwardFilter(h, &a, c->xd, c->x, c->yd, c->dy, c->conv,
                                    CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, NULL, 0,
                                    &b, c->dwd, c->dw));
}

int main(void) {
  cudnnHandle_t h = NULL;
  CK(cudnnCreate(&h));
  cudaStream_t stream;
  CU(cudaStreamCreate(&stream));
  CK(cudnnSetStream(h, (cudaStream_t)stream));
  Case cases[5] = {
    make_case(CUDNN_DATA_HALF, 2, 16, 13, 17, 32, 3, 3, 2, 2, 1, 1, 1, 1, 2),
    make_case(CUDNN_DATA_HALF, 1, 8, 17, 19, 8, 3, 3, 1, 1, 1, 1, 1, 1, 8),
    make_case(CUDNN_DATA_FLOAT, 1, 4, 9, 11, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1),
    make_case(CUDNN_DATA_BFLOAT16, 2, 8, 8, 9, 32, 3, 3, 2, 2, 1, 1, 1, 1, 2),
    make_case(CUDNN_DATA_HALF, 2, 8, 1, 41, 16, 1, 7, 1, 2, 0, 3, 1, 1, 1),
  };
  for (int i = 0; i < 5; ++i) run_case(h, &cases[i]);
  CU(cudaStreamSynchronize(stream));
  uint16_t *ref[5];
  for (int i = 0; i < 5; ++i) {
    ref[i] = (uint16_t *)malloc(cases[i].dwcount * cases[i].es);
    CU(cudaMemcpy(ref[i], cases[i].dw, cases[i].dwcount * cases[i].es,
                  cudaMemcpyDeviceToHost));
    CU(cudaMemset(cases[i].dw, 0, cases[i].dwcount * cases[i].es));
  }
  CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < 5; ++i) run_case(h, &cases[i]);
  cudaGraph_t graph = NULL;
  CU(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec = NULL;
  CU(cudaGraphInstantiate(&exec, graph, 0));
  for (int rep = 0; rep < 2; ++rep) {
    CU(cudaGraphLaunch(exec, stream));
    CU(cudaStreamSynchronize(stream));
  }
  int failed = 0;
  for (int i = 0; i < 5; ++i) {
    uint16_t *got = (uint16_t *)malloc(cases[i].dwcount * cases[i].es);
    CU(cudaMemcpy(got, cases[i].dw, cases[i].dwcount * cases[i].es,
                  cudaMemcpyDeviceToHost));
    int diff = 0, first = -1;
    for (size_t j = 0; j < cases[i].dwcount * cases[i].es / 2; ++j) {
      if (ref[i][j] != got[j]) { if (first < 0) first = (int)j; ++diff; }
    }
    printf("%s bwd graph case %d: %s (words=%zu diff_bits=%d first=%d)\n",
           diff ? "FAIL" : "PASS", i, diff ? "bit mismatch" : "bit exact",
           cases[i].dwcount * cases[i].es / 2, diff, first);
    if (diff) failed++;
    free(got); free(ref[i]);
    cudnnDestroyTensorDescriptor(cases[i].xd);
    cudnnDestroyTensorDescriptor(cases[i].yd);
    cudnnDestroyFilterDescriptor(cases[i].dwd);
    cudnnDestroyConvolutionDescriptor(cases[i].conv);
    cudaFree(cases[i].x); cudaFree(cases[i].dy); cudaFree(cases[i].dw);
  }
  CK(cudnnSetStream(h, NULL));
  CK(cudnnDestroy(h));
  CU(cudaStreamDestroy(stream));
  cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
  printf(failed ? "BWD GRAPH FAIL\n" : "BWD GRAPH ALL PASS\n");
  return failed ? 1 : 0;
}
