#include <cudnn.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSERT(condition) do { \
  if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    exit(1); \
  } \
} while (0)

#define CUDA(call) do { \
  cudaError_t status = (call); \
  if (status != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
    exit(1); \
  } \
} while (0)

#define DNN(call) do { \
  cudnnStatus_t status = (call); \
  if (status != CUDNN_STATUS_SUCCESS) { \
    fprintf(stderr, "%s: %s (%d)\n", #call, cudnnGetErrorString(status), status); \
    exit(1); \
  } \
} while (0)

enum { T = 3, B = 2, I = 5, H = 4, MAX_L = 2, MAX_D = 2,
       MAX_P = MAX_L * MAX_D, MAX_F = H * MAX_D, MAX_G = 4,
       X = T * B * I, O = T * B * H * MAX_D, S = MAX_P * B * H,
       MAX_W = 1024 };

static const int case_lengths[B] = {T, T - 1};
static const float padding_fill = -3.5f;

static uint32_t gate_count(cudnnRNNMode_t mode) {
  if (mode == CUDNN_LSTM) return 4;
  if (mode == CUDNN_GRU) return 3;
  return 1;
}

static uint32_t layer_weight_elements(cudnnRNNMode_t mode, int layer, int D) {
  const uint32_t g = gate_count(mode);
  const uint32_t f = layer == 0 ? (uint32_t)I : (uint32_t)(H * D);
  return g * H * f + g * H * (uint32_t)H + 2u * g * H;
}

static uint32_t total_weight_elements(cudnnRNNMode_t mode, int L, int D) {
  uint32_t total = 0;
  for (int layer = 0; layer < L; ++layer)
    total += (uint32_t)D * layer_weight_elements(mode, layer, D);
  return total;
}

static uint32_t weight_offset(cudnnRNNMode_t mode, int L, int D,
                              uint32_t pseudo) {
  (void)L;
  uint32_t offset = 0;
  const uint32_t layer = pseudo / (uint32_t)D;
  for (uint32_t index = 0; index < layer; ++index)
    offset += (uint32_t)D * layer_weight_elements(mode, (int)index, D);
  return offset +
         (pseudo % (uint32_t)D) * layer_weight_elements(mode, (int)layer, D);
}

static uint32_t rng_state = 0x12345678u;
static float rng_next(float amplitude) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return ((float)(int32_t)(rng_state >> 8) / 8388608.0f) * amplitude;
}

static float sigmoidf_exact(float x) { return 1.0f / (1.0f + expf(-x)); }

typedef struct oracle_storage {
  float lout[MAX_L][T][B][MAX_F];
  float h[MAX_P][T][B][H];
  float c[MAX_P][T][B][H];
  float gates[MAX_P][T][B][MAX_G][H];
} oracle_storage;

static void cpu_forward(cudnnRNNMode_t mode, int L, int D, const float *x,
                        const float *w, const int *lengths,
                        const float *hx, const float *cx,
                        oracle_storage *s, float *y, float *hy, float *cy) {
  const uint32_t g = gate_count(mode);
  memset(s, 0, sizeof(*s));
  memset(y, 0, sizeof(float) * T * B * H * D);
  memset(hy, 0, sizeof(float) * S);
  memset(cy, 0, sizeof(float) * S);
  for (int layer = 0; layer < L; ++layer) {
    const uint32_t f = (uint32_t)(layer == 0 ? I : H * D);
    for (int d = 0; d < D; ++d) {
      const uint32_t p = (uint32_t)(layer * D + d);
      const uint32_t base = weight_offset(mode, L, D, p);
      const float *wih = w + base;
      const float *whh = wih + g * H * f;
      const float *bih = whh + g * H * H;
      const float *bhh = bih + g * H;
      for (int b = 0; b < B; ++b) {
        const int len = lengths[b];
        float hp[H], cp[H];
        for (int h = 0; h < H; ++h) {
          hp[h] = hx[(p * B + b) * H + h];
          cp[h] = mode == CUDNN_LSTM ? cx[(p * B + b) * H + h] : 0.0f;
          hy[(p * B + b) * H + h] = hp[h];
          if (mode == CUDNN_LSTM)
            cy[(p * B + b) * H + h] = cp[h];
        }
        for (int t = 0; t < T; ++t) {
          if (t >= len) {
            for (int h = 0; h < H; ++h) {
              s->lout[layer][t][b][d * H + h] = padding_fill;
              s->h[p][t][b][h] = padding_fill;
              for (uint32_t gg = 0; gg < MAX_G; ++gg)
                s->gates[p][t][b][gg][h] = 0.0f;
            }
          }
        }
        for (int step = 0; step < len; ++step) {
          const int t = d == 0 ? step : len - 1 - step;
          const float *xin =
              layer == 0 ? x + ((size_t)t * B + b) * I
                         : &s->lout[layer - 1][t][b][0];
          float ax[MAX_G][H], ah[MAX_G][H];
          for (uint32_t gg = 0; gg < g; ++gg)
            for (int h = 0; h < H; ++h) {
              float vx = bih[gg * H + h];
              float vh = bhh[gg * H + h];
              for (uint32_t j = 0; j < f; ++j)
                vx += wih[(gg * H + h) * f + j] * xin[j];
              for (int j = 0; j < H; ++j)
                vh += whh[(gg * H + h) * H + j] * hp[j];
              ax[gg][h] = vx;
              ah[gg][h] = vh;
            }
          for (int h = 0; h < H; ++h) {
            float ht;
            if (mode == CUDNN_LSTM) {
              const float ig = sigmoidf_exact(ax[0][h] + ah[0][h]);
              const float fg = sigmoidf_exact(ax[1][h] + ah[1][h]);
              const float cg = tanhf(ax[2][h] + ah[2][h]);
              const float og = sigmoidf_exact(ax[3][h] + ah[3][h]);
              const float ct = fg * cp[h] + ig * cg;
              ht = og * tanhf(ct);
              cp[h] = ct;
              s->c[p][t][b][h] = ct;
              s->gates[p][t][b][0][h] = ig;
              s->gates[p][t][b][1][h] = fg;
              s->gates[p][t][b][2][h] = cg;
              s->gates[p][t][b][3][h] = og;
            } else if (mode == CUDNN_GRU) {
              const float rg = sigmoidf_exact(ax[0][h] + ah[0][h]);
              const float zg = sigmoidf_exact(ax[1][h] + ah[1][h]);
              const float u2 = ah[2][h];
              const float ng = tanhf(ax[2][h] + rg * u2);
              ht = (1.0f - zg) * ng + zg * hp[h];
              s->gates[p][t][b][0][h] = rg;
              s->gates[p][t][b][1][h] = zg;
              s->gates[p][t][b][2][h] = ng;
              s->gates[p][t][b][3][h] = u2;
            } else {
              const float pre = ax[0][h] + ah[0][h];
              ht = mode == CUDNN_RNN_TANH ? tanhf(pre)
                                          : (pre > 0.0f ? pre : 0.0f);
            }
            hp[h] = ht;
            s->h[p][t][b][h] = ht;
            s->lout[layer][t][b][d * H + h] = ht;
          }
        }
        if (len > 0) {
          const int final_t = d == 0 ? len - 1 : 0;
          for (int h = 0; h < H; ++h) {
            hy[(p * B + b) * H + h] = s->h[p][final_t][b][h];
            if (mode == CUDNN_LSTM)
              cy[(p * B + b) * H + h] = s->c[p][final_t][b][h];
          }
        }
      }
    }
  }
  for (int t = 0; t < T; ++t)
    for (int b = 0; b < B; ++b)
      for (int d = 0; d < D; ++d)
        for (int h = 0; h < H; ++h)
          y[(t * B + b) * H * D + d * H + h] =
              s->lout[L - 1][t][b][d * H + h];
}

static void cpu_backward(cudnnRNNMode_t mode, int L, int D, const float *x,
                         const float *w, const int *lengths, const float *hx,
                         const float *cx, const oracle_storage *s,
                         const float *dy, const float *dhy, const float *dcy,
                         float *dx, float *dhx, float *dcx, float *dw) {
  const uint32_t g = gate_count(mode);
  const uint32_t total = total_weight_elements(mode, L, D);
  memset(dx, 0, sizeof(float) * X);
  memset(dhx, 0, sizeof(float) * S);
  memset(dcx, 0, sizeof(float) * S);
  memset(dw, 0, sizeof(float) * total);
  float gnext[T][B][MAX_F], gcur[T][B][MAX_F];
  memset(gnext, 0, sizeof(gnext));
  for (int t = 0; t < T; ++t)
    for (int b = 0; b < B; ++b)
      for (int d = 0; d < D; ++d)
        for (int h = 0; h < H; ++h)
          gnext[t][b][d * H + h] = dy[(t * B + b) * H * D + d * H + h];
  for (int layer = L - 1; layer >= 0; --layer) {
    const uint32_t f = (uint32_t)(layer == 0 ? I : H * D);
    memset(gcur, 0, sizeof(gcur));
    for (int d = 0; d < D; ++d) {
      const uint32_t p = (uint32_t)(layer * D + d);
      const uint32_t base = weight_offset(mode, L, D, p);
      const float *wih = w + base;
      const float *whh = wih + g * H * f;
      float *dWih = dw + base;
      float *dWhh = dWih + g * H * f;
      float *dbih = dWhh + g * H * H;
      float *dbhh = dbih + g * H;
      for (int b = 0; b < B; ++b) {
        const int len = lengths[b];
        if (len == 0) {
          for (int h = 0; h < H; ++h) {
            dhx[(p * B + b) * H + h] = dhy[(p * B + b) * H + h];
            if (mode == CUDNN_LSTM)
              dcx[(p * B + b) * H + h] = dcy[(p * B + b) * H + h];
          }
          continue;
        }
        float dhcarry[H] = {0}, dccarry[H] = {0};
        for (int step = 0; step < len; ++step) {
          const int t = d == 0 ? len - 1 - step : step;
          const int tprev = d == 0 ? t - 1 : t + 1;
          const int first_step = (d == 0 ? t == 0 : t + 1 == len);
          const int final_step = (d == 0 ? t + 1 == len : t == 0);
          float dh[H], delta_ih[MAX_G][H], delta_hh[MAX_G][H];
          for (int h = 0; h < H; ++h)
            dh[h] = dhcarry[h] + gnext[t][b][d * H + h] +
                    (final_step ? dhy[(p * B + b) * H + h] : 0.0f);
          float hprev[H];
          for (int h = 0; h < H; ++h)
            hprev[h] = first_step
                           ? hx[(p * B + b) * H + h]
                           : s->h[p][tprev][b][h];
          for (int h = 0; h < H; ++h) {
            const float cprev = first_step
                                    ? cx[(p * B + b) * H + h]
                                    : s->c[p][tprev][b][h];
            if (mode == CUDNN_LSTM) {
              const float ig = s->gates[p][t][b][0][h];
              const float fg = s->gates[p][t][b][1][h];
              const float cg = s->gates[p][t][b][2][h];
              const float og = s->gates[p][t][b][3][h];
              const float ct = s->c[p][t][b][h];
              const float th = tanhf(ct);
              const float dct = dh[h] * og * (1.0f - th * th) + dccarry[h] +
                                (final_step ? dcy[(p * B + b) * H + h]
                                            : 0.0f);
              const float d_o = dh[h] * th * og * (1.0f - og);
              const float d_i = dct * cg * ig * (1.0f - ig);
              const float d_f = dct * cprev * fg * (1.0f - fg);
              const float d_c = dct * ig * (1.0f - cg * cg);
              dccarry[h] = dct * fg;
              delta_ih[0][h] = d_i;
              delta_ih[1][h] = d_f;
              delta_ih[2][h] = d_c;
              delta_ih[3][h] = d_o;
              for (uint32_t gg = 0; gg < 4; ++gg)
                delta_hh[gg][h] = delta_ih[gg][h];
            } else if (mode == CUDNN_GRU) {
              const float rg = s->gates[p][t][b][0][h];
              const float zg = s->gates[p][t][b][1][h];
              const float ng = s->gates[p][t][b][2][h];
              const float u2 = s->gates[p][t][b][3][h];
              const float d_z = dh[h] * (hprev[h] - ng) * zg * (1.0f - zg);
              const float d_n = dh[h] * (1.0f - zg) * (1.0f - ng * ng);
              const float d_u2 = d_n * rg;
              const float d_r = d_n * u2 * rg * (1.0f - rg);
              delta_ih[0][h] = d_r;
              delta_ih[1][h] = d_z;
              delta_ih[2][h] = d_n;
              delta_hh[0][h] = d_r;
              delta_hh[1][h] = d_z;
              delta_hh[2][h] = d_u2;
              dccarry[h] = 0.0f;
            } else {
              const float ht = s->h[p][t][b][h];
              const float dpre =
                  dh[h] * (mode == CUDNN_RNN_TANH ? 1.0f - ht * ht
                                                 : (ht > 0.0f ? 1.0f : 0.0f));
              delta_ih[0][h] = dpre;
              delta_hh[0][h] = dpre;
              dccarry[h] = 0.0f;
            }
          }
          const float *inp =
              layer == 0 ? x + ((size_t)t * B + b) * I
                         : &s->lout[layer - 1][t][b][0];
          for (uint32_t gg = 0; gg < g; ++gg)
            for (int j = 0; j < H; ++j) {
              const float d_ih = delta_ih[gg][j];
              const float d_hh = delta_hh[gg][j];
              const uint32_t row = gg * H + (uint32_t)j;
              dbih[row] += d_ih;
              dbhh[row] += d_hh;
              for (uint32_t fi = 0; fi < f; ++fi) {
                dWih[row * f + fi] += d_ih * inp[fi];
                gcur[t][b][fi] += d_ih * wih[row * f + fi];
              }
              for (int k = 0; k < H; ++k)
                dWhh[row * H + k] += d_hh * hprev[k];
            }
          for (int k = 0; k < H; ++k) {
            float gh = mode == CUDNN_GRU ? dh[k] * s->gates[p][t][b][1][k]
                                         : 0.0f;
            for (uint32_t gg = 0; gg < g; ++gg)
              for (int j = 0; j < H; ++j)
                gh += delta_hh[gg][j] * whh[(gg * H + (uint32_t)j) * H + k];
            dhcarry[k] = gh;
          }
        }
        for (int h = 0; h < H; ++h) {
          dhx[(p * B + b) * H + h] = dhcarry[h];
          if (mode == CUDNN_LSTM)
            dcx[(p * B + b) * H + h] = dccarry[h];
        }
      }
    }
    if (layer == 0) {
      for (int t = 0; t < T; ++t)
        for (int b = 0; b < B; ++b)
          for (int fi = 0; fi < I; ++fi)
            dx[(t * B + b) * I + fi] = gcur[t][b][fi];
    } else {
      for (int t = 0; t < T; ++t)
        for (int b = 0; b < B; ++b)
          for (int fi = 0; fi < H * D; ++fi)
            gnext[t][b][fi] = gcur[t][b][fi];
    }
  }
}

static void *device_buffer(size_t bytes, const void *values) {
  void *pointer = NULL;
  CUDA(cudaMalloc(&pointer, bytes));
  if (values)
    CUDA(cudaMemcpy(pointer, values, bytes, cudaMemcpyHostToDevice));
  return pointer;
}

static void check_values(const char *label, const void *device,
                         const float *expected, size_t count) {
  float *actual = malloc(count * sizeof(float));
  ASSERT(actual);
  CUDA(cudaMemcpy(actual, device, count * sizeof(float),
                  cudaMemcpyDeviceToHost));
  for (size_t index = 0; index < count; ++index) {
    const float tolerance =
        2.0e-4f + 2.0e-4f * fabsf(expected[index]);
    if (!isfinite(actual[index]) ||
        fabsf(actual[index] - expected[index]) > tolerance) {
      fprintf(stderr, "%s[%zu] got %.9g expected %.9g\n", label, index,
              actual[index], expected[index]);
      exit(1);
    }
  }
  free(actual);
}

static void run_case(cudnnRNNMode_t mode, cudnnRNNAlgo_t algo, int L, int D,
                     const char *label) {
  const uint32_t g = gate_count(mode);
  const uint32_t P = (uint32_t)(L * D);
  const uint32_t total = total_weight_elements(mode, L, D);
  ASSERT(total <= MAX_W);
  rng_state = 0x9e3779b9u ^ ((uint32_t)mode << 8) ^ (uint32_t)(L * 16 + D);
  float weights[MAX_W], seed[MAX_W], expected_dw[MAX_W];
  float x[X], hx[S], cx[S], dy[O], dhy[S], dcy[S];
  float oracle_y[O], oracle_hy[S], oracle_cy[S];
  float oracle_dx[X], oracle_dhx[S], oracle_dcx[S];
  float oracle_dw[MAX_W];
  float actual_hy[S] = {0}, actual_cy[S] = {0};
  oracle_storage storage;
  for (uint32_t k = 0; k < total; ++k) {
    weights[k] = rng_next(0.35f);
    seed[k] = 0.125f;
  }
  for (int k = 0; k < X; ++k) x[k] = rng_next(0.5f);
  for (uint32_t k = 0; k < (uint32_t)(P * B * H); ++k) {
    hx[k] = rng_next(0.4f);
    cx[k] = rng_next(0.4f);
    dhy[k] = rng_next(0.3f);
    dcy[k] = rng_next(0.3f);
  }
  for (int k = 0; k < T * B * H * D; ++k) dy[k] = rng_next(0.4f);
  cpu_forward(mode, L, D, x, weights, case_lengths, hx, cx, &storage,
              oracle_y, oracle_hy, oracle_cy);
  cpu_backward(mode, L, D, x, weights, case_lengths, hx, cx, &storage, dy,
               dhy, dcy, oracle_dx, oracle_dhx, oracle_dcx, oracle_dw);

  cudaStream_t stream = NULL;
  cudnnHandle_t handle = NULL;
  cudnnDropoutDescriptor_t dropout = NULL;
  cudnnRNNDescriptor_t rnn = NULL;
  cudnnRNNDataDescriptor_t x_desc = NULL, y_desc = NULL;
  cudnnTensorDescriptor_t state = NULL;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DNN(cudnnCreate(&handle));
  DNN(cudnnSetStream(handle, stream));
  DNN(cudnnCreateDropoutDescriptor(&dropout));
  DNN(cudnnSetDropoutDescriptor(dropout, handle, 0.0f, NULL, 0, 7));
  DNN(cudnnCreateRNNDescriptor(&rnn));
  DNN(cudnnSetRNNDescriptor_v8(
      rnn, algo, mode, CUDNN_RNN_DOUBLE_BIAS,
      D == 2 ? CUDNN_BIDIRECTIONAL : CUDNN_UNIDIRECTIONAL,
      CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH,
      I, H, H, L, dropout, CUDNN_RNN_PADDED_IO_ENABLED));
  DNN(cudnnCreateRNNDataDescriptor(&x_desc));
  DNN(cudnnCreateRNNDataDescriptor(&y_desc));
  DNN(cudnnSetRNNDataDescriptor(x_desc, CUDNN_DATA_FLOAT,
                                CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B,
                                I, case_lengths, NULL));
  float padding = padding_fill;
  DNN(cudnnSetRNNDataDescriptor(y_desc, CUDNN_DATA_FLOAT,
                                CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, T, B,
                                H * D, case_lengths, &padding));
  DNN(cudnnCreateTensorDescriptor(&state));
  const int dims[5] = {(int)P, B, H, 1, 1};
  const int strides[5] = {B * H, H, 1, 1, 1};
  DNN(cudnnSetTensorNdDescriptor(state, CUDNN_DATA_FLOAT, 5, dims, strides));

  size_t weight_bytes = 0, workspace_bytes = 0, reserve_bytes = 0;
  DNN(cudnnGetRNNWeightSpaceSize(handle, rnn, &weight_bytes));
  ASSERT(weight_bytes == (size_t)total * sizeof(float));
  DNN(cudnnGetRNNTempSpaceSizes(handle, rnn, CUDNN_FWD_MODE_TRAINING, x_desc,
                                &workspace_bytes, &reserve_bytes));
  ASSERT(workspace_bytes > 0 && reserve_bytes > 0);
  size_t inference_workspace = 0, inference_reserve = 12345;
  DNN(cudnnGetRNNTempSpaceSizes(handle, rnn, CUDNN_FWD_MODE_INFERENCE, x_desc,
                                &inference_workspace, &inference_reserve));
  ASSERT(inference_workspace > 0 && inference_reserve == 0);
  size_t queried_workspace = 0;
  DNN(cudnnGetRNNTempSpaceSizes(handle, rnn, CUDNN_FWD_MODE_TRAINING, x_desc,
                                &queried_workspace, NULL));
  ASSERT(queried_workspace == workspace_bytes);

  void *dev_x = device_buffer(sizeof(x), x);
  void *dev_hx = device_buffer(sizeof(float) * S, hx);
  void *dev_cx = device_buffer(sizeof(float) * S, cx);
  void *dev_lengths = device_buffer(sizeof(case_lengths), case_lengths);
  void *dev_weights = device_buffer(weight_bytes, weights);
  void *dev_y = device_buffer(sizeof(float) * O, NULL);
  void *dev_hy = device_buffer(sizeof(actual_hy), NULL);
  void *dev_cy = device_buffer(sizeof(actual_cy), NULL);
  void *dev_dy = device_buffer(sizeof(dy), dy);
  void *dev_dhy = device_buffer(sizeof(float) * S, dhy);
  void *dev_dcy = device_buffer(sizeof(float) * S, dcy);
  void *dev_dx = device_buffer(sizeof(float) * X, NULL);
  void *dev_dhx = device_buffer(sizeof(float) * S, NULL);
  void *dev_dcx = device_buffer(sizeof(float) * S, NULL);
  void *dev_dw = device_buffer(weight_bytes, seed);
  void *dev_work = device_buffer(workspace_bytes, NULL);
  void *dev_reserve = device_buffer(reserve_bytes, NULL);

  /* Weight pointers must follow the contiguous per-pseudo-layer layout. */
  for (uint32_t p = 0; p < P; ++p) {
    const uint32_t layer = p / (uint32_t)D;
    const uint32_t f = (uint32_t)(layer == 0 ? I : H * D);
    const uint32_t base = weight_offset(mode, L, D, p);
    for (uint32_t linear = 0; linear < 2u * g; ++linear) {
      cudnnTensorDescriptor_t matrix_desc = NULL, bias_desc = NULL;
      void *matrix = NULL, *bias = NULL;
      DNN(cudnnCreateTensorDescriptor(&matrix_desc));
      DNN(cudnnCreateTensorDescriptor(&bias_desc));
      DNN(cudnnGetRNNWeightParams(handle, rnn, (int32_t)p, weight_bytes,
                                  dev_weights, (int32_t)linear, matrix_desc,
                                  &matrix, bias_desc, &bias));
      cudnnDataType_t data_type = (cudnnDataType_t)-1;
      int rank = 0, matrix_dims[3] = {0}, matrix_strides[3] = {0};
      int bias_dims[3] = {0}, bias_strides[3] = {0};
      DNN(cudnnGetTensorNdDescriptor(matrix_desc, 3, &data_type, &rank,
                                     matrix_dims, matrix_strides));
      ASSERT(rank == 3 && matrix_dims[0] == 1 && matrix_dims[1] == H &&
             matrix_dims[2] == (int)(linear < g ? f : H));
      DNN(cudnnGetTensorNdDescriptor(bias_desc, 3, &data_type, &rank,
                                     bias_dims, bias_strides));
      ASSERT(rank == 3 && bias_dims[0] == 1 && bias_dims[1] == 1 &&
             bias_dims[2] == H);
      const uint32_t matrix_offset =
          base + (linear < g ? linear * H * f
                             : g * H * f + (linear - g) * H * H);
      const uint32_t bias_offset = base + g * H * f + g * H * H + linear * H;
      ASSERT(matrix == (void *)((float *)dev_weights + matrix_offset));
      ASSERT(bias == (void *)((float *)dev_weights + bias_offset));
      DNN(cudnnDestroyTensorDescriptor(matrix_desc));
      DNN(cudnnDestroyTensorDescriptor(bias_desc));
    }
  }

  DNN(cudnnRNNForward(handle, rnn, CUDNN_FWD_MODE_TRAINING, NULL, x_desc,
                      dev_x, y_desc, dev_y, state, dev_hx, dev_hy, state,
                      dev_cx, dev_cy, weight_bytes, dev_weights,
                      workspace_bytes, dev_work, reserve_bytes, dev_reserve));
  CUDA(cudaStreamSynchronize(stream));
  check_values("y", dev_y, oracle_y, (size_t)T * B * H * D);
  check_values("hy", dev_hy, oracle_hy, (size_t)P * B * H);
  if (mode == CUDNN_LSTM)
    check_values("cy", dev_cy, oracle_cy, (size_t)P * B * H);

  DNN(cudnnRNNBackwardData_v8(
      handle, rnn, NULL, y_desc, dev_y, dev_dy, x_desc, dev_dx, state, dev_hx,
      dev_dhy, dev_dhx, mode == CUDNN_LSTM ? state : NULL,
      mode == CUDNN_LSTM ? dev_cx : NULL,
      mode == CUDNN_LSTM ? dev_dcy : NULL,
      mode == CUDNN_LSTM ? dev_dcx : NULL, weight_bytes, dev_weights,
      workspace_bytes, dev_work, reserve_bytes, dev_reserve));
  CUDA(cudaStreamSynchronize(stream));
  check_values("dx", dev_dx, oracle_dx, X);
  check_values("dhx", dev_dhx, oracle_dhx, (size_t)P * B * H);
  if (mode == CUDNN_LSTM)
    check_values("dcx", dev_dcx, oracle_dcx, (size_t)P * B * H);

  DNN(cudnnRNNBackwardWeights_v8(
      handle, rnn, CUDNN_WGRAD_MODE_ADD, NULL, x_desc, dev_x, state, dev_hx,
      y_desc, dev_y, weight_bytes, dev_dw, workspace_bytes, dev_work,
      reserve_bytes, dev_reserve));
  CUDA(cudaStreamSynchronize(stream));
  for (uint32_t k = 0; k < total; ++k)
    expected_dw[k] = seed[k] + oracle_dw[k];
  check_values("dweights ADD", dev_dw, expected_dw, total);

  DNN(cudnnRNNBackwardWeights_v8(
      handle, rnn, CUDNN_WGRAD_MODE_SET, NULL, x_desc, dev_x, state, dev_hx,
      y_desc, dev_y, weight_bytes, dev_dw, workspace_bytes, dev_work,
      reserve_bytes, dev_reserve));
  CUDA(cudaStreamSynchronize(stream));
  check_values("dweights SET", dev_dw, oracle_dw, total);

  (void)dev_lengths;
  void *allocations[] = {dev_x, dev_hx, dev_cx, dev_lengths, dev_weights,
                         dev_y, dev_hy, dev_cy, dev_dy, dev_dhy, dev_dcy,
                         dev_dx, dev_dhx, dev_dcx, dev_dw, dev_work,
                         dev_reserve};
  for (size_t index = 0; index < sizeof(allocations) / sizeof(allocations[0]);
       ++index)
    CUDA(cudaFree(allocations[index]));
  DNN(cudnnDestroyTensorDescriptor(state));
  DNN(cudnnDestroyRNNDataDescriptor(x_desc));
  DNN(cudnnDestroyRNNDataDescriptor(y_desc));
  DNN(cudnnDestroyRNNDescriptor(rnn));
  DNN(cudnnDestroyDropoutDescriptor(dropout));
  DNN(cudnnDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  printf("PASS cuDNN %s cells FP32 forward/backward\n", label);
}

int main(void) {
  run_case(CUDNN_LSTM, CUDNN_RNN_ALGO_STANDARD, 2, 2, "LSTM 2-layer bi");
  run_case(CUDNN_GRU, CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H, 2, 2,
           "GRU 2-layer bi");
  run_case(CUDNN_RNN_TANH, CUDNN_RNN_ALGO_PERSIST_STATIC, 2, 2,
           "TANH 2-layer bi");
  run_case(CUDNN_RNN_RELU, CUDNN_RNN_ALGO_STANDARD, 2, 2, "RELU 2-layer bi");
  run_case(CUDNN_GRU, CUDNN_RNN_ALGO_STANDARD, 1, 1, "GRU 1-layer uni");
  run_case(CUDNN_RNN_RELU, CUDNN_RNN_ALGO_STANDARD, 1, 1, "RELU 1-layer uni");
  run_case(CUDNN_LSTM, CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H, 1, 2,
           "LSTM 1-layer bi");
  return 0;
}
