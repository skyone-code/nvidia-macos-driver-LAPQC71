#include "conv2d_device.h"

template <uint32_t Type, bool Strided, uint32_t Destination = Type>
NVK_DEVICE_INLINE void conv_forward(const nvk_cudnn_conv2d_params &params,
                                   const uint32_t xs[4], const uint32_t ws[4],
                                   const uint32_t ys[4])
{
    // Host validation caps every tensor and the output at UINT32_MAX elements.
    // Keep flat-index division in 32 bits to avoid an LLVM __cuda_sm20_div_u64
    // helper (and its text relocations), while retaining 64-bit address math.
    const uint32_t output_index =
        (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
    const uint32_t output_count =
        (uint32_t)params.n * (uint32_t)params.k *
        (uint32_t)params.out_h * (uint32_t)params.out_w;
    if (output_index >= output_count)
        return;

    const uint32_t out_w = (uint32_t)params.out_w;
    const uint32_t out_h = (uint32_t)params.out_h;
    const uint32_t out_k = (uint32_t)params.k;
    const int32_t output_x = (int32_t)(output_index % out_w);
    uint32_t remaining = output_index / out_w;
    const int32_t output_y = (int32_t)(remaining % out_h);
    remaining /= out_h;
    const int32_t output_channel = (int32_t)(remaining % out_k);
    const int32_t batch = (int32_t)(remaining / out_k);

    const int32_t output_channels_per_group = params.k / params.groups;
    const int32_t input_channels_per_group = params.c / params.groups;
    const int32_t group = output_channel / output_channels_per_group;

    float sum = 0.0f;

    for (int32_t channel_in_group = 0;
         channel_in_group < input_channels_per_group;
         ++channel_in_group) {
        const int32_t input_channel = group * input_channels_per_group + channel_in_group;
        for (int32_t filter_y = 0; filter_y < params.r; ++filter_y) {
            const int32_t input_y =
                output_y * params.stride_h - params.pad_h +
                filter_y * params.dilation_h;
            if (input_y < 0 || input_y >= params.h)
                continue;

            const int32_t weight_y =
                params.mode == 0 ? filter_y : params.r - 1 - filter_y;
            for (int32_t filter_x = 0; filter_x < params.s; ++filter_x) {
                const int32_t input_x =
                    output_x * params.stride_w - params.pad_w +
                    filter_x * params.dilation_w;
                if (input_x < 0 || input_x >= params.width)
                    continue;

                const int32_t weight_x =
                    params.mode == 0 ? filter_x : params.s - 1 - filter_x;
                const uint64_t input_offset = conv_offset<Strided>(
                    xs, batch, input_channel, input_y, input_x, params.c,
                    params.h, params.width);
                const uint64_t filter_offset = conv_offset<Strided>(
                    ws, output_channel, channel_in_group, weight_y, weight_x,
                    input_channels_per_group, params.r, params.s);
                sum = nvk_gemm_fma(nvk_gemm_load(params.x, input_offset, Type),
                                   nvk_gemm_load(params.w, filter_offset, Type), sum);
            }
        }
    }

    const uint64_t output_offset = Strided ? conv_offset<true>(
        ys, batch, output_channel, output_y, output_x, out_k, out_h, out_w) : output_index;
    conv_store<Destination>(params.y, output_offset, sum, params.alpha, params.beta);
}

extern "C" __global__ void nvk_cudnn_conv2d_f32_v2(const nvk_cudnn_conv2d_params params)
{
    conv_forward<NVK_GEMM_TYPE_F32, false>(params, nullptr, nullptr, nullptr);
}

extern "C" __global__ void nvk_cudnn_conv2d_f32_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_F32, true>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_f16_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_F16, true>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_bf16_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_BF16, true>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_f16_f32_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_F16, true, NVK_GEMM_TYPE_F32>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_bf16_f32_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_BF16, true, NVK_GEMM_TYPE_F32>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

/* ---- 融合隐式 GEMM 的 1D 卷积（im2col 取消）-----------------------------
 * hifigan 的 k=11 卷积在 svc 里落到 (M=441088, N=64, K=704)：im2col 要写出
 * 1.24 GB 的 col 缓冲、GEMM 再读回来，这段纯搬运就比计算本身贵，实测整条
 * conv 只有 ~1.1 TF 而同一个 GEMM 形状单跑是 3.3 TF。这里把 im2col 的
 * (c, kw) 映射搬进 GEMM 的 A tile loader，直接从 x 按行 gather，省掉往返。
 * 形状约束（主机侧再核一遍）：h == 1、stride 1、dilation 1、cross-correlation、
 * group 1、NCHW fp32、n == 1。tile 128x64、BK 16、256 线程、每线程 8x4。 */
#define IGEMM_M 128
#define IGEMM_N 64
#define IGEMM_K 16

__device__ __forceinline__ void ig_lds4(const float *p, float &o0, float &o1,
                                        float &o2, float &o3) {
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %4; ld.shared.v4.f32 {%0,%1,%2,%3}, [t]; }"
               : "=f"(o0), "=f"(o1), "=f"(o2), "=f"(o3) : "l"(p));
}

/* 单输出通道 1D 卷积（hifigan / net_g 的 conv_post，N = 1）：
 * 128x64 的 GEMM tile 在 N=1 时浪费 63/64 的算力，而且每个 block 都要重读整块 A。
 * 这里按"沿 K 归约"的方式写：每个 block 负责 256 个输出位置，逐输入通道把
 * 一段 x 搬进 smem，再用 ksize 次 smem 读完成 k 个抽头，全局访存等于最小流量。 */
#define IG_NARROW_TM 256
#define IG_NARROW_SPAN 320
extern "C" __global__ void __attribute__((launch_bounds(256))) nvk_conv1d_igemm_n1(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int K, int ksize, int padw, int dilw,
    int xlen, float alpha, float beta) {
  __attribute__((shared)) float xs[IG_NARROW_SPAN];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int m0 = blockIdx.x * IG_NARROW_TM;
  const int need = IG_NARROW_TM + (ksize - 1) * dilw;
  const int C = K / ksize;
  float acc = 0.f;
  for (int c = 0; c < C; ++c) {
    for (int i = tid; i < need; i += 256) {
      const int pos = m0 + i - padw;
      xs[i] = (pos >= 0 && pos < xlen) ? x[(long)c * xlen + pos] : 0.f;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    const float *wc = w + (long)c * ksize;
    for (int kw = 0; kw < ksize; ++kw)
      acc += wc[kw] * xs[tid + kw * dilw];
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  const int m = m0 + tid;
  if (m < M) {
    float value = alpha * acc;
    if (beta != 0.f) value += beta * y[m];
    y[m] = value;
  }
}

/* 128x128 tile 版本（每线程 8x8，16x16 线程网格）：每个 k 步 4 次 v4 LDS 换 64 次 FMA，
 * 比 8x4 版本的 FMA/LDS 比高一倍；只用于 N >= 128 的卷积（hifigan 前两级、gen 主体）。 */
#define IW_M 128
#define IW_N 128
#define IW_K 16
/* ksize 特化版本：k = c*KS + kw 里 KS 是编译期常数，除/模变成乘移；并且
 * 用上 128x64 tile 的两个恒等关系：A 的 8 个元素 row 相同（256j mod 128 == 0）、
 * B 的 4 个元素 kk 相同（256j mod 16 == 0），所以每步只算一次 c/kw。
 * 取到的值和累加顺序与通用版完全一样，结果逐位相同。 */
#define IG_DB_KERNEL(NAME, KS)                                                   \
extern "C" __global__ void __attribute__((launch_bounds(256))) NAME(             \
    const float *__restrict__ x, const float *__restrict__ w,                     \
    float *__restrict__ y, int M, int N, int K, int padw, int dilw, int xlen,     \
    float alpha, float beta) {                                                    \
  __attribute__((shared)) float a_tile[2][IGEMM_K][IGEMM_M + 4];                  \
  __attribute__((shared)) float b_tile[2][IGEMM_K][IGEMM_N + 4];                  \
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;                         \
  const int row0 = blockIdx.x * IGEMM_M;                                          \
  const int col0 = blockIdx.y * IGEMM_N;                                          \
  const int thread_row = (tid / 16) * 8;                                          \
  const int thread_col = (tid % 16) * 4;                                          \
  const int nsteps = (K + IGEMM_K - 1) / IGEMM_K;                                 \
  const int ar = tid % IGEMM_M;          /* A: 8 个元素同一行 */                  \
  const int akb = tid / IGEMM_M;         /* 第 j 个元素 kk = akb + 2j */          \
  const int bk = tid % IGEMM_K;          /* B: 4 个元素同一 kk */                 \
  const int bcb = tid / IGEMM_K;         /* 第 j 个元素 col = bcb + 16j */        \
  const int row = row0 + ar;                                                      \
  const int colbase = col0 + bcb;                                                 \
  const int row_ok = (row < M);                                                   \
  const int b_ok[4] = {colbase < N, colbase + 16 < N, colbase + 32 < N, colbase + 48 < N}; \
  const long xrow = (long)row;                                                    \
  const long wcol[4] = {(long)colbase * K, (long)(colbase + 16) * K,              \
                        (long)(colbase + 32) * K, (long)(colbase + 48) * K};      \
  float sa[8], sb[4];                                                             \
  int apos[8], aok[8];                                                            \
  int binner = 0, bcc = 0, bok = 0;                                               \
  /* ---- 载入第 0 步 ---- */                                                     \
  {                                                                              \
    const int k0 = 0;                                                             \
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {                                                \
      const int inner = k0 + akb + 2 * j;                                        \
      const int c = inner / KS, kw = inner % KS;                                 \
      const int pos = (int)xrow + kw * dilw - padw;                              \
      const int ok = (inner < K) && (pos >= 0) && (pos < xlen);                  \
      sa[j] = ok ? x[(long)c * xlen + pos] : 0.f;                                \
    }                                                                            \
    binner = k0 + bk;                                                            \
    bcc = binner / KS;                                                           \
    bok = (binner < K);                                                          \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) sb[j] = (bok && b_ok[j]) ? w[wcol[j] + binner] : 0.f; \
  }                                                                              \
  _Pragma("unroll") for (int j = 0; j < 8; ++j) a_tile[0][akb + 2 * j][ar] = sa[j];                \
  _Pragma("unroll") for (int j = 0; j < 4; ++j) b_tile[0][bk][bcb + 16 * j] = sb[j];               \
  __asm__ volatile("bar.sync 0;" ::: "memory");                                               \
  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;                       \
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;                       \
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;                       \
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;                       \
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;                       \
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;                       \
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;                       \
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;                       \
  for (int step = 0; step < nsteps; ++step) {                                     \
    const int cur = step & 1, nxt = 1 - cur;                                      \
    const int more = (step + 1) < nsteps;                                         \
    if (more) {                                                                  \
      const int k0 = (step + 1) * IGEMM_K;                                        \
      _Pragma("unroll") for (int j = 0; j < 8; ++j) {                                              \
        const int inner = k0 + akb + 2 * j;                                      \
        const int c = inner / KS, kw = inner % KS;                               \
        const int pos = (int)xrow + kw * dilw - padw;                            \
        const int ok = (inner < K) && (pos >= 0) && (pos < xlen);                \
        sa[j] = ok ? x[(long)c * xlen + pos] : 0.f;                              \
      }                                                                          \
      binner = k0 + bk;                                                          \
      bcc = binner / KS;                                                         \
      bok = (binner < K);                                                        \
      _Pragma("unroll") for (int j = 0; j < 4; ++j) sb[j] = (bok && b_ok[j]) ? w[wcol[j] + binner] : 0.f; \
    }                                                                            \
    for (int kk = 0; kk < IGEMM_K; ++kk) {                                       \
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;                      \
      ig_lds4(&a_tile[cur][kk][thread_row], a0, a1, a2, a3);                     \
      ig_lds4(&a_tile[cur][kk][thread_row + 4], a4, a5, a6, a7);                 \
      ig_lds4(&b_tile[cur][kk][thread_col], b0, b1, b2, b3);                     \
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;     \
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;     \
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;     \
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;     \
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;     \
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;     \
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;     \
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;     \
    }                                                                            \
    __asm__ volatile("bar.sync 0;" ::: "memory");                                             \
    if (more) {                                                                  \
      _Pragma("unroll") for (int j = 0; j < 8; ++j) a_tile[nxt][akb + 2 * j][ar] = sa[j];           \
      _Pragma("unroll") for (int j = 0; j < 4; ++j) b_tile[nxt][bk][bcb + 16 * j] = sb[j];          \
    }                                                                            \
    __asm__ volatile("bar.sync 0;" ::: "memory");                                             \
  }                                                                              \
  {                                                                              \
    const long r0 = row0 + thread_row, c0 = col0 + thread_col;                    \
    const float a[8] = {acc00, acc10, acc20, acc30, acc40, acc50, acc60, acc70};   \
    const float b[8] = {acc01, acc11, acc21, acc31, acc41, acc51, acc61, acc71};   \
    const float c[8] = {acc02, acc12, acc22, acc32, acc42, acc52, acc62, acc72};   \
    const float d[8] = {acc03, acc13, acc23, acc33, acc43, acc53, acc63, acc73};   \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                                \
      const long rr = r0 + i;                                                    \
      if (rr >= M) continue;                                                     \
      if (c0 < N) {                                                              \
        float v0 = alpha * a[i];                                                 \
        if (beta != 0.f) v0 += beta * y[(long)c0 * M + rr];                      \
        y[(long)c0 * M + rr] = v0;                                               \
      }                                                                          \
      if (c0 + 1 < N) {                                                          \
        float v1 = alpha * b[i];                                                 \
        if (beta != 0.f) v1 += beta * y[(long)(c0 + 1) * M + rr];                \
        y[(long)(c0 + 1) * M + rr] = v1;                                         \
      }                                                                          \
      if (c0 + 2 < N) {                                                          \
        float v2 = alpha * c[i];                                                 \
        if (beta != 0.f) v2 += beta * y[(long)(c0 + 2) * M + rr];                \
        y[(long)(c0 + 2) * M + rr] = v2;                                         \
      }                                                                          \
      if (c0 + 3 < N) {                                                          \
        float v3 = alpha * d[i];                                                 \
        if (beta != 0.f) v3 += beta * y[(long)(c0 + 3) * M + rr];                \
        y[(long)(c0 + 3) * M + rr] = v3;                                         \
      }                                                                          \
    }                                                                            \
  }                                                                              \
  (void)row_ok;                                                                  \
}

IG_DB_KERNEL(nvk_conv1d_igemm_db_k3, 3)
IG_DB_KERNEL(nvk_conv1d_igemm_db_k5, 5)
IG_DB_KERNEL(nvk_conv1d_igemm_db_k7, 7)
IG_DB_KERNEL(nvk_conv1d_igemm_db_k11, 11)

/* 双缓冲版本：把 next k-step 的 A/B 全局取数先进寄存器，再算当前 smem 里的
 * tile，最后把寄存器写进另一块 smem。累加顺序与单缓冲版本完全一致（kk 升序、
 * 同一 k0 分块），所以结果逐位相同，只是把全局延迟藏到计算后面。 */
extern "C" __global__ void __attribute__((launch_bounds(256))) nvk_conv1d_igemm_db(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int N, int K, int ksize, int padw, int dilw,
    int xlen, float alpha, float beta) {
  __attribute__((shared)) float a_tile[2][IGEMM_K][IGEMM_M + 4];
  __attribute__((shared)) float b_tile[2][IGEMM_K][IGEMM_N + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * IGEMM_M;
  const int col0 = blockIdx.y * IGEMM_N;
  const int thread_row = (tid / 16) * 8;
  const int thread_col = (tid % 16) * 4;
  const int nsteps = (K + IGEMM_K - 1) / IGEMM_K;
  const int ai0 = tid, ai1 = tid + 256, ai2 = tid + 512, ai3 = tid + 768;
  const int ai4 = tid + 1024, ai5 = tid + 1280, ai6 = tid + 1536, ai7 = tid + 1792;
  const int bi0 = tid, bi1 = tid + 256, bi2 = tid + 512, bi3 = tid + 768;
  const int ar0 = ai0 % IGEMM_M, ak0 = ai0 / IGEMM_M;
  const int ar1 = ai1 % IGEMM_M, ak1 = ai1 / IGEMM_M;
  const int ar2 = ai2 % IGEMM_M, ak2 = ai2 / IGEMM_M;
  const int ar3 = ai3 % IGEMM_M, ak3 = ai3 / IGEMM_M;
  const int ar4 = ai4 % IGEMM_M, ak4 = ai4 / IGEMM_M;
  const int ar5 = ai5 % IGEMM_M, ak5 = ai5 / IGEMM_M;
  const int ar6 = ai6 % IGEMM_M, ak6 = ai6 / IGEMM_M;
  const int ar7 = ai7 % IGEMM_M, ak7 = ai7 / IGEMM_M;
  const int bk0 = bi0 % IGEMM_K, bc0 = bi0 / IGEMM_K;
  const int bk1 = bi1 % IGEMM_K, bc1 = bi1 / IGEMM_K;
  const int bk2 = bi2 % IGEMM_K, bc2 = bi2 / IGEMM_K;
  const int bk3 = bi3 % IGEMM_K, bc3 = bi3 / IGEMM_K;

#define IG_LOAD_A(ROW, KOFF, OUT)                                                \
  do {                                                                           \
    const int inner = KOFF;                                                       \
    float v = 0.f;                                                               \
    const int row = row0 + (ROW);                                                 \
    if (row < M && inner < K) {                                                   \
      const int cc = inner / ksize;                                               \
      const int kw = inner % ksize;                                               \
      const int pos = row + kw * dilw - padw;                                     \
      if (pos >= 0 && pos < xlen) v = x[(long)cc * xlen + pos];                    \
    }                                                                            \
    OUT = v;                                                                     \
  } while (0)
#define IG_LOAD_B(COFF, KOFF, OUT)                                               \
  do {                                                                           \
    const int col = col0 + (COFF), inner = (KOFF);                                \
    float v = 0.f;                                                               \
    if (col < N && inner < K) v = w[(long)col * K + inner];                       \
    OUT = v;                                                                     \
  } while (0)

  float sa0, sa1, sa2, sa3, sa4, sa5, sa6, sa7, sb0, sb1, sb2, sb3;
  IG_LOAD_A(ar0, ak0, sa0); IG_LOAD_A(ar1, ak1, sa1);
  IG_LOAD_A(ar2, ak2, sa2); IG_LOAD_A(ar3, ak3, sa3);
  IG_LOAD_A(ar4, ak4, sa4); IG_LOAD_A(ar5, ak5, sa5);
  IG_LOAD_A(ar6, ak6, sa6); IG_LOAD_A(ar7, ak7, sa7);
  IG_LOAD_B(bc0, bk0, sb0); IG_LOAD_B(bc1, bk1, sb1);
  IG_LOAD_B(bc2, bk2, sb2); IG_LOAD_B(bc3, bk3, sb3);
  a_tile[0][ak0][ar0] = sa0; a_tile[0][ak1][ar1] = sa1;
  a_tile[0][ak2][ar2] = sa2; a_tile[0][ak3][ar3] = sa3;
  a_tile[0][ak4][ar4] = sa4; a_tile[0][ak5][ar5] = sa5;
  a_tile[0][ak6][ar6] = sa6; a_tile[0][ak7][ar7] = sa7;
  b_tile[0][bk0][bc0] = sb0; b_tile[0][bk1][bc1] = sb1;
  b_tile[0][bk2][bc2] = sb2; b_tile[0][bk3][bc3] = sb3;
  __asm__ volatile("bar.sync 0;" ::: "memory");

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;

  for (int step = 0; step < nsteps; ++step) {
    const int cur = step & 1;
    const int nxt = 1 - cur;
    const int knext = (step + 1) * IGEMM_K;
    const int more = (step + 1) < nsteps;
    if (more) {
      IG_LOAD_A(ar0, ak0 + knext, sa0); IG_LOAD_A(ar1, ak1 + knext, sa1);
      IG_LOAD_A(ar2, ak2 + knext, sa2); IG_LOAD_A(ar3, ak3 + knext, sa3);
      IG_LOAD_A(ar4, ak4 + knext, sa4); IG_LOAD_A(ar5, ak5 + knext, sa5);
      IG_LOAD_A(ar6, ak6 + knext, sa6); IG_LOAD_A(ar7, ak7 + knext, sa7);
      IG_LOAD_B(bc0, bk0 + knext, sb0); IG_LOAD_B(bc1, bk1 + knext, sb1);
      IG_LOAD_B(bc2, bk2 + knext, sb2); IG_LOAD_B(bc3, bk3 + knext, sb3);
    }
    for (int kk = 0; kk < IGEMM_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      ig_lds4(&a_tile[cur][kk][thread_row], a0, a1, a2, a3);
      ig_lds4(&a_tile[cur][kk][thread_row + 4], a4, a5, a6, a7);
      ig_lds4(&b_tile[cur][kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    if (more) {
      a_tile[nxt][ak0][ar0] = sa0; a_tile[nxt][ak1][ar1] = sa1;
      a_tile[nxt][ak2][ar2] = sa2; a_tile[nxt][ak3][ar3] = sa3;
      a_tile[nxt][ak4][ar4] = sa4; a_tile[nxt][ak5][ar5] = sa5;
      a_tile[nxt][ak6][ar6] = sa6; a_tile[nxt][ak7][ar7] = sa7;
      b_tile[nxt][bk0][bc0] = sb0; b_tile[nxt][bk1][bc1] = sb1;
      b_tile[nxt][bk2][bc2] = sb2; b_tile[nxt][bk3][bc3] = sb3;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
#undef IG_LOAD_A
#undef IG_LOAD_B

#define IG_DB_STORE(ROW, COL, ACC)                                               \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                   \
    if (row < M && col < N) {                                                    \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * y[(long)col * M + row];                    \
      y[(long)col * M + row] = value;                                            \
    }                                                                            \
  } while (0)
  IG_DB_STORE(0,0,acc00); IG_DB_STORE(0,1,acc01); IG_DB_STORE(0,2,acc02); IG_DB_STORE(0,3,acc03);
  IG_DB_STORE(1,0,acc10); IG_DB_STORE(1,1,acc11); IG_DB_STORE(1,2,acc12); IG_DB_STORE(1,3,acc13);
  IG_DB_STORE(2,0,acc20); IG_DB_STORE(2,1,acc21); IG_DB_STORE(2,2,acc22); IG_DB_STORE(2,3,acc23);
  IG_DB_STORE(3,0,acc30); IG_DB_STORE(3,1,acc31); IG_DB_STORE(3,2,acc32); IG_DB_STORE(3,3,acc33);
  IG_DB_STORE(4,0,acc40); IG_DB_STORE(4,1,acc41); IG_DB_STORE(4,2,acc42); IG_DB_STORE(4,3,acc43);
  IG_DB_STORE(5,0,acc50); IG_DB_STORE(5,1,acc51); IG_DB_STORE(5,2,acc52); IG_DB_STORE(5,3,acc53);
  IG_DB_STORE(6,0,acc60); IG_DB_STORE(6,1,acc61); IG_DB_STORE(6,2,acc62); IG_DB_STORE(6,3,acc63);
  IG_DB_STORE(7,0,acc70); IG_DB_STORE(7,1,acc71); IG_DB_STORE(7,2,acc72); IG_DB_STORE(7,3,acc73);
#undef IG_DB_STORE
}

/* 128x128 tile、512 线程、单缓冲版本：每线程仍是 8x4（和 128x64 版同形），
 * 但 block 里 16x32 线程 → N 方向一次吃完 128，A tile 只需读一遍；
 * smem 只有 a(16x132)+b(16x132)=16.9KB，比双缓冲 33.8KB 少一半，能塞更多 block。
 * 累加顺序与 128x64 版完全相同（kk 升序、同一 k0 分块）→ 逐位一致。 */
extern "C" __global__ void __attribute__((launch_bounds(512))) nvk_conv1d_igemm_big(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int N, int K, int ksize, int padw, int dilw,
    int xlen, float alpha, float beta) {
#define BIG_M 128
#define BIG_N 128
#define BIG_K 16
  __attribute__((shared)) float a_tile[BIG_K][BIG_M + 4];
  __attribute__((shared)) float b_tile[BIG_K][BIG_N + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * BIG_M;
  const int col0 = blockIdx.y * BIG_N;
  const int thread_row = (tid / 32) * 8;
  const int thread_col = (tid % 32) * 4;
  const int nsteps = (K + BIG_K - 1) / BIG_K;
  const int ai0 = tid, ai1 = tid + 512, ai2 = tid + 1024, ai3 = tid + 1536;
  const int bi0 = tid, bi1 = tid + 512, bi2 = tid + 1024, bi3 = tid + 1536;
  const int ar0 = ai0 % BIG_M, ak0 = ai0 / BIG_M;
  const int ar1 = ai1 % BIG_M, ak1 = ai1 / BIG_M;
  const int ar2 = ai2 % BIG_M, ak2 = ai2 / BIG_M;
  const int ar3 = ai3 % BIG_M, ak3 = ai3 / BIG_M;
  const int bk0 = bi0 % BIG_K, bc0 = bi0 / BIG_K;
  const int bk1 = bi1 % BIG_K, bc1 = bi1 / BIG_K;
  const int bk2 = bi2 % BIG_K, bc2 = bi2 / BIG_K;
  const int bk3 = bi3 % BIG_K, bc3 = bi3 / BIG_K;

#define BIG_LOAD_A(ROW, KOFF, OUT)                                               \
  do {                                                                           \
    const int inner = KOFF;                                                       \
    float v = 0.f;                                                               \
    const int row = row0 + (ROW);                                                 \
    if (row < M && inner < K) {                                                   \
      const int cc = inner / ksize;                                               \
      const int kw = inner % ksize;                                               \
      const int pos = row + kw * dilw - padw;                                     \
      if (pos >= 0 && pos < xlen) v = x[(long)cc * xlen + pos];                    \
    }                                                                            \
    OUT = v;                                                                     \
  } while (0)
#define BIG_LOAD_B(COFF, KOFF, OUT)                                               \
  do {                                                                           \
    const int col = col0 + (COFF), inner = (KOFF);                                \
    float v = 0.f;                                                               \
    if (col < N && inner < K) v = w[(long)col * K + inner];                       \
    OUT = v;                                                                     \
  } while (0)

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;

  for (int step = 0; step < nsteps; ++step) {
    const int k0 = step * BIG_K;
    BIG_LOAD_A(ar0, k0 + ak0, a_tile[ak0][ar0]);
    BIG_LOAD_A(ar1, k0 + ak1, a_tile[ak1][ar1]);
    BIG_LOAD_A(ar2, k0 + ak2, a_tile[ak2][ar2]);
    BIG_LOAD_A(ar3, k0 + ak3, a_tile[ak3][ar3]);
    BIG_LOAD_B(bc0, k0 + bk0, b_tile[bk0][bc0]);
    BIG_LOAD_B(bc1, k0 + bk1, b_tile[bk1][bc1]);
    BIG_LOAD_B(bc2, k0 + bk2, b_tile[bk2][bc2]);
    BIG_LOAD_B(bc3, k0 + bk3, b_tile[bk3][bc3]);
    __asm__ volatile("bar.sync 0;" ::: "memory");
    for (int kk = 0; kk < BIG_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      ig_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      ig_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      ig_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
#undef BIG_LOAD_A
#undef BIG_LOAD_B

#define BIG_STORE(ROW, COL, ACC)                                                 \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                   \
    if (row < M && col < N) {                                                    \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * y[(long)col * M + row];                    \
      y[(long)col * M + row] = value;                                            \
    }                                                                            \
  } while (0)
  BIG_STORE(0,0,acc00); BIG_STORE(0,1,acc01); BIG_STORE(0,2,acc02); BIG_STORE(0,3,acc03);
  BIG_STORE(1,0,acc10); BIG_STORE(1,1,acc11); BIG_STORE(1,2,acc12); BIG_STORE(1,3,acc13);
  BIG_STORE(2,0,acc20); BIG_STORE(2,1,acc21); BIG_STORE(2,2,acc22); BIG_STORE(2,3,acc23);
  BIG_STORE(3,0,acc30); BIG_STORE(3,1,acc31); BIG_STORE(3,2,acc32); BIG_STORE(3,3,acc33);
  BIG_STORE(4,0,acc40); BIG_STORE(4,1,acc41); BIG_STORE(4,2,acc42); BIG_STORE(4,3,acc43);
  BIG_STORE(5,0,acc50); BIG_STORE(5,1,acc51); BIG_STORE(5,2,acc52); BIG_STORE(5,3,acc53);
  BIG_STORE(6,0,acc60); BIG_STORE(6,1,acc61); BIG_STORE(6,2,acc62); BIG_STORE(6,3,acc63);
  BIG_STORE(7,0,acc70); BIG_STORE(7,1,acc71); BIG_STORE(7,2,acc72); BIG_STORE(7,3,acc73);
#undef BIG_STORE
#undef BIG_M
#undef BIG_N
#undef BIG_K
}

extern "C" __global__ void __attribute__((launch_bounds(256))) nvk_conv1d_igemm_w(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int N, int K, int ksize, int padw, int dilw,
    int xlen, float alpha, float beta) {
  __attribute__((shared)) float a_tile[IW_K][IW_M + 4];
  __attribute__((shared)) float b_tile[IW_K][IW_N + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * IW_M;
  const int col0 = blockIdx.y * IW_N;
  const int thread_row = (tid / 16) * 8;
  const int thread_col = (tid % 16) * 8;

  float a0,a1,a2,a3,a4,a5,a6,a7,b0,b1,b2,b3,b4,b5,b6,b7;
  float c00=0.f,c01=0.f,c02=0.f,c03=0.f,c04=0.f,c05=0.f,c06=0.f,c07=0.f;
  float c10=0.f,c11=0.f,c12=0.f,c13=0.f,c14=0.f,c15=0.f,c16=0.f,c17=0.f;
  float c20=0.f,c21=0.f,c22=0.f,c23=0.f,c24=0.f,c25=0.f,c26=0.f,c27=0.f;
  float c30=0.f,c31=0.f,c32=0.f,c33=0.f,c34=0.f,c35=0.f,c36=0.f,c37=0.f;
  float c40=0.f,c41=0.f,c42=0.f,c43=0.f,c44=0.f,c45=0.f,c46=0.f,c47=0.f;
  float c50=0.f,c51=0.f,c52=0.f,c53=0.f,c54=0.f,c55=0.f,c56=0.f,c57=0.f;
  float c60=0.f,c61=0.f,c62=0.f,c63=0.f,c64=0.f,c65=0.f,c66=0.f,c67=0.f;
  float c70=0.f,c71=0.f,c72=0.f,c73=0.f,c74=0.f,c75=0.f,c76=0.f,c77=0.f;

  for (int k0 = 0; k0 < K; k0 += IW_K) {
    for (int i = tid; i < IW_M * IW_K; i += 256) {
      const int r = i % IW_M;
      const int kk = i / IW_M;
      const int inner = k0 + kk;
      const int row = row0 + r;
      float value = 0.f;
      if (row < M && inner < K) {
        const int c = inner / ksize;
        const int kw = inner % ksize;
        const int pos = row + kw * dilw - padw;
        if (pos >= 0 && pos < xlen)
          value = x[(long)c * xlen + pos];
      }
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < IW_K * IW_N; i += 256) {
      const int kk = i % IW_K;
      const int cc = i / IW_K;
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < N && inner < K)
        value = w[(long)col * K + inner];
      b_tile[kk][cc] = value;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    for (int kk = 0; kk < IW_K; ++kk) {
      ig_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      ig_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      ig_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      ig_lds4(&b_tile[kk][thread_col + 4], b4, b5, b6, b7);
      c00 += a0*b0; c01 += a0*b1; c02 += a0*b2; c03 += a0*b3;
      c04 += a0*b4; c05 += a0*b5; c06 += a0*b6; c07 += a0*b7;
      c10 += a1*b0; c11 += a1*b1; c12 += a1*b2; c13 += a1*b3;
      c14 += a1*b4; c15 += a1*b5; c16 += a1*b6; c17 += a1*b7;
      c20 += a2*b0; c21 += a2*b1; c22 += a2*b2; c23 += a2*b3;
      c24 += a2*b4; c25 += a2*b5; c26 += a2*b6; c27 += a2*b7;
      c30 += a3*b0; c31 += a3*b1; c32 += a3*b2; c33 += a3*b3;
      c34 += a3*b4; c35 += a3*b5; c36 += a3*b6; c37 += a3*b7;
      c40 += a4*b0; c41 += a4*b1; c42 += a4*b2; c43 += a4*b3;
      c44 += a4*b4; c45 += a4*b5; c46 += a4*b6; c47 += a4*b7;
      c50 += a5*b0; c51 += a5*b1; c52 += a5*b2; c53 += a5*b3;
      c54 += a5*b4; c55 += a5*b5; c56 += a5*b6; c57 += a5*b7;
      c60 += a6*b0; c61 += a6*b1; c62 += a6*b2; c63 += a6*b3;
      c64 += a6*b4; c65 += a6*b5; c66 += a6*b6; c67 += a6*b7;
      c70 += a7*b0; c71 += a7*b1; c72 += a7*b2; c73 += a7*b3;
      c74 += a7*b4; c75 += a7*b5; c76 += a7*b6; c77 += a7*b7;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
#define IW_STORE(R, C, ACC)                                                      \
  do {                                                                           \
    const long row = row0 + thread_row + (R);                                    \
    const long col = col0 + thread_col + (C);                                    \
    if (row < M && col < N) {                                                    \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * y[(long)col * M + row];                    \
      y[(long)col * M + row] = value;                                            \
    }                                                                            \
  } while (0)
  IW_STORE(0,0,c00); IW_STORE(0,1,c01); IW_STORE(0,2,c02); IW_STORE(0,3,c03);
  IW_STORE(0,4,c04); IW_STORE(0,5,c05); IW_STORE(0,6,c06); IW_STORE(0,7,c07);
  IW_STORE(1,0,c10); IW_STORE(1,1,c11); IW_STORE(1,2,c12); IW_STORE(1,3,c13);
  IW_STORE(1,4,c14); IW_STORE(1,5,c15); IW_STORE(1,6,c16); IW_STORE(1,7,c17);
  IW_STORE(2,0,c20); IW_STORE(2,1,c21); IW_STORE(2,2,c22); IW_STORE(2,3,c23);
  IW_STORE(2,4,c24); IW_STORE(2,5,c25); IW_STORE(2,6,c26); IW_STORE(2,7,c27);
  IW_STORE(3,0,c30); IW_STORE(3,1,c31); IW_STORE(3,2,c32); IW_STORE(3,3,c33);
  IW_STORE(3,4,c34); IW_STORE(3,5,c35); IW_STORE(3,6,c36); IW_STORE(3,7,c37);
  IW_STORE(4,0,c40); IW_STORE(4,1,c41); IW_STORE(4,2,c42); IW_STORE(4,3,c43);
  IW_STORE(4,4,c44); IW_STORE(4,5,c45); IW_STORE(4,6,c46); IW_STORE(4,7,c47);
  IW_STORE(5,0,c50); IW_STORE(5,1,c51); IW_STORE(5,2,c52); IW_STORE(5,3,c53);
  IW_STORE(5,4,c54); IW_STORE(5,5,c55); IW_STORE(5,6,c56); IW_STORE(5,7,c57);
  IW_STORE(6,0,c60); IW_STORE(6,1,c61); IW_STORE(6,2,c62); IW_STORE(6,3,c63);
  IW_STORE(6,4,c64); IW_STORE(6,5,c65); IW_STORE(6,6,c66); IW_STORE(6,7,c67);
  IW_STORE(7,0,c70); IW_STORE(7,1,c71); IW_STORE(7,2,c72); IW_STORE(7,3,c73);
  IW_STORE(7,4,c74); IW_STORE(7,5,c75); IW_STORE(7,6,c76); IW_STORE(7,7,c77);
#undef IW_STORE
}

extern "C" __global__ void __attribute__((launch_bounds(256))) nvk_conv1d_igemm(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int N, int K, int ksize, int padw, int dilw,
    int xlen, float alpha, float beta) {
  __attribute__((shared)) float a_tile[IGEMM_K][IGEMM_M + 4];
  __attribute__((shared)) float b_tile[IGEMM_K][IGEMM_N + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * IGEMM_M;
  const int col0 = blockIdx.y * IGEMM_N;
  const int thread_row = (tid / 16) * 8;
  const int thread_col = (tid % 16) * 4;

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;

  for (int k0 = 0; k0 < K; k0 += IGEMM_K) {
    /* A tile：row 是 dx 位置，inner = co * ksize + kw。 */
    for (int i = tid; i < IGEMM_M * IGEMM_K; i += 256) {
      const int r = i % IGEMM_M;
      const int kk = i / IGEMM_M;
      const int inner = k0 + kk;
      const int row = row0 + r;
      float value = 0.f;
      if (row < M && inner < K) {
        const int c = inner / ksize;
        const int kw = inner % ksize;
        const int pos = row + kw * dilw - padw;
        /* x 的通道间距是输入长度 xlen（same-padding 时 xlen == M，causal/无 padding 时不等），
         * 早先按 M 走会在 p != (k-1)/2 时读到错位数据。 */
        if (pos >= 0 && pos < xlen)
          value = x[(long)c * xlen + pos];
      }
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < IGEMM_K * IGEMM_N; i += 256) {
      const int kk = i % IGEMM_K;
      const int cc = i / IGEMM_K;
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < N && inner < K)
        value = w[(long)col * K + inner];
      b_tile[kk][cc] = value;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    for (int kk = 0; kk < IGEMM_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      ig_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      ig_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      ig_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

#define IG_STORE(ROW, COL, ACC)                                                  \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                  \
    if (row < M && col < N) {                                                    \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * y[(long)col * M + row];                    \
      y[(long)col * M + row] = value;                                            \
    }                                                                            \
  } while (0)

  IG_STORE(0, 0, acc00); IG_STORE(0, 1, acc01); IG_STORE(0, 2, acc02); IG_STORE(0, 3, acc03);
  IG_STORE(1, 0, acc10); IG_STORE(1, 1, acc11); IG_STORE(1, 2, acc12); IG_STORE(1, 3, acc13);
  IG_STORE(2, 0, acc20); IG_STORE(2, 1, acc21); IG_STORE(2, 2, acc22); IG_STORE(2, 3, acc23);
  IG_STORE(3, 0, acc30); IG_STORE(3, 1, acc31); IG_STORE(3, 2, acc32); IG_STORE(3, 3, acc33);
  IG_STORE(4, 0, acc40); IG_STORE(4, 1, acc41); IG_STORE(4, 2, acc42); IG_STORE(4, 3, acc43);
  IG_STORE(5, 0, acc50); IG_STORE(5, 1, acc51); IG_STORE(5, 2, acc52); IG_STORE(5, 3, acc53);
  IG_STORE(6, 0, acc60); IG_STORE(6, 1, acc61); IG_STORE(6, 2, acc62); IG_STORE(6, 3, acc63);
  IG_STORE(7, 0, acc70); IG_STORE(7, 1, acc71); IG_STORE(7, 2, acc72); IG_STORE(7, 3, acc73);
#undef IG_STORE
}

/* 小 M 的 2D 融合卷积：64x64 tile（每线程 4x4）。diffusion 的 UNet 里 M≈252、N=512，
 * 128x64 tile 只有 2x8 个 block，40 个 SM 有一半闲着；64x64 给到 4x8 个 block。
 * 累加顺序仍是 kk 从 0 升序逐块，所以与 128x64 逐位一致。 */
extern "C" __global__ void __attribute__((launch_bounds(256))) nvk_conv2d_igemm_s(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int N, int K, int ksize, int padw,
    int H, int W, int oh, int ow, int fh, int fw, int sh, int sw, int ph, int pw,
    int dh, int dw, float alpha, float beta) {
  __attribute__((shared)) float a_tile[IGEMM_K][64 + 4];
  __attribute__((shared)) float b_tile[IGEMM_K][64 + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * 64;
  const int col0 = blockIdx.y * 64;
  const int thread_row = (tid / 16) * 4;
  const int thread_col = (tid % 16) * 4;

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;

  for (int k0 = 0; k0 < K; k0 += IGEMM_K) {
    for (int i = tid; i < 64 * IGEMM_K; i += 256) {
      const int r = i % 64;
      const int kk = i / 64;
      const int inner = k0 + kk;
      const int row = row0 + r;
      float value = 0.f;
      if (row < M && inner < K) {
        const int c = inner / ksize;
        const int rr = inner % ksize;
        const int fhi = rr / fw, fwi = rr % fw;
        const int oh_i = row / ow, ow_i = row % ow;
        const int ih = oh_i * sh - ph + fhi * dh;
        const int iw = ow_i * sw - pw + fwi * dw;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
          value = x[((long)c * H + ih) * W + iw];
      }
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < IGEMM_K * 64; i += 256) {
      const int kk = i % IGEMM_K;
      const int cc = i / IGEMM_K;
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < N && inner < K)
        value = w[(long)col * K + inner];
      b_tile[kk][cc] = value;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    for (int kk = 0; kk < IGEMM_K; ++kk) {
      float a0, a1, a2, a3, b0, b1, b2, b3;
      ig_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      ig_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

#define IG2S_STORE(ROW, COL, ACC)                                                 \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                  \
    if (row < M && col < N) {                                                    \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * y[(long)col * M + row];                    \
      y[(long)col * M + row] = value;                                            \
    }                                                                            \
  } while (0)
  IG2S_STORE(0,0,acc00); IG2S_STORE(0,1,acc01); IG2S_STORE(0,2,acc02); IG2S_STORE(0,3,acc03);
  IG2S_STORE(1,0,acc10); IG2S_STORE(1,1,acc11); IG2S_STORE(1,2,acc12); IG2S_STORE(1,3,acc13);
  IG2S_STORE(2,0,acc20); IG2S_STORE(2,1,acc21); IG2S_STORE(2,2,acc22); IG2S_STORE(2,3,acc23);
  IG2S_STORE(3,0,acc30); IG2S_STORE(3,1,acc31); IG2S_STORE(3,2,acc32); IG2S_STORE(3,3,acc33);
#undef IG2S_STORE
}

extern "C" __global__ void __attribute__((launch_bounds(256))) nvk_conv2d_igemm(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int N, int K, int ksize, int padw,
    int H, int W, int oh, int ow, int fh, int fw, int sh, int sw, int ph, int pw,
    int dh, int dw, float alpha, float beta) {
  __attribute__((shared)) float a_tile[IGEMM_K][IGEMM_M + 4];
  __attribute__((shared)) float b_tile[IGEMM_K][IGEMM_N + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * IGEMM_M;
  const int col0 = blockIdx.y * IGEMM_N;
  const int thread_row = (tid / 16) * 8;
  const int thread_col = (tid % 16) * 4;

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;

  for (int k0 = 0; k0 < K; k0 += IGEMM_K) {
    /* A tile：row 是 dx 位置，inner = co * ksize + kw。 */
    for (int i = tid; i < IGEMM_M * IGEMM_K; i += 256) {
      const int r = i % IGEMM_M;
      const int kk = i / IGEMM_M;
      const int inner = k0 + kk;
      const int row = row0 + r;
      float value = 0.f;
      if (row < M && inner < K) {
        const int c = inner / ksize;
        const int r = inner % ksize;          /* r = fh_i * fw + fw_i */
        const int fhi = r / fw, fwi = r % fw;
        const int oh_i = row / ow, ow_i = row % ow;
        const int ih = oh_i * sh - ph + fhi * dh;
        const int iw = ow_i * sw - pw + fwi * dw;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
          value = x[((long)c * H + ih) * W + iw];
      }
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < IGEMM_K * IGEMM_N; i += 256) {
      const int kk = i % IGEMM_K;
      const int cc = i / IGEMM_K;
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < N && inner < K)
        value = w[(long)col * K + inner];
      b_tile[kk][cc] = value;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    for (int kk = 0; kk < IGEMM_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      ig_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      ig_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      ig_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

#define IG2_STORE(ROW, COL, ACC)                                                  \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                  \
    if (row < M && col < N) {                                                    \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * y[(long)col * M + row];                    \
      y[(long)col * M + row] = value;                                            \
    }                                                                            \
  } while (0)

  IG2_STORE(0, 0, acc00); IG2_STORE(0, 1, acc01); IG2_STORE(0, 2, acc02); IG2_STORE(0, 3, acc03);
  IG2_STORE(1, 0, acc10); IG2_STORE(1, 1, acc11); IG2_STORE(1, 2, acc12); IG2_STORE(1, 3, acc13);
  IG2_STORE(2, 0, acc20); IG2_STORE(2, 1, acc21); IG2_STORE(2, 2, acc22); IG2_STORE(2, 3, acc23);
  IG2_STORE(3, 0, acc30); IG2_STORE(3, 1, acc31); IG2_STORE(3, 2, acc32); IG2_STORE(3, 3, acc33);
  IG2_STORE(4, 0, acc40); IG2_STORE(4, 1, acc41); IG2_STORE(4, 2, acc42); IG2_STORE(4, 3, acc43);
  IG2_STORE(5, 0, acc50); IG2_STORE(5, 1, acc51); IG2_STORE(5, 2, acc52); IG2_STORE(5, 3, acc53);
  IG2_STORE(6, 0, acc60); IG2_STORE(6, 1, acc61); IG2_STORE(6, 2, acc62); IG2_STORE(6, 3, acc63);
  IG2_STORE(7, 0, acc70); IG2_STORE(7, 1, acc71); IG2_STORE(7, 2, acc72); IG2_STORE(7, 3, acc73);
#undef IG2_STORE
}


extern "C" __global__ void __attribute__((launch_bounds(256))) nvk_conv1d_igemm_dx(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, int M, int N, int K, int ksize, int padw,
    int stride, int ndy, int ndypos, float alpha, float beta) {
  __attribute__((shared)) float a_tile[IGEMM_K][IGEMM_M + 4];
  __attribute__((shared)) float b_tile[IGEMM_K][IGEMM_N + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * IGEMM_M;
  const int col0 = blockIdx.y * IGEMM_N;
  const int thread_row = (tid / 16) * 8;
  const int thread_col = (tid % 16) * 4;

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;

  for (int k0 = 0; k0 < K; k0 += IGEMM_K) {
    /* A tile：row 是输出位置，inner = c * ksize + kw，pos = row + kw - padw。
     * 线程沿 row 连续，全局读是合并的；越界格补 0（等价 im2col 的补零）。 */
    for (int i = tid; i < IGEMM_M * IGEMM_K; i += 256) {
      const int r = i % IGEMM_M;
      const int kk = i / IGEMM_M;
      const int inner = k0 + kk;
      const int row = row0 + r;
      float value = 0.f;
      if (row < M && inner < K) {
        const int c = inner / ksize;
        const int kw = inner % ksize;
        /* 输入梯度：i = o*stride - pad + kw  ⇒  o = (i + pad - kw)/stride，
         * 只有整除的那些 o 命中（stride > 1 时相当于零插值后的卷积）。 */
        const int num = row - kw + padw;
        if (num >= 0 && (num % stride) == 0) {
          const int o = num / stride;
          if (o < ndypos)
            value = x[(long)c * ndypos + o];
        }
      }
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < IGEMM_K * IGEMM_N; i += 256) {
      const int kk = i % IGEMM_K;
      const int cc = i / IGEMM_K;
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < N && inner < K) {
        const int co = inner / ksize;
        const int kw = inner % ksize;
        /* w 布局是 (ci, co, kw)：inner 给出 ci，col 给出 co。 */
        value = w[((long)co * N + col) * ksize + kw];
      }
      b_tile[kk][cc] = value;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    for (int kk = 0; kk < IGEMM_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      ig_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      ig_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      ig_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

#define DX_STORE(ROW, COL, ACC)                                                  \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                  \
    if (row < M && col < N) {                                                    \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * y[(long)col * M + row];                    \
      y[(long)col * M + row] = value;                                            \
    }                                                                            \
  } while (0)

  DX_STORE(0, 0, acc00); DX_STORE(0, 1, acc01); DX_STORE(0, 2, acc02); DX_STORE(0, 3, acc03);
  DX_STORE(1, 0, acc10); DX_STORE(1, 1, acc11); DX_STORE(1, 2, acc12); DX_STORE(1, 3, acc13);
  DX_STORE(2, 0, acc20); DX_STORE(2, 1, acc21); DX_STORE(2, 2, acc22); DX_STORE(2, 3, acc23);
  DX_STORE(3, 0, acc30); DX_STORE(3, 1, acc31); DX_STORE(3, 2, acc32); DX_STORE(3, 3, acc33);
  DX_STORE(4, 0, acc40); DX_STORE(4, 1, acc41); DX_STORE(4, 2, acc42); DX_STORE(4, 3, acc43);
  DX_STORE(5, 0, acc50); DX_STORE(5, 1, acc51); DX_STORE(5, 2, acc52); DX_STORE(5, 3, acc53);
  DX_STORE(6, 0, acc60); DX_STORE(6, 1, acc61); DX_STORE(6, 2, acc62); DX_STORE(6, 3, acc63);
  DX_STORE(7, 0, acc70); DX_STORE(7, 1, acc71); DX_STORE(7, 2, acc72); DX_STORE(7, 3, acc73);
#undef DX_STORE
}

#include "conv_igemm_ext.cuh"
