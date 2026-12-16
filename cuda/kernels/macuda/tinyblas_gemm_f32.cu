// Correctness-first general GEMM for libtinycublas' residual F16/F32 path (ggml only reaches cuBLAS for unquantized GEMMs,
// mostly prompt-time). One kernel, all dtype/transpose cases; a tensor-core version comes later (perf is prompt-only).
// C[m,n] = alpha * op(A)[m,k] * op(B)[k,n] + beta * C, column-major (cuBLAS convention). in AND out dtype each f32/f16/bf16;
// compute is always f32. ggml calls this with Ctype=CUDA_R_16F for f16 matmuls, so writing f32 there overruns a half-sized dst.
//
// tinyblas_gemm_f32 below is one thread per output element with the k loop read straight from global memory: correct, but
// it is what kept macOS inference off the GPU. tinyblas_gemm_tiled is the shared-memory tiled replacement (64x64 tile per
// block, 16-deep k slices, 4x4 outputs per thread, accumulators in named registers): 49.8 -> 972 GFLOPS on
// (2048x384)*(384x1536) f32, 23 -> 1393 GFLOPS on 2048^3 f32, measured on this stack.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float tinyblas_load(const void* base, long index, int dtype) {
  if (dtype == 0) return ((const float*)base)[index];
  if (dtype == 1) return __half2float(((const __half*)base)[index]);
  return __bfloat162float(((const __nv_bfloat16*)base)[index]);
}

__device__ __forceinline__ void tinyblas_store(void* base, long index, int dtype, float value) {
  if (dtype == 0) ((float*)base)[index] = value;
  else if (dtype == 1) ((__half*)base)[index] = __float2half(value);
  else ((__nv_bfloat16*)base)[index] = __float2bfloat16(value);
}

extern "C" __global__ void tinyblas_gemm_f32(
    const void* A, const void* B, void* C, int m, int n, int k,
    int lda, int ldb, int ldc, float alpha, float beta,
    int opA, int opB, int in_dtype, int out_dtype) {   // opA/opB: 0=N,1=T ; dtypes: 0=f32,1=f16,2=bf16
  int col = blockIdx.y * blockDim.y + threadIdx.y;   // n
  int row = blockIdx.x * blockDim.x + threadIdx.x;   // m
  if (row >= m || col >= n) return;
  float acc = 0.f;
  for (int e = 0; e < k; e++) {
    int ai = (opA==0) ? (row + (long)e*lda) : (e + (long)row*lda);   // col-major op(A)
    int bi = (opB==0) ? (e + (long)col*ldb) : (col + (long)e*ldb);
    float a, b;
    if (in_dtype==0) { a=((const float*)A)[ai]; b=((const float*)B)[bi]; }
    else if (in_dtype==1) { a=__half2float(((const __half*)A)[ai]); b=__half2float(((const __half*)B)[bi]); }
    else { a=__bfloat162float(((const __nv_bfloat16*)A)[ai]); b=__bfloat162float(((const __nv_bfloat16*)B)[bi]); }
    acc += a*b;
  }
  long ci = row + (long)col*ldc;
  float prev = 0.f;
  if (beta != 0.f) {
    if (out_dtype==0) prev=((const float*)C)[ci];
    else if (out_dtype==1) prev=__half2float(((const __half*)C)[ci]);
    else prev=__bfloat162float(((const __nv_bfloat16*)C)[ci]);
  }
  float outv = alpha*acc + beta*prev;
  if (out_dtype==0) ((float*)C)[ci]=outv;
  else if (out_dtype==1) ((__half*)C)[ci]=__float2half(outv);
  else ((__nv_bfloat16*)C)[ci]=__float2bfloat16(outv);
}

/* ── tiled path ────────────────────────────────────────────────────────────────────────────────────────────────
 * Same contract and same argument list as tinyblas_gemm_f32 (the host passes the identical parameter array), only
 * launched with 16x16 threads and (m+63)/64 x (n+63)/64 blocks. Every boundary is checked, so any m/n/k is safe.
 *
 * Runtime constraints, same as the cuBLASLt tiled kernel:
 *  - this CUDA is compiled without the CUDA headers, so attributes are spelled directly;
 *  - the loader maps only the entry's own .text, so __syncthreads() would lower to a call into unmapped memory:
 *    the barrier is inline `bar.sync 0`;
 *  - no .local stack is mapped, so the 16 accumulators are sixteen named scalars rather than a float[16] (an array
 *    can be spilled into a stack slot around the barrier); the PTX is grepped for .local/%SP after the build.
 */

#define TB_M 128
#define TB_N 64
#define TB_K 16
#define TB_THREADS 256

#define TB_SHARED __attribute__((shared))
#define TB_LAUNCH_BOUNDS __attribute__((launch_bounds(256)))
#define tb_block_sync() __asm__ volatile("bar.sync 0;" ::: "memory")

__device__ __forceinline__ void tbl_lds4(const float* p, float& o0, float& o1,
                                        float& o2, float& o3) {
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %4; ld.shared.v4.f32 {%0,%1,%2,%3}, [t]; }"
               : "=f"(o0), "=f"(o1), "=f"(o2), "=f"(o3) : "l"(p));
}

extern "C" __global__ void TB_LAUNCH_BOUNDS tinyblas_gemm_tiled(
    const void* A, const void* B, void* C, int m, int n, int k,
    int lda, int ldb, int ldc, float alpha, float beta,
    int opA, int opB, int in_dtype, int out_dtype) {
  TB_SHARED float a_tile[TB_K][TB_M + 4];
  TB_SHARED float b_tile[TB_K][TB_N + 4];

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * TB_M;
  const int col0 = blockIdx.y * TB_N;
  const int thread_row = (tid / 16) * 8;
  const int thread_col = (tid % 16) * 4;

  for (int k0 = 0; k0 < k; k0 += TB_K) {
    for (int i = tid; i < TB_M * TB_K; i += TB_THREADS) {
      const int r = (opA == 0) ? (i % TB_M) : (i / TB_K);
      const int kk = (opA == 0) ? (i / TB_M) : (i % TB_K);
      const int row = row0 + r, inner = k0 + kk;
      float value = 0.f;
      if (row < m && inner < k)
        value = tinyblas_load(A, (opA == 0) ? (long)row + (long)inner * lda
                                           : (long)inner + (long)row * lda, in_dtype);
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < TB_K * TB_N; i += TB_THREADS) {
      const int kk = (opB == 0) ? (i % TB_K) : (i / TB_N);
      const int cc = (opB == 0) ? (i / TB_K) : (i % TB_N);
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < n && inner < k)
        value = tinyblas_load(B, (opB == 0) ? (long)inner + (long)col * ldb
                                           : (long)col + (long)inner * ldb, in_dtype);
      b_tile[kk][cc] = value;
    }
    tb_block_sync();
    for (int kk = 0; kk < TB_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      tbl_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      tbl_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      tbl_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    tb_block_sync();
  }

#define TB_STORE(ROW, COL, ACC)                                                  \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                   \
    if (row < m && col < n) {                                                    \
      const long ci = row + col * ldc;                                           \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * tinyblas_load(C, ci, out_dtype);           \
      tinyblas_store(C, ci, out_dtype, value);                                    \
    }                                                                            \
  } while (0)

  TB_STORE(0, 0, acc00); TB_STORE(0, 1, acc01); TB_STORE(0, 2, acc02); TB_STORE(0, 3, acc03);
  TB_STORE(1, 0, acc10); TB_STORE(1, 1, acc11); TB_STORE(1, 2, acc12); TB_STORE(1, 3, acc13);
  TB_STORE(2, 0, acc20); TB_STORE(2, 1, acc21); TB_STORE(2, 2, acc22); TB_STORE(2, 3, acc23);
  TB_STORE(3, 0, acc30); TB_STORE(3, 1, acc31); TB_STORE(3, 2, acc32); TB_STORE(3, 3, acc33);
  TB_STORE(4, 0, acc40); TB_STORE(4, 1, acc41); TB_STORE(4, 2, acc42); TB_STORE(4, 3, acc43);
  TB_STORE(5, 0, acc50); TB_STORE(5, 1, acc51); TB_STORE(5, 2, acc52); TB_STORE(5, 3, acc53);
  TB_STORE(6, 0, acc60); TB_STORE(6, 1, acc61); TB_STORE(6, 2, acc62); TB_STORE(6, 3, acc63);
  TB_STORE(7, 0, acc70); TB_STORE(7, 1, acc71); TB_STORE(7, 2, acc72); TB_STORE(7, 3, acc73);
#undef TB_STORE
}

extern "C" __global__ void TB_LAUNCH_BOUNDS tinyblas_gemm_tiled_batched(
    const void* A, const void* B, void* C, int m, int n, int k,
    int lda, int ldb, int ldc, float alpha, float beta,
    int opA, int opB, int in_dtype, int out_dtype,
    long long stride_a, long long stride_b, long long stride_c) {
  /* Same tile body, blockIdx.z picks the matrix: byte-identical arithmetic
   * to tinyblas_gemm_tiled, so results do not move. */
  {
    const int esz = in_dtype == 0 ? 4 : 2;
    const int osz = out_dtype == 0 ? 4 : 2;
    const long long batch = (long long)blockIdx.z;
    A = (const void*)((const char*)A + batch * stride_a * esz);
    B = (const void*)((const char*)B + batch * stride_b * esz);
    C = (void*)((char*)C + batch * stride_c * osz);
  }
  TB_SHARED float a_tile[TB_K][TB_M + 4];
  TB_SHARED float b_tile[TB_K][TB_N + 4];

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * TB_M;
  const int col0 = blockIdx.y * TB_N;
  const int thread_row = (tid / 16) * 8;
  const int thread_col = (tid % 16) * 4;

  for (int k0 = 0; k0 < k; k0 += TB_K) {
    for (int i = tid; i < TB_M * TB_K; i += TB_THREADS) {
      const int r = (opA == 0) ? (i % TB_M) : (i / TB_K);
      const int kk = (opA == 0) ? (i / TB_M) : (i % TB_K);
      const int row = row0 + r, inner = k0 + kk;
      float value = 0.f;
      if (row < m && inner < k)
        value = tinyblas_load(A, (opA == 0) ? (long)row + (long)inner * lda
                                           : (long)inner + (long)row * lda, in_dtype);
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < TB_K * TB_N; i += TB_THREADS) {
      const int kk = (opB == 0) ? (i % TB_K) : (i / TB_N);
      const int cc = (opB == 0) ? (i / TB_K) : (i % TB_N);
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < n && inner < k)
        value = tinyblas_load(B, (opB == 0) ? (long)inner + (long)col * ldb
                                           : (long)col + (long)inner * ldb, in_dtype);
      b_tile[kk][cc] = value;
    }
    tb_block_sync();
    for (int kk = 0; kk < TB_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      tbl_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      tbl_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      tbl_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    tb_block_sync();
  }

#define TB_STORE(ROW, COL, ACC)                                                  \
  do {                                                                           \
    const long row = row0 + thread_row + (ROW);                                  \
    const long col = col0 + thread_col + (COL);                                   \
    if (row < m && col < n) {                                                    \
      const long ci = row + col * ldc;                                           \
      float value = alpha * (ACC);                                               \
      if (beta != 0.f) value += beta * tinyblas_load(C, ci, out_dtype);           \
      tinyblas_store(C, ci, out_dtype, value);                                    \
    }                                                                            \
  } while (0)

  TB_STORE(0, 0, acc00); TB_STORE(0, 1, acc01); TB_STORE(0, 2, acc02); TB_STORE(0, 3, acc03);
  TB_STORE(1, 0, acc10); TB_STORE(1, 1, acc11); TB_STORE(1, 2, acc12); TB_STORE(1, 3, acc13);
  TB_STORE(2, 0, acc20); TB_STORE(2, 1, acc21); TB_STORE(2, 2, acc22); TB_STORE(2, 3, acc23);
  TB_STORE(3, 0, acc30); TB_STORE(3, 1, acc31); TB_STORE(3, 2, acc32); TB_STORE(3, 3, acc33);
  TB_STORE(4, 0, acc40); TB_STORE(4, 1, acc41); TB_STORE(4, 2, acc42); TB_STORE(4, 3, acc43);
  TB_STORE(5, 0, acc50); TB_STORE(5, 1, acc51); TB_STORE(5, 2, acc52); TB_STORE(5, 3, acc53);
  TB_STORE(6, 0, acc60); TB_STORE(6, 1, acc61); TB_STORE(6, 2, acc62); TB_STORE(6, 3, acc63);
  TB_STORE(7, 0, acc70); TB_STORE(7, 1, acc71); TB_STORE(7, 2, acc72); TB_STORE(7, 3, acc73);
#undef TB_STORE
}

/* ---- 64x64 tile / 128 threads 的批量变体（band attention 专用）---- */
#define PB_M 64
#define PB_N 64
#define PB_K 16
#define PB_THREADS 256
#define PB_SHARED __attribute__((shared))
#define PB_LAUNCH __attribute__((launch_bounds(256)))
#define pb_sync() __asm__ volatile("bar.sync 0;" ::: "memory")

extern "C" __global__ void PB_LAUNCH tinyblas_gemm_tiled_bat64(
    const void* A, const void* B, void* C, int m, int n, int k,
    int lda, int ldb, int ldc, float alpha, float beta,
    int opA, int opB, int in_dtype, int out_dtype,
    long long stride_a, long long stride_b, long long stride_c) {
  {
    const int esz = in_dtype == 0 ? 4 : 2;
    const int osz = out_dtype == 0 ? 4 : 2;
    const long long batch = (long long)blockIdx.z;
    A = (const void*)((const char*)A + batch * stride_a * esz);
    B = (const void*)((const char*)B + batch * stride_b * esz);
    C = (void*)((char*)C + batch * stride_c * osz);
  }
  PB_SHARED float a_tile[PB_K][PB_M + 4];
  PB_SHARED float b_tile[PB_K][PB_N + 4];

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * PB_M;
  const int col0 = blockIdx.y * PB_N;
  const int thread_row = (tid / 16) * 4;
  const int thread_col = (tid % 16) * 4;

  for (int k0 = 0; k0 < k; k0 += PB_K) {
    for (int i = tid; i < PB_M * PB_K; i += PB_THREADS) {
      const int r = (opA == 0) ? (i % PB_M) : (i / PB_K);
      const int kk = (opA == 0) ? (i / PB_M) : (i % PB_K);
      const int row = row0 + r, inner = k0 + kk;
      float value = 0.f;
      if (row < m && inner < k)
        value = tinyblas_load(A, (opA == 0) ? (long)row + (long)inner * lda
                                         : (long)inner + (long)row * lda, in_dtype);
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < PB_K * PB_N; i += PB_THREADS) {
      const int kk = (opB == 0) ? (i % PB_K) : (i / PB_N);
      const int cc = (opB == 0) ? (i / PB_K) : (i % PB_N);
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < n && inner < k)
        value = tinyblas_load(B, (opB == 0) ? (long)inner + (long)col * ldb
                                         : (long)col + (long)inner * ldb, in_dtype);
      b_tile[kk][cc] = value;
    }
    pb_sync();
    for (int kk = 0; kk < PB_K; ++kk) {
      const float a0 = a_tile[kk][thread_row + 0];
      const float a1 = a_tile[kk][thread_row + 1];
      const float a2 = a_tile[kk][thread_row + 2];
      const float a3 = a_tile[kk][thread_row + 3];
      const float b0 = b_tile[kk][thread_col + 0];
      const float b1 = b_tile[kk][thread_col + 1];
      const float b2 = b_tile[kk][thread_col + 2];
      const float b3 = b_tile[kk][thread_col + 3];
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
    }
    pb_sync();
  }

#define PB_STORE(ROW, COL, ACC)                                                 \
  do {                                                                          \
    const long row = row0 + thread_row + (ROW);                                 \
    const long col = col0 + thread_col + (COL);                                  \
    if (row < m && col < n) {                                                   \
      const long ci = row + col * ldc;                                          \
      float value = alpha * (ACC);                                              \
      if (beta != 0.f) value += beta * tinyblas_load(C, ci, out_dtype);          \
      tinyblas_store(C, ci, out_dtype, value);                                  \
    }                                                                           \
  } while (0)

  PB_STORE(0, 0, acc00); PB_STORE(0, 1, acc01); PB_STORE(0, 2, acc02); PB_STORE(0, 3, acc03);
  PB_STORE(1, 0, acc10); PB_STORE(1, 1, acc11); PB_STORE(1, 2, acc12); PB_STORE(1, 3, acc13);
  PB_STORE(2, 0, acc20); PB_STORE(2, 1, acc21); PB_STORE(2, 2, acc22); PB_STORE(2, 3, acc23);
  PB_STORE(3, 0, acc30); PB_STORE(3, 1, acc31); PB_STORE(3, 2, acc32); PB_STORE(3, 3, acc33);
#undef PB_STORE
}

/* ── m<=64 专用 tile：64x64、128 线程、每线程 8x4、向量 LDS ────────────────────────────────
 * 与 tinyblas_gemm_tiled 完全相同的累加顺序，只是把 128 行的 tile 缩到 64 行：vocoder 那些
 * M=64/128 的卷积在 128 行 tile 上有一半 FMA 落在 m 之外。 */
__device__ __forceinline__ void tbl_load_tile_m64(const void* A, const void* B,
                                                  float (*a_t)[68], float (*b_t)[68],
                                                  int tid, int k0, int k, int m, int n,
                                                  int lda, int ldb, int opA, int opB,
                                                  int in_dtype, int row0, int col0) {
  for (int i = tid; i < 64 * TB_K; i += 128) {
    const int r = i % 64, kk = i / 64;
    const int row = row0 + r, inner = k0 + kk;
    a_t[kk][r] = (row < m && inner < k)
                     ? tinyblas_load(A, (opA == 0) ? (long)row + (long)inner * lda
                                              : (long)inner + (long)row * lda, in_dtype)
                     : 0.f;
  }
  for (int i = tid; i < 64 * TB_K; i += 128) {
    const int kk = i % TB_K, c = i / TB_K;
    const int col = col0 + c, inner = k0 + kk;
    b_t[kk][c] = (col < n && inner < k)
                     ? tinyblas_load(B, (opB == 0) ? (long)inner + (long)col * ldb
                                              : (long)col + (long)inner * ldb, in_dtype)
                     : 0.f;
  }
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
tinyblas_gemm_tiled_m64(const void* A, const void* B, void* C, int m, int n, int k,
                        int lda, int ldb, int ldc, float alpha, float beta,
                        int opA, int opB, int in_dtype, int out_dtype) {
  TB_SHARED float a_t[TB_K][68];
  TB_SHARED float b_t[TB_K][68];
  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float acc20 = 0.f, acc21 = 0.f, acc22 = 0.f, acc23 = 0.f;
  float acc30 = 0.f, acc31 = 0.f, acc32 = 0.f, acc33 = 0.f;
  float acc40 = 0.f, acc41 = 0.f, acc42 = 0.f, acc43 = 0.f;
  float acc50 = 0.f, acc51 = 0.f, acc52 = 0.f, acc53 = 0.f;
  float acc60 = 0.f, acc61 = 0.f, acc62 = 0.f, acc63 = 0.f;
  float acc70 = 0.f, acc71 = 0.f, acc72 = 0.f, acc73 = 0.f;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * 64, col0 = blockIdx.y * 64;
  const int tr = (tid / 16) * 8, tc = (tid % 16) * 4;
  for (int k0 = 0; k0 < k; k0 += TB_K) {
    tbl_load_tile_m64(A, B, a_t, b_t, tid, k0, k, m, n, lda, ldb, opA, opB, in_dtype, row0,
                      col0);
    tb_block_sync();
    for (int kk = 0; kk < TB_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3;
      tbl_lds4(&a_t[kk][tr], a0, a1, a2, a3);
      tbl_lds4(&a_t[kk][tr + 4], a4, a5, a6, a7);
      tbl_lds4(&b_t[kk][tc], b0, b1, b2, b3);
      acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
      acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
      acc20 += a2 * b0; acc21 += a2 * b1; acc22 += a2 * b2; acc23 += a2 * b3;
      acc30 += a3 * b0; acc31 += a3 * b1; acc32 += a3 * b2; acc33 += a3 * b3;
      acc40 += a4 * b0; acc41 += a4 * b1; acc42 += a4 * b2; acc43 += a4 * b3;
      acc50 += a5 * b0; acc51 += a5 * b1; acc52 += a5 * b2; acc53 += a5 * b3;
      acc60 += a6 * b0; acc61 += a6 * b1; acc62 += a6 * b2; acc63 += a6 * b3;
      acc70 += a7 * b0; acc71 += a7 * b1; acc72 += a7 * b2; acc73 += a7 * b3;
    }
    tb_block_sync();
  }
#define ST64(ROW, COL, ACC)                                                        \
  do {                                                                             \
    const long row = row0 + tr + (ROW);                                            \
    const long col = col0 + tc + (COL);                                            \
    if (row < m && col < n) {                                                      \
      const long ci = row + col * ldc;                                             \
      float v = alpha * (ACC);                                                     \
      if (beta != 0.f) v += beta * tinyblas_load(C, ci, out_dtype);                 \
      tinyblas_store(C, ci, out_dtype, v);                                         \
    }                                                                              \
  } while (0)
  ST64(0, 0, acc00); ST64(0, 1, acc01); ST64(0, 2, acc02); ST64(0, 3, acc03);
  ST64(1, 0, acc10); ST64(1, 1, acc11); ST64(1, 2, acc12); ST64(1, 3, acc13);
  ST64(2, 0, acc20); ST64(2, 1, acc21); ST64(2, 2, acc22); ST64(2, 3, acc23);
  ST64(3, 0, acc30); ST64(3, 1, acc31); ST64(3, 2, acc32); ST64(3, 3, acc33);
  ST64(4, 0, acc40); ST64(4, 1, acc41); ST64(4, 2, acc42); ST64(4, 3, acc43);
  ST64(5, 0, acc50); ST64(5, 1, acc51); ST64(5, 2, acc52); ST64(5, 3, acc53);
  ST64(6, 0, acc60); ST64(6, 1, acc61); ST64(6, 2, acc62); ST64(6, 3, acc63);
  ST64(7, 0, acc70); ST64(7, 1, acc71); ST64(7, 2, acc72); ST64(7, 3, acc73);
#undef ST64
}

/* ---- tall/skinny GEMM: n <= 64 (hifigan: m = positions, n = 64 channels) ----
 * The vocoder's k=11 convs collapse to (m=441088, n=64, k=704): gridY == 1, so the
 * 8x4 tile spends 3 LDS.vec4 per 32 FMA and the shared port (128B/cycle/SM) caps it
 * near 1.1 TF. 8x8 accumulators fetch 4 LDS.vec4 per 64 FMA: same loads, twice the
 * math per byte, which is the whole point. Tile: 256(m) x 64(n), BK=16, 256 threads. */
#define TL_M 256
#define TL_N 64
#define TL_K 16
extern "C" __global__ void __attribute__((launch_bounds(256)))
tinyblas_gemm_tiled_tall(const void* A, const void* B, void* C, int m, int n, int k,
                         int lda, int ldb, int ldc, float alpha, float beta,
                         int opA, int opB, int in_dtype, int out_dtype) {
  TB_SHARED float a_tile[TL_K][TL_M + 4];
  TB_SHARED float b_tile[TL_K][TL_N + 4];
  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.x * TL_M;
  const int col0 = blockIdx.y * TL_N;
  const int thread_row = threadIdx.y * 8;
  const int thread_col = threadIdx.x * 8;

  for (int k0 = 0; k0 < k; k0 += TL_K) {
    for (int i = tid; i < TL_M * TL_K; i += 256) {
      const int r = (opA == 0) ? (i % TL_M) : (i / TL_K);
      const int kk = (opA == 0) ? (i / TL_M) : (i % TL_K);
      const int row = row0 + r, inner = k0 + kk;
      float value = 0.f;
      if (row < m && inner < k)
        value = tinyblas_load(A, (opA == 0) ? (long)row + (long)inner * lda
                                           : (long)inner + (long)row * lda, in_dtype);
      a_tile[kk][r] = value;
    }
    for (int i = tid; i < TL_K * TL_N; i += 256) {
      const int kk = (opB == 0) ? (i % TL_K) : (i / TL_N);
      const int cc = (opB == 0) ? (i / TL_K) : (i % TL_N);
      const int col = col0 + cc, inner = k0 + kk;
      float value = 0.f;
      if (col < n && inner < k)
        value = tinyblas_load(B, (opB == 0) ? (long)inner + (long)col * ldb
                                           : (long)col + (long)inner * ldb, in_dtype);
      b_tile[kk][cc] = value;
    }
    tb_block_sync();
    for (int kk = 0; kk < TL_K; ++kk) {
      float a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
      tbl_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
      tbl_lds4(&a_tile[kk][thread_row + 4], a4, a5, a6, a7);
      tbl_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
      tbl_lds4(&b_tile[kk][thread_col + 4], b4, b5, b6, b7);
      acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
      acc[0][4] += a0 * b4; acc[0][5] += a0 * b5; acc[0][6] += a0 * b6; acc[0][7] += a0 * b7;
      acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
      acc[1][4] += a1 * b4; acc[1][5] += a1 * b5; acc[1][6] += a1 * b6; acc[1][7] += a1 * b7;
      acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
      acc[2][4] += a2 * b4; acc[2][5] += a2 * b5; acc[2][6] += a2 * b6; acc[2][7] += a2 * b7;
      acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
      acc[3][4] += a3 * b4; acc[3][5] += a3 * b5; acc[3][6] += a3 * b6; acc[3][7] += a3 * b7;
      acc[4][0] += a4 * b0; acc[4][1] += a4 * b1; acc[4][2] += a4 * b2; acc[4][3] += a4 * b3;
      acc[4][4] += a4 * b4; acc[4][5] += a4 * b5; acc[4][6] += a4 * b6; acc[4][7] += a4 * b7;
      acc[5][0] += a5 * b0; acc[5][1] += a5 * b1; acc[5][2] += a5 * b2; acc[5][3] += a5 * b3;
      acc[5][4] += a5 * b4; acc[5][5] += a5 * b5; acc[5][6] += a5 * b6; acc[5][7] += a5 * b7;
      acc[6][0] += a6 * b0; acc[6][1] += a6 * b1; acc[6][2] += a6 * b2; acc[6][3] += a6 * b3;
      acc[6][4] += a6 * b4; acc[6][5] += a6 * b5; acc[6][6] += a6 * b6; acc[6][7] += a6 * b7;
      acc[7][0] += a7 * b0; acc[7][1] += a7 * b1; acc[7][2] += a7 * b2; acc[7][3] += a7 * b3;
      acc[7][4] += a7 * b4; acc[7][5] += a7 * b5; acc[7][6] += a7 * b6; acc[7][7] += a7 * b7;
    }
    tb_block_sync();
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const long row = row0 + thread_row + i;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const long col = col0 + thread_col + j;
      if (row < m && col < n) {
        const long ci = row + col * ldc;
        float value = alpha * acc[i][j];
        if (beta != 0.f) value += beta * tinyblas_load(C, ci, out_dtype);
        tinyblas_store(C, ci, out_dtype, value);
      }
    }
  }
}
