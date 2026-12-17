
/* ---- 64x64 tile / 128 threads 的批量变体（band attention 专用）---- */
#define PB_M 64
#define PB_N 64
#define PB_K 16
#define PB_THREADS 256
#define PB_SHARED __attribute__((shared))
#define PB_LAUNCH __attribute__((launch_bounds(256)))
#define pb_sync() __asm__ volatile("bar.sync 0;")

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
