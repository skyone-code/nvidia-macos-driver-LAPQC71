#!/usr/bin/env python3
"""生成 tinyblas_gemm_tiled_bat64：64x64 tile / 128 线程 / blockIdx.z 选矩阵。

用途：band-attention 那种 m=n=60、k=60~64 的 f32 批量 GEMM。原来的批量内核用
128x64 tile，60 行里只用 60、128 列里只用 60，浪费 >2 倍算力；这里换成刚好装得下
60x60 的 64x64 tile，每个矩阵 1 个 block、128 线程、8x4 每线程（与 256 线程版同一套
寄存器分块与累加顺序，因此每个输出元素的浮点求和顺序不变）。
"""
import sys

import os
TM, TN, TR, TC, THREADS = 64, 64, int(os.environ.get('BAT64_TR', 8)), 4, int(os.environ.get('BAT64_T', 128))
ncols = TN // TC   # 16
nrows = TM // TR   # 8
assert ncols * nrows == THREADS, (ncols, nrows)

L = []
L.append('')
L.append('/* ---- 64x64 tile / 128 threads 的批量变体（band attention 专用）---- */')
L.append('#define PB_M 64')
L.append('#define PB_N 64')
L.append('#define PB_K 16')
L.append('#define PB_THREADS %d' % THREADS)
L.append('#define PB_SHARED __attribute__((shared))')
L.append('#define PB_LAUNCH __attribute__((launch_bounds(%d)))' % THREADS)
L.append('#define pb_sync() __asm__ volatile("bar.sync 0;")')
L.append('')
L.append('extern "C" __global__ void PB_LAUNCH tinyblas_gemm_tiled_bat64(')
L.append('    const void* A, const void* B, void* C, int m, int n, int k,')
L.append('    int lda, int ldb, int ldc, float alpha, float beta,')
L.append('    int opA, int opB, int in_dtype, int out_dtype,')
L.append('    long long stride_a, long long stride_b, long long stride_c) {')
L.append('  {')
L.append('    const int esz = in_dtype == 0 ? 4 : 2;')
L.append('    const int osz = out_dtype == 0 ? 4 : 2;')
L.append('    const long long batch = (long long)blockIdx.z;')
L.append('    A = (const void*)((const char*)A + batch * stride_a * esz);')
L.append('    B = (const void*)((const char*)B + batch * stride_b * esz);')
L.append('    C = (void*)((char*)C + batch * stride_c * osz);')
L.append('  }')
L.append('  PB_SHARED float a_tile[PB_K][PB_M + 4];')
L.append('  PB_SHARED float b_tile[PB_K][PB_N + 4];')
L.append('')
for i in range(TR):
    L.append('  float ' + ', '.join('acc%d%d = 0.f' % (i, j) for j in range(TC)) + ';')
L.append('')
L.append('  const int tid = threadIdx.y * blockDim.x + threadIdx.x;')
L.append('  const int row0 = blockIdx.x * PB_M;')
L.append('  const int col0 = blockIdx.y * PB_N;')
L.append('  const int thread_row = (tid / %d) * %d;' % (ncols, TR))
L.append('  const int thread_col = (tid %% %d) * %d;' % (ncols, TC))
L.append('')
L.append('  for (int k0 = 0; k0 < k; k0 += PB_K) {')
L.append('    for (int i = tid; i < PB_M * PB_K; i += PB_THREADS) {')
L.append('      const int r = (opA == 0) ? (i % PB_M) : (i / PB_K);')
L.append('      const int kk = (opA == 0) ? (i / PB_M) : (i % PB_K);')
L.append('      const int row = row0 + r, inner = k0 + kk;')
L.append('      float value = 0.f;')
L.append('      if (row < m && inner < k)')
L.append('        value = tinyblas_load(A, (opA == 0) ? (long)row + (long)inner * lda')
L.append('                                         : (long)inner + (long)row * lda, in_dtype);')
L.append('      a_tile[kk][r] = value;')
L.append('    }')
L.append('    for (int i = tid; i < PB_K * PB_N; i += PB_THREADS) {')
L.append('      const int kk = (opB == 0) ? (i % PB_K) : (i / PB_N);')
L.append('      const int cc = (opB == 0) ? (i / PB_K) : (i % PB_N);')
L.append('      const int col = col0 + cc, inner = k0 + kk;')
L.append('      float value = 0.f;')
L.append('      if (col < n && inner < k)')
L.append('        value = tinyblas_load(B, (opB == 0) ? (long)inner + (long)col * ldb')
L.append('                                         : (long)col + (long)inner * ldb, in_dtype);')
L.append('      b_tile[kk][cc] = value;')
L.append('    }')
L.append('    pb_sync();')
L.append('    for (int kk = 0; kk < PB_K; ++kk) {')
for i in range(TR):
    L.append('      const float a%d = a_tile[kk][thread_row + %d];' % (i, i))
for j in range(TC):
    L.append('      const float b%d = b_tile[kk][thread_col + %d];' % (j, j))
for i in range(TR):
    L.append('      ' + ' '.join('acc%d%d += a%d * b%d;' % (i, j, i, j) for j in range(TC)))
L.append('    }')
L.append('    pb_sync();')
L.append('  }')
L.append('')
L.append('#define PB_STORE(ROW, COL, ACC)                                                 \\')
L.append('  do {                                                                          \\')
L.append('    const long row = row0 + thread_row + (ROW);                                 \\')
L.append('    const long col = col0 + thread_col + (COL);                                  \\')
L.append('    if (row < m && col < n) {                                                   \\')
L.append('      const long ci = row + col * ldc;                                          \\')
L.append('      float value = alpha * (ACC);                                              \\')
L.append('      if (beta != 0.f) value += beta * tinyblas_load(C, ci, out_dtype);          \\')
L.append('      tinyblas_store(C, ci, out_dtype, value);                                  \\')
L.append('    }                                                                           \\')
L.append('  } while (0)')
L.append('')
for i in range(TR):
    L.append('  ' + ' '.join('PB_STORE(%d, %d, acc%d%d);' % (i, j, i, j) for j in range(TC)))
L.append('#undef PB_STORE')
L.append('}')

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'tinyblas_gemm_bat64.inc'
    open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('wrote %s (%d lines)' % (out, len(L)))