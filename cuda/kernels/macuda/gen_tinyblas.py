#!/usr/bin/env python3
"""生成 tinyblas_gemm_tiled：任意 (TM,TN,TR,TC)，256 线程，TM*TN/256 == TR*TC。"""
import sys

def gen(TM, TN, TR, TC):
    ncols = TN // TC
    nrows = TM // TR
    assert ncols * nrows == 256, (ncols, nrows)
    assert TR * TC <= 64
    head = open('tinyblas_gemm_f32.cu.head', encoding='utf-8').read()
    acc = []
    for i in range(TR):
        acc.append('  float ' + ', '.join('acc%d%d = 0.f' % (i, j) for j in range(TC)) + ';')
    src = [head,
           '#define TB_M %d' % TM, '#define TB_N %d' % TN, '#define TB_K 16',
           '#define TB_THREADS 256', '',
           '#define TB_SHARED __attribute__((shared))',
           '#define TB_LAUNCH_BOUNDS __attribute__((launch_bounds(256)))',
           '#define tb_block_sync() __asm__ volatile("bar.sync 0;")', '',
           'extern "C" __global__ void TB_LAUNCH_BOUNDS tinyblas_gemm_tiled(',
           '    const void* A, const void* B, void* C, int m, int n, int k,',
           '    int lda, int ldb, int ldc, float alpha, float beta,',
           '    int opA, int opB, int in_dtype, int out_dtype) {',
           '  TB_SHARED float a_tile[TB_K][TB_M + 4];',
           '  TB_SHARED float b_tile[TB_K][TB_N + 4];', '',
           '\n'.join(acc), '',
           '  const int tid = threadIdx.y * blockDim.x + threadIdx.x;',
           '  const int row0 = blockIdx.x * TB_M;',
           '  const int col0 = blockIdx.y * TB_N;',
           '  const int thread_row = (tid / %d) * %d;' % (ncols, TR),
           '  const int thread_col = (tid %% %d) * %d;' % (ncols, TC), '',
           '  for (int k0 = 0; k0 < k; k0 += TB_K) {',
           '    for (int i = tid; i < TB_M * TB_K; i += TB_THREADS) {',
           '      const int r = (opA == 0) ? (i % TB_M) : (i / TB_K);',
           '      const int kk = (opA == 0) ? (i / TB_M) : (i % TB_K);',
           '      const int row = row0 + r, inner = k0 + kk;',
           '      float value = 0.f;',
           '      if (row < m && inner < k)',
           '        value = tinyblas_load(A, (opA == 0) ? (long)row + (long)inner * lda',
           '                                           : (long)inner + (long)row * lda, in_dtype);',
           '      a_tile[kk][r] = value;',
           '    }',
           '    for (int i = tid; i < TB_K * TB_N; i += TB_THREADS) {',
           '      const int kk = (opB == 0) ? (i % TB_K) : (i / TB_N);',
           '      const int cc = (opB == 0) ? (i / TB_K) : (i % TB_N);',
           '      const int col = col0 + cc, inner = k0 + kk;',
           '      float value = 0.f;',
           '      if (col < n && inner < k)',
           '        value = tinyblas_load(B, (opB == 0) ? (long)inner + (long)col * ldb',
           '                                           : (long)col + (long)inner * ldb, in_dtype);',
           '      b_tile[kk][cc] = value;',
           '    }',
           '    tb_block_sync();',
           '    for (int kk = 0; kk < TB_K; ++kk) {']
    for i in range(TR):
        src.append('      const float a%d = a_tile[kk][thread_row + %d];' % (i, i))
    for j in range(TC):
        src.append('      const float b%d = b_tile[kk][thread_col + %d];' % (j, j))
    for i in range(TR):
        src.append('      ' + ' '.join('acc%d%d += a%d * b%d;' % (i, j, i, j) for j in range(TC)))
    src += ['    }', '    tb_block_sync();', '  }', '',
            '#define TB_STORE(ROW, COL, ACC)                                                  \\',
            '  do {                                                                           \\',
            '    const long row = row0 + thread_row + (ROW);                                  \\',
            '    const long col = col0 + thread_col + (COL);                                   \\',
            '    if (row < m && col < n) {                                                    \\',
            '      const long ci = row + col * ldc;                                           \\',
            '      float value = alpha * (ACC);                                               \\',
            '      if (beta != 0.f) value += beta * tinyblas_load(C, ci, out_dtype);           \\',
            '      tinyblas_store(C, ci, out_dtype, value);                                    \\',
            '    }                                                                            \\',
            '  } while (0)', '']
    step = 4 if TC >= 4 else TC
    for i in range(TR):
        for s in range(0, TC, step):
            src.append('  ' + ' '.join('TB_STORE(%d, %d, acc%d%d);' % (i, j, i, j) for j in range(s, s + step)))
    src += ['#undef TB_STORE', '}', '']
    return '\n'.join(src)

if __name__ == '__main__':
    TM, TN, TR, TC = (int(x) for x in sys.argv[1:5])
    open('tinyblas_gemm_f32.cu', 'w', encoding='utf-8').write(gen(TM, TN, TR, TC))
    print('generated %dx%d tile, %dx%d per thread' % (TM, TN, TR, TC))
