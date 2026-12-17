#include "gemm_batched_ptrarray_abi.h"
#include "gemm_device_helpers.h"

#include <stdint.h>

extern "C" __global__ void
nvk_cublas_gemm_batched_ptrarray(
    nvk_cublas_gemm_batched_ptrarray_params params)
{
    const uint64_t matrix_size = (uint64_t)params.m * params.n;
    const uint64_t output_count = matrix_size * params.batch_count;
    const uint64_t flat = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= output_count || matrix_size == 0)
        return;

    const uint64_t batch = flat / matrix_size;
    const uint64_t matrix_index = flat - batch * matrix_size;
    const uint64_t row = matrix_index % params.m;
    const uint64_t col = matrix_index / params.m;
    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)params.a_array;
    const uint64_t *b_addresses = (const uint64_t *)(uintptr_t)params.b_array;
    const uint64_t *c_addresses = (const uint64_t *)(uintptr_t)params.c_array;

    float sum = 0.0f;
    if (params.alpha != 0.0f && params.k != 0) {
        const uint64_t a = a_addresses[batch];
        const uint64_t b = b_addresses[batch];
        for (uint64_t inner = 0; inner < params.k; ++inner) {
            const uint64_t a_index = params.op_a == 0
                ? row + inner * params.lda
                : inner + row * params.lda;
            const uint64_t b_index = params.op_b == 0
                ? inner + col * params.ldb
                : col + inner * params.ldb;
            const float av = nvk_gemm_load(a, a_index, params.input_type);
            const float bv = nvk_gemm_load(b, b_index, params.input_type);
            sum = nvk_gemm_fma(av, bv, sum);
        }
    }

    const uint64_t c = c_addresses[batch];
    const uint64_t c_index = row + col * params.ldc;
    float result = params.alpha * sum;
    if (params.beta != 0.0f) {
        const float old_c = nvk_gemm_load(c, c_index, params.output_type);
        result = nvk_gemm_fma(params.beta, old_c, result);
    }
    nvk_gemm_store(c, c_index, params.output_type, result);
}

/*
 * Tiled form of the same GEMM, chosen by the host when the module has it.
 * The per-element kernel above re-read A and B from global memory for every
 * output and ran llama.cpp's attention products (cublasGemmBatchedEx, no
 * flash attention) at ~0.14 TFLOP/s on an RTX 5060: 83% of a 604-token
 * prompt. Each 256-thread block here computes a 64x64 tile of one batch
 * entry from 16-deep shared-memory slices, 4x4 outputs per thread. Loads
 * walk the contiguous axis of each operand (it differs by op_a/op_b), and
 * arithmetic, types and the alpha/beta epilogue are those of the kernel above.
 * Grid: (ceil(m/64), ceil(n/64), batch_count), block: 256.
 */
/* Built without the CUDA headers (-nocudainc): spell the attributes directly. */
#define NVK_SHARED __attribute__((shared))
#define NVK_LAUNCH_BOUNDS_256 __attribute__((launch_bounds(256)))
/* 不用 __nvvm_barrier_sync：clang/nvJitLink 会把它降成对 __cuda_sm70_barrier_sync_0 帮助函数的 call，而本运行时的模块加载器
 * 只映射入口自己的 .text，跨函数 CAL 会打到未映射内存（GPU fault）。
 * 直接内联 bar.sync，ptxas 会原地展开。
 * "memory" clobber 让编译器不把共享内存读写跨过屏障重排（同 conv2d/tinyblas/gemm_tiled）。 */
#define nvk_block_sync() __asm__ volatile("bar.sync 0;" ::: "memory")
#define NVK_TILE_M 64
#define NVK_TILE_N 64
#define NVK_TILE_K 16

extern "C" __global__ void NVK_LAUNCH_BOUNDS_256
nvk_cublas_gemm_batched_ptrarray_tiled(
    nvk_cublas_gemm_batched_ptrarray_params params)
{
    NVK_SHARED float a_tile[NVK_TILE_K][NVK_TILE_M + 4];
    NVK_SHARED float b_tile[NVK_TILE_K][NVK_TILE_N + 4];
    const uint32_t batch = blockIdx.z;
    const uint32_t row0 = blockIdx.x * NVK_TILE_M;
    const uint32_t col0 = blockIdx.y * NVK_TILE_N;
    const uint32_t tid = threadIdx.x;
    const uint32_t thread_row = (tid / 16u) * 4u;
    const uint32_t thread_col = (tid % 16u) * 4u;
    if (batch >= params.batch_count)
        return;
    const uint64_t a = ((const uint64_t *)(uintptr_t)params.a_array)[batch];
    const uint64_t b = ((const uint64_t *)(uintptr_t)params.b_array)[batch];
    const uint64_t c = ((const uint64_t *)(uintptr_t)params.c_array)[batch];

    /* acc 放共享内存而不是寄存器数组：本运行时不映射 .local 栈，而 llc 在
     * 跨 bar.sync 的长循环里会把寄存器数组溢出到 local（运行期挂死）。
     * 每线程 16 个 float，256 线程共 16KB，加上 8.5KB 的 a/b tile 仍在
     * sm_75 的 64KB 静态共享上限之内。 */
    NVK_SHARED float acc_tile[256][16];
    for (int i = 0; i < 16; ++i)
        acc_tile[tid][i] = 0.0f;

    if (params.alpha != 0.0f && params.k != 0) {
        for (uint32_t k0 = 0; k0 < params.k; k0 += NVK_TILE_K) {
            for (uint32_t i = tid; i < NVK_TILE_M * NVK_TILE_K; i += 256u) {
                /* op_a == 0: rows are contiguous; op_a != 0: k is contiguous. */
                const uint32_t r = params.op_a == 0 ? i % NVK_TILE_M : i / NVK_TILE_K;
                const uint32_t kk = params.op_a == 0 ? i / NVK_TILE_M : i % NVK_TILE_K;
                const uint64_t row = row0 + r, inner = k0 + kk;
                float value = 0.0f;
                if (row < params.m && inner < params.k)
                    value = nvk_gemm_load(a, params.op_a == 0 ? row + inner * params.lda
                                                              : inner + row * params.lda,
                                          params.input_type);
                a_tile[kk][r] = value;
            }
            for (uint32_t i = tid; i < NVK_TILE_K * NVK_TILE_N; i += 256u) {
                /* op_b == 0: k is contiguous; op_b != 0: columns are contiguous. */
                const uint32_t kk = params.op_b == 0 ? i % NVK_TILE_K : i / NVK_TILE_N;
                const uint32_t cc = params.op_b == 0 ? i / NVK_TILE_K : i % NVK_TILE_N;
                const uint64_t col = col0 + cc, inner = k0 + kk;
                float value = 0.0f;
                if (col < params.n && inner < params.k)
                    value = nvk_gemm_load(b, params.op_b == 0 ? inner + col * params.ldb
                                                              : col + inner * params.ldb,
                                          params.input_type);
                b_tile[kk][cc] = value;
            }
            nvk_block_sync();
            for (uint32_t kk = 0; kk < NVK_TILE_K; ++kk) {
                const float a0 = a_tile[kk][thread_row + 0];
                const float a1 = a_tile[kk][thread_row + 1];
                const float a2 = a_tile[kk][thread_row + 2];
                const float a3 = a_tile[kk][thread_row + 3];
                const float b0 = b_tile[kk][thread_col + 0];
                const float b1 = b_tile[kk][thread_col + 1];
                const float b2 = b_tile[kk][thread_col + 2];
                const float b3 = b_tile[kk][thread_col + 3];
                acc_tile[tid][0] = nvk_gemm_fma(a0, b0, acc_tile[tid][0]);
                acc_tile[tid][1] = nvk_gemm_fma(a0, b1, acc_tile[tid][1]);
                acc_tile[tid][2] = nvk_gemm_fma(a0, b2, acc_tile[tid][2]);
                acc_tile[tid][3] = nvk_gemm_fma(a0, b3, acc_tile[tid][3]);
                acc_tile[tid][4] = nvk_gemm_fma(a1, b0, acc_tile[tid][4]);
                acc_tile[tid][5] = nvk_gemm_fma(a1, b1, acc_tile[tid][5]);
                acc_tile[tid][6] = nvk_gemm_fma(a1, b2, acc_tile[tid][6]);
                acc_tile[tid][7] = nvk_gemm_fma(a1, b3, acc_tile[tid][7]);
                acc_tile[tid][8] = nvk_gemm_fma(a2, b0, acc_tile[tid][8]);
                acc_tile[tid][9] = nvk_gemm_fma(a2, b1, acc_tile[tid][9]);
                acc_tile[tid][10] = nvk_gemm_fma(a2, b2, acc_tile[tid][10]);
                acc_tile[tid][11] = nvk_gemm_fma(a2, b3, acc_tile[tid][11]);
                acc_tile[tid][12] = nvk_gemm_fma(a3, b0, acc_tile[tid][12]);
                acc_tile[tid][13] = nvk_gemm_fma(a3, b1, acc_tile[tid][13]);
                acc_tile[tid][14] = nvk_gemm_fma(a3, b2, acc_tile[tid][14]);
                acc_tile[tid][15] = nvk_gemm_fma(a3, b3, acc_tile[tid][15]);
            }
            nvk_block_sync();
        }
    }

    /* 注意：本运行时不为内核映射 .local 栈（EIATTR_FRAME_SIZE 只作属性上报，
     * launch 管线不分配），任何溢出到 local 的内核都会挂死。因此这里的
     * epilogue 完全展开、不含 continue 形态的提前退出，保证 acc 全程留在
     * 寄存器；构建脚本会用 grep 校验产物里没有 .local/%SP。 */
    if (params.beta == 0.0f) {
        nvk_gemm_store(c, row0 + thread_row + 0 + (col0 + thread_col + 0) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][0]);
        nvk_gemm_store(c, row0 + thread_row + 0 + (col0 + thread_col + 1) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][1]);
        nvk_gemm_store(c, row0 + thread_row + 0 + (col0 + thread_col + 2) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][2]);
        nvk_gemm_store(c, row0 + thread_row + 0 + (col0 + thread_col + 3) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][3]);
        nvk_gemm_store(c, row0 + thread_row + 1 + (col0 + thread_col + 0) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][4]);
        nvk_gemm_store(c, row0 + thread_row + 1 + (col0 + thread_col + 1) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][5]);
        nvk_gemm_store(c, row0 + thread_row + 1 + (col0 + thread_col + 2) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][6]);
        nvk_gemm_store(c, row0 + thread_row + 1 + (col0 + thread_col + 3) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][7]);
        nvk_gemm_store(c, row0 + thread_row + 2 + (col0 + thread_col + 0) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][8]);
        nvk_gemm_store(c, row0 + thread_row + 2 + (col0 + thread_col + 1) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][9]);
        nvk_gemm_store(c, row0 + thread_row + 2 + (col0 + thread_col + 2) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][10]);
        nvk_gemm_store(c, row0 + thread_row + 2 + (col0 + thread_col + 3) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][11]);
        nvk_gemm_store(c, row0 + thread_row + 3 + (col0 + thread_col + 0) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][12]);
        nvk_gemm_store(c, row0 + thread_row + 3 + (col0 + thread_col + 1) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][13]);
        nvk_gemm_store(c, row0 + thread_row + 3 + (col0 + thread_col + 2) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][14]);
        nvk_gemm_store(c, row0 + thread_row + 3 + (col0 + thread_col + 3) * params.ldc,
                       params.output_type, params.alpha * acc_tile[tid][15]);
    } else {
        for (int i = 0; i < 4; ++i) {
            const uint64_t row = row0 + thread_row + (uint32_t)i;
            const bool row_ok = row < params.m;
            for (int j = 0; j < 4; ++j) {
                const uint64_t col = col0 + thread_col + (uint32_t)j;
                if (!row_ok || col >= params.n)
                    continue;
                const uint64_t c_index = row + col * params.ldc;
                const float old_c = nvk_gemm_load(c, c_index, params.output_type);
                nvk_gemm_store(c, c_index, params.output_type,
                               nvk_gemm_fma(params.beta, old_c,
                                            params.alpha * acc_tile[tid][(uint32_t)i * 4u + (uint32_t)j]));
            }
        }
    }
}
