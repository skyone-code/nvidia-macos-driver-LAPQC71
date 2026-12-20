/* Extended fused implicit-GEMM convolution kernels.
 *
 * Included at the end of conv2d_f32.cu so all entries stay in the same
 * conv2d_f32.sm_75.cubin (one cubin to deploy, one module per handle).
 *
 * HMMA kernels (sm_75, PTX 7.1):
 *   nvk_conv1d_igemm_f16[_k3|_k5|_k7|_k10|_k11]
 *   nvk_conv2d_igemm_f16[_k1|_k3|_k7]
 *   nvk_conv1d_igemm_dx_f16
 *   nvk_conv2d_igemm_dx_f16[_k4]
 * FP32-FMA tiled kernels (fallback / bf16 / f32 dx):
 *   nvk_conv1d_igemm_dx_f32, nvk_conv2d_igemm_dx_f32
 *   nvk_conv1d_igemm_bf16, nvk_conv2d_igemm_bf16
 *   nvk_conv2d_igemm_dx_bf16
 * Grouped / depthwise forward:
 *   nvk_conv1d_dw_f16/f32, nvk_conv2d_dw_f16/f32
 */
#include "conv_igemm_abi.h"

#define CI_HMMA_TILE 64
#define CI_HMMA_KTILE 32
#define CI_HMMA_PITCH 40

static __attribute__((device, always_inline)) unsigned
ci_smem_base(const void *pointer)
{
    unsigned long long address;
    __asm__ volatile("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(pointer));
    return (unsigned)(address & 0xffffffffu);
}

static __attribute__((device, always_inline)) uint16_t
ci_f32_to_f16_bits(float x)
{
    uint16_t h;
    __asm__("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

static __attribute__((device, always_inline)) void
ci_ldmatrix_x4(unsigned address, unsigned *r0, unsigned *r1,
               unsigned *r2, unsigned *r3)
{
    __asm__ volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(*r0), "=r"(*r1), "=r"(*r2), "=r"(*r3)
        : "r"(address));
}

static __attribute__((device, always_inline)) void
ci_hmma_mma(float *d0, float *d1, float *d2, float *d3,
            unsigned a0, unsigned a1, unsigned b0)
{
    __asm__("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
            : "+f"(*d0), "+f"(*d1), "+f"(*d2), "+f"(*d3)
            : "r"(a0), "r"(a1), "r"(b0));
}

static __attribute__((device, always_inline)) void
ci_sts8(uint16_t *dst, const uint16_t values[8])
{
    const uint32_t q0 = (uint32_t)values[0] | ((uint32_t)values[1] << 16);
    const uint32_t q1 = (uint32_t)values[2] | ((uint32_t)values[3] << 16);
    const uint32_t q2 = (uint32_t)values[4] | ((uint32_t)values[5] << 16);
    const uint32_t q3 = (uint32_t)values[6] | ((uint32_t)values[7] << 16);
    const unsigned address = ci_smem_base(dst);
    __asm__ volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                     :
                     : "r"(address), "r"(q0), "r"(q1), "r"(q2), "r"(q3)
                     : "memory");
}

static __attribute__((device, always_inline)) void
ci_sts4(uint16_t *dst, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3)
{
    const unsigned address = ci_smem_base(dst);
    __asm__ volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                     :
                     : "r"(address), "r"(q0), "r"(q1), "r"(q2), "r"(q3)
                     : "memory");
}

static __attribute__((device, always_inline)) void
ci_sts_u16(uint16_t *dst, uint16_t value)
{
    const unsigned address = ci_smem_base(dst);
    __asm__ volatile("st.shared.u16 [%0], %1;" : : "r"(address), "h"(value)
                     : "memory");
}

static __attribute__((device, always_inline)) void
ci_lds4(const uint16_t *src, uint32_t *q0, uint32_t *q1,
        uint32_t *q2, uint32_t *q3)
{
    const unsigned address = ci_smem_base(src);
    __asm__ volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(*q0), "=r"(*q1), "=r"(*q2), "=r"(*q3)
                     : "r"(address));
}

static __attribute__((device, always_inline)) void
ci_stg4(uint64_t address, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3)
{
    __asm__ volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :
                     : "l"(address), "r"(q0), "r"(q1), "r"(q2), "r"(q3)
                     : "memory");
}


/* Cooperative coalesced staging of a 64x32 f16 B tile (weights [N][K],
 * row-major).  The old per-thread B loads had warp lanes walking N, which
 * turned every 2-byte weight read into a separate 32-byte sector; here four
 * lanes cover one 32-half K row with 16-byte vector loads. */
static __attribute__((device, always_inline)) void
ci_ld_global_u32x4(uint64_t address, uint32_t *q0, uint32_t *q1,
                   uint32_t *q2, uint32_t *q3)
{
    __asm__ volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(*q0), "=r"(*q1), "=r"(*q2), "=r"(*q3)
                     : "l"(address));
}

static __attribute__((device, always_inline)) void
ci_stage_b_f16(uint16_t *b_stage, uint64_t w_base, int K, int N,
               int col0, int k0, int tid)
{
    const int sub = tid & 3;
    const int grp = tid >> 2;          /* 0..31, second half is +32 */
    const int col = sub * 8;
    const int kcol = k0 + col;
    const bool aligned = ((K & 7) == 0);
    _Pragma("unroll") for (int it = 0; it < 2; ++it) {
        const int r = grp + it * 32;
        const int gn = col0 + r;
        uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (gn < N && kcol < K) {
            const int64_t off = (int64_t)gn * K + kcol;
            if (aligned && kcol + 8 <= K) {
                ci_ld_global_u32x4(w_base + (uint64_t)off * 2u,
                                   &q0, &q1, &q2, &q3);
            } else {
                uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                const uint16_t *src = (const uint16_t *)(uintptr_t)w_base + off;
                int n = K - kcol;
                if (n > 8) n = 8;
                for (int i = 0; i < n; ++i) tmp[i] = src[i];
                q0 = (uint32_t)tmp[0] | ((uint32_t)tmp[1] << 16);
                q1 = (uint32_t)tmp[2] | ((uint32_t)tmp[3] << 16);
                q2 = (uint32_t)tmp[4] | ((uint32_t)tmp[5] << 16);
                q3 = (uint32_t)tmp[6] | ((uint32_t)tmp[7] << 16);
            }
        }
        ci_sts4(&b_stage[r * CI_HMMA_PITCH + col], q0, q1, q2, q3);
    }
}

/* 256-thread variant: one row per four lanes, 8 halves per lane. */
static __attribute__((device, always_inline)) void
ci_stage_b_f16_256(uint16_t *b_stage, uint64_t w_base, int K, int N,
                   int col0, int k0, int tid)
{
    const int r = tid >> 2;            /* 0..63 */
    const int col = (tid & 3) * 8;
    const int gn = col0 + r;
    const int kcol = k0 + col;
    uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (gn < N && kcol < K) {
        const int64_t off = (int64_t)gn * K + kcol;
        if (((K & 7) == 0) && kcol + 8 <= K) {
            ci_ld_global_u32x4(w_base + (uint64_t)off * 2u,
                               &q0, &q1, &q2, &q3);
        } else {
            uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint16_t *src = (const uint16_t *)(uintptr_t)w_base + off;
            int n = K - kcol;
            if (n > 8) n = 8;
            for (int i = 0; i < n; ++i) tmp[i] = src[i];
            q0 = (uint32_t)tmp[0] | ((uint32_t)tmp[1] << 16);
            q1 = (uint32_t)tmp[2] | ((uint32_t)tmp[3] << 16);
            q2 = (uint32_t)tmp[4] | ((uint32_t)tmp[5] << 16);
            q3 = (uint32_t)tmp[6] | ((uint32_t)tmp[7] << 16);
        }
    }
    ci_sts4(&b_stage[r * CI_HMMA_PITCH + col], q0, q1, q2, q3);
}

/* 64x64 block tile, 4 warps in a 2x2 grid, warp tile 32x32.
 * Shared A/B rows are [row][k] with a 16-byte aligned pitch of 40 halves. */
static __attribute__((device, always_inline)) void
ci_hmma_tile(const uint16_t *a_stage, const uint16_t *b_stage,
             int lane, int warp, float acc[2][4][4])
{
    const unsigned a_base = ci_smem_base(a_stage);
    const unsigned b_base = ci_smem_base(b_stage);
    const unsigned warp_m = (unsigned)((warp >> 1) * 32);
    const unsigned warp_n = (unsigned)((warp & 1) * 32);
    const unsigned tile_row = (unsigned)((lane >> 3) * 8 + (lane & 7));
    for (unsigned k8 = 0; k8 < 4u; ++k8) {
        const unsigned a_addr =
            a_base + 2u * ((warp_m + tile_row) * CI_HMMA_PITCH + k8 * 8u);
        const unsigned b_addr =
            b_base + 2u * ((warp_n + tile_row) * CI_HMMA_PITCH + k8 * 8u);
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        ci_ldmatrix_x4(a_addr, &a0, &a1, &a2, &a3);
        ci_ldmatrix_x4(b_addr, &b0, &b1, &b2, &b3);
        ci_hmma_mma(&acc[0][0][0], &acc[0][0][1], &acc[0][0][2], &acc[0][0][3],
                    a0, a1, b0);
        ci_hmma_mma(&acc[0][1][0], &acc[0][1][1], &acc[0][1][2], &acc[0][1][3],
                    a0, a1, b1);
        ci_hmma_mma(&acc[0][2][0], &acc[0][2][1], &acc[0][2][2], &acc[0][2][3],
                    a0, a1, b2);
        ci_hmma_mma(&acc[0][3][0], &acc[0][3][1], &acc[0][3][2], &acc[0][3][3],
                    a0, a1, b3);
        ci_hmma_mma(&acc[1][0][0], &acc[1][0][1], &acc[1][0][2], &acc[1][0][3],
                    a2, a3, b0);
        ci_hmma_mma(&acc[1][1][0], &acc[1][1][1], &acc[1][1][2], &acc[1][1][3],
                    a2, a3, b1);
        ci_hmma_mma(&acc[1][2][0], &acc[1][2][1], &acc[1][2][2], &acc[1][2][3],
                    a2, a3, b2);
        ci_hmma_mma(&acc[1][3][0], &acc[1][3][1], &acc[1][3][2], &acc[1][3][3],
                    a2, a3, b3);
    }
}


static __attribute__((device, always_inline)) void
ci_hmma_store_half(uint64_t y_address, int64_t element_index,
                   float accumulator, float alpha, float beta, bool valid)
{
    if (!valid)
        return;
    float value = alpha * accumulator;
    if (beta != 0.0f)
        value += beta * nvk_gemm_load(y_address, (uint64_t)element_index,
                                      NVK_GEMM_TYPE_F16);
    nvk_gemm_store(y_address, (uint64_t)element_index, NVK_GEMM_TYPE_F16, value);
}

static __attribute__((device, always_inline)) int
ci_all_sync(int pred)
{
    int result;
    __asm__ volatile(
        "{ .reg .pred p; setp.ne.u32 p, %1, 0;"
        "  vote.sync.all.pred p, p, 0xffffffff;"
        "  selp.u32 %0, 1, 0, p; }"
        : "=r"(result) : "r"(pred));
    return result;
}

static __attribute__((device, always_inline)) void
ci_ldmatrix_x2(unsigned address, unsigned *r0, unsigned *r1)
{
    __asm__ volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(*r0), "=r"(*r1)
        : "r"(address));
}

/* 32x64 block tile: 2x2 warps, each warp covers 16 rows (M) x 32 cols (N). */
static __attribute__((device, always_inline)) void
ci_hmma_tile_m32(const uint16_t *a_stage, const uint16_t *b_stage,
                 int lane, int warp, float acc[4][4])
{
    const unsigned a_base = ci_smem_base(a_stage);
    const unsigned b_base = ci_smem_base(b_stage);
    const unsigned warp_m = (unsigned)((warp >> 1) * 16);
    const unsigned warp_n = (unsigned)((warp & 1) * 32);
    const unsigned a_tile_row = (unsigned)(lane & 15);
    const unsigned b_tile_row = (unsigned)lane;
    for (unsigned k8 = 0; k8 < 4u; ++k8) {
        const unsigned a_addr =
            a_base + 2u * ((warp_m + a_tile_row) * CI_HMMA_PITCH + k8 * 8u);
        const unsigned b_addr =
            b_base + 2u * ((warp_n + b_tile_row) * CI_HMMA_PITCH + k8 * 8u);
        unsigned a0, a1, b0, b1, b2, b3;
        ci_ldmatrix_x2(a_addr, &a0, &a1);
        ci_ldmatrix_x4(b_addr, &b0, &b1, &b2, &b3);
        ci_hmma_mma(&acc[0][0], &acc[0][1], &acc[0][2], &acc[0][3],
                    a0, a1, b0);
        ci_hmma_mma(&acc[1][0], &acc[1][1], &acc[1][2], &acc[1][3],
                    a0, a1, b1);
        ci_hmma_mma(&acc[2][0], &acc[2][1], &acc[2][2], &acc[2][3],
                    a0, a1, b2);
        ci_hmma_mma(&acc[3][0], &acc[3][1], &acc[3][2], &acc[3][3],
                    a0, a1, b3);
    }
}

#define CI_HMMA_EPILOGUE_HALF_M32(YADDR)                                      \
    do {                                                                       \
        const int _wm = (warp >> 1) * 16;                                      \
        const int _wn = (warp & 1) * 32;                                       \
        const int _fr = lane >> 2;                                             \
        const int _fc = (lane & 3) * 2;                                        \
        const int64_t _bb = (int64_t)batch * N * M;                            \
        _Pragma("unroll") for (int _nt = 0; _nt < 4; ++_nt) {                  \
            const int _col = col0 + _wn + _nt * 8 + _fc;                       \
            const int _ra = row0 + _wm + _fr;                                  \
            const int _rb = _ra + 8;                                           \
            const bool _c0 = _col < N;                                         \
            const bool _c1 = _col + 1 < N;                                     \
            const int64_t _b0 = _bb + (int64_t)_col * M;                       \
            const int64_t _b1 = _bb + (int64_t)(_col + 1) * M;                 \
            ci_hmma_store_half((YADDR), _b0 + _ra, acc[_nt][0],                \
                               p.alpha, p.beta, _c0 && _ra < M);               \
            ci_hmma_store_half((YADDR), _b1 + _ra, acc[_nt][1],                \
                               p.alpha, p.beta, _c1 && _ra < M);               \
            ci_hmma_store_half((YADDR), _b0 + _rb, acc[_nt][2],                \
                               p.alpha, p.beta, _c0 && _rb < M);               \
            ci_hmma_store_half((YADDR), _b1 + _rb, acc[_nt][3],                \
                               p.alpha, p.beta, _c1 && _rb < M);               \
        }                                                                      \
    } while (0)

/* M32 variant for small-M 1D convs (fills more of the 40 SMs). */
template <int KS>
static __attribute__((device, always_inline)) void
ci_conv1d_f16_m32_body(const nvk_conv_igemm_fwd_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[32 * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) int ci_koff[CI_HMMA_KTILE];
    __attribute__((shared)) uint32_t ci_kpack[CI_HMMA_KTILE];

    const int M = p.out_w;
    const int N = p.k;
    const int K = p.c * p.fw;
    const int ksize = KS ? KS : p.fw;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * 32;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 31;
    const int kgroup = tid >> 5;              /* 0..3, 8 k columns each */
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    const uint64_t x_base = p.x;
    const uint64_t w_base = p.w;
    const int64_t row_base =
        (int64_t)batch * p.c * p.width + (int64_t)row_m * p.stride_w - p.pad_w;
    const int iw_base = row_m * p.stride_w - p.pad_w;

    const bool interior = row_valid && iw_base >= 0 &&
        iw_base + (ksize - 1) * p.dilation_w < p.width;
    float acc[4][4];
    for (int nt = 0; nt < 4; ++nt)
        for (int e = 0; e < 4; ++e)
            acc[nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
        if (tid < CI_HMMA_KTILE) {
            const int kk = k0 + tid;
            if (kk < K) {
                const int cc = kk / ksize;
                const int kw = kk - cc * ksize;
                ci_koff[tid] = cc * p.width + kw * p.dilation_w;
                ci_kpack[tid] = (uint32_t)(kw * p.dilation_w);
            } else {
                ci_koff[tid] = 0;
                ci_kpack[tid] = 0;
            }
        }
        ci_stage_b_f16(b_stage, w_base, K, N, col0, k0, tid);
        __asm__ volatile("bar.sync 0;" ::: "memory");
#define CI_1DM_EVAL_X(IN, OUT)                                                \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _ki = _in - k0;                                      \
                const int _iw = iw_base + (int)ci_kpack[_ki];                  \
                if ((unsigned)_iw < (unsigned)p.width)                         \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[                \
                        row_base + ci_koff[_ki]];                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_1DM_PAIR(QA, BASE)                                                 \
        do {                                                                   \
            uint16_t _x0, _x1;                                                 \
            CI_1DM_EVAL_X((BASE), _x0);                                        \
            CI_1DM_EVAL_X((BASE) + 1, _x1);                                    \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
        } while (0)
        const bool fast_tile = (k0 + CI_HMMA_KTILE <= K) &&
            ci_all_sync(interior);
        if (fast_tile) {
            const uint16_t *xp = (const uint16_t *)(uintptr_t)x_base + row_base;
            const int kb = kgroup * 8;
            uint16_t v0 = xp[ci_koff[kb + 0]];
            uint16_t v1 = xp[ci_koff[kb + 1]];
            uint16_t v2 = xp[ci_koff[kb + 2]];
            uint16_t v3 = xp[ci_koff[kb + 3]];
            uint16_t v4 = xp[ci_koff[kb + 4]];
            uint16_t v5 = xp[ci_koff[kb + 5]];
            uint16_t v6 = xp[ci_koff[kb + 6]];
            uint16_t v7 = xp[ci_koff[kb + 7]];
            uint32_t qa0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
            uint32_t qa1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
            uint32_t qa2 = (uint32_t)v4 | ((uint32_t)v5 << 16);
            uint32_t qa3 = (uint32_t)v6 | ((uint32_t)v7 << 16);
            ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
        } else {
            const int kb = kgroup * 8;
            uint32_t qa0, qa1, qa2, qa3;
            CI_1DM_PAIR(qa0, k0 + kb + 0);
            CI_1DM_PAIR(qa1, k0 + kb + 2);
            CI_1DM_PAIR(qa2, k0 + kb + 4);
            CI_1DM_PAIR(qa3, k0 + kb + 6);
            ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
        }
#undef CI_1DM_PAIR
#undef CI_1DM_EVAL_X
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile_m32(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    CI_HMMA_EPILOGUE_HALF_M32(p.y);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv1d_igemm_f16_m32(nvk_conv_igemm_fwd_params p)
{
    ci_conv1d_f16_m32_body<0>(p);
}
#define CI_CONV1D_F16_M32_KERNEL(NAME, KS)                                    \
    extern "C" __global__ void __attribute__((launch_bounds(128)))            \
    NAME(nvk_conv_igemm_fwd_params p)                                         \
    {                                                                         \
        ci_conv1d_f16_m32_body<KS>(p);                                       \
    }
CI_CONV1D_F16_M32_KERNEL(nvk_conv1d_igemm_f16_m32_k3, 3)
CI_CONV1D_F16_M32_KERNEL(nvk_conv1d_igemm_f16_m32_k5, 5)
CI_CONV1D_F16_M32_KERNEL(nvk_conv1d_igemm_f16_m32_k7, 7)
CI_CONV1D_F16_M32_KERNEL(nvk_conv1d_igemm_f16_m32_k10, 10)
CI_CONV1D_F16_M32_KERNEL(nvk_conv1d_igemm_f16_m32_k11, 11)
#undef CI_CONV1D_F16_M32_KERNEL

#define CI_HMMA_EPILOGUE_HALF(YADDR)                                          \
    do {                                                                       \
        const int _wm = (warp >> 1) * 32;                                      \
        const int _wn = (warp & 1) * 32;                                       \
        const int _fr = lane >> 2;                                             \
        const int _fc = (lane & 3) * 2;                                        \
        const int64_t _bb = (int64_t)batch * N * M;                            \
        _Pragma("unroll") for (int _mt = 0; _mt < 2; ++_mt)                    \
            _Pragma("unroll") for (int _nt = 0; _nt < 4; ++_nt) {              \
                const int _col = col0 + _wn + _nt * 8 + _fc;                   \
                const int _ra = row0 + _wm + _mt * 16 + _fr;                   \
                const int _rb = _ra + 8;                                       \
                const bool _c0 = _col < N;                                     \
                const bool _c1 = _col + 1 < N;                                 \
                const int64_t _b0 = _bb + (int64_t)_col * M;                   \
                const int64_t _b1 = _bb + (int64_t)(_col + 1) * M;             \
                ci_hmma_store_half((YADDR), _b0 + _ra, acc[_mt][_nt][0],       \
                                   p.alpha, p.beta, _c0 && _ra < M);           \
                ci_hmma_store_half((YADDR), _b1 + _ra, acc[_mt][_nt][1],       \
                                   p.alpha, p.beta, _c1 && _ra < M);           \
                ci_hmma_store_half((YADDR), _b0 + _rb, acc[_mt][_nt][2],       \
                                   p.alpha, p.beta, _c0 && _rb < M);           \
                ci_hmma_store_half((YADDR), _b1 + _rb, acc[_mt][_nt][3],       \
                                   p.alpha, p.beta, _c1 && _rb < M);           \
            }                                                                  \
    } while (0)

/* ---- f16 conv1d forward (HMMA) ---------------------------------------- */
template <int KS>
static __attribute__((device, always_inline)) void
ci_conv1d_f16_body(const nvk_conv_igemm_fwd_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) int ci_koff[CI_HMMA_KTILE];
    __attribute__((shared)) uint32_t ci_kpack[CI_HMMA_KTILE];

    const int M = p.out_w;
    const int N = p.k;
    const int K = p.c * p.fw;
    const int ksize = KS ? KS : p.fw;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * CI_HMMA_TILE;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 63;
    const int kgroup = tid >> 6;               /* 0: k 0..15, 1: k 16..31 */
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    const uint64_t x_base = p.x;
    const uint64_t w_base = p.w;
    const int64_t row_base =
        (int64_t)batch * p.c * p.width + (int64_t)row_m * p.stride_w - p.pad_w;
    const int iw_base = row_m * p.stride_w - p.pad_w;

    const bool interior = row_valid && iw_base >= 0 &&
        iw_base + (ksize - 1) * p.dilation_w < p.width;
    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
        if (tid < CI_HMMA_KTILE) {
            const int kk = k0 + tid;
            if (kk < K) {
                const int cc = kk / ksize;
                const int kw = kk - cc * ksize;
                ci_koff[tid] = cc * p.width + kw * p.dilation_w;
                ci_kpack[tid] = (uint32_t)(kw * p.dilation_w);
            } else {
                ci_koff[tid] = 0;
                ci_kpack[tid] = 0;
            }
        }
        ci_stage_b_f16(b_stage, w_base, K, N, col0, k0, tid);
        __asm__ volatile("bar.sync 0;" ::: "memory");
#define CI_1D_EVAL_X(IN, OUT)                                                 \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _ki = _in - k0;                                      \
                const int _iw = iw_base + (int)ci_kpack[_ki];                  \
                if ((unsigned)_iw < (unsigned)p.width)                         \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[                \
                        row_base + ci_koff[_ki]];                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_1D_PAIR(QA, BASE)                                                  \
        do {                                                                   \
            uint16_t _x0, _x1;                                                 \
            CI_1D_EVAL_X((BASE), _x0);                                         \
            CI_1D_EVAL_X((BASE) + 1, _x1);                                     \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
        } while (0)
        const bool fast_tile = (k0 + CI_HMMA_KTILE <= K) &&
            ci_all_sync(interior);
        if (fast_tile) {
            const uint16_t *xp = (const uint16_t *)(uintptr_t)x_base + row_base;
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint16_t v0 = xp[ci_koff[kb + 0]];
                uint16_t v1 = xp[ci_koff[kb + 1]];
                uint16_t v2 = xp[ci_koff[kb + 2]];
                uint16_t v3 = xp[ci_koff[kb + 3]];
                uint16_t v4 = xp[ci_koff[kb + 4]];
                uint16_t v5 = xp[ci_koff[kb + 5]];
                uint16_t v6 = xp[ci_koff[kb + 6]];
                uint16_t v7 = xp[ci_koff[kb + 7]];
                uint32_t qa0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
                uint32_t qa1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
                uint32_t qa2 = (uint32_t)v4 | ((uint32_t)v5 << 16);
                uint32_t qa3 = (uint32_t)v6 | ((uint32_t)v7 << 16);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        } else {
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint32_t qa0, qa1, qa2, qa3;
                CI_1D_PAIR(qa0, k0 + kb + 0);
                CI_1D_PAIR(qa1, k0 + kb + 2);
                CI_1D_PAIR(qa2, k0 + kb + 4);
                CI_1D_PAIR(qa3, k0 + kb + 6);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        }
#undef CI_1D_PAIR
#undef CI_1D_EVAL_X
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    CI_HMMA_EPILOGUE_HALF(p.y);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv1d_igemm_f16(nvk_conv_igemm_fwd_params p)
{
    ci_conv1d_f16_body<0>(p);
}

#define CI_CONV1D_F16_KERNEL(NAME, KS)                                        \
    extern "C" __global__ void __attribute__((launch_bounds(128)))            \
    NAME(nvk_conv_igemm_fwd_params p)                                         \
    {                                                                         \
        ci_conv1d_f16_body<KS>(p);                                            \
    }
CI_CONV1D_F16_KERNEL(nvk_conv1d_igemm_f16_k3, 3)
CI_CONV1D_F16_KERNEL(nvk_conv1d_igemm_f16_k5, 5)
CI_CONV1D_F16_KERNEL(nvk_conv1d_igemm_f16_k7, 7)
CI_CONV1D_F16_KERNEL(nvk_conv1d_igemm_f16_k10, 10)
CI_CONV1D_F16_KERNEL(nvk_conv1d_igemm_f16_k11, 11)
#undef CI_CONV1D_F16_KERNEL

/* ---- f16 conv2d forward (HMMA) ---------------------------------------- */
template <int FH, int FW>
static __attribute__((device, always_inline)) void
ci_conv2d_f16_body(const nvk_conv_igemm_fwd_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) int ci_koff[CI_HMMA_KTILE];
    __attribute__((shared)) uint32_t ci_kpack[CI_HMMA_KTILE];

    const int M = p.out_h * p.out_w;
    const int N = p.k;
    const int fh = FH ? FH : p.fh;
    const int fw = FW ? FW : p.fw;
    const int filter_size = fh * fw;
    const int K = p.c * filter_size;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * CI_HMMA_TILE;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 63;
    const int kgroup = tid >> 6;
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    int oh = 0, ow = 0;
    if (row_valid) {
        oh = row_m / p.out_w;
        ow = row_m - oh * p.out_w;
    }
    const int ih_base = oh * p.stride_h - p.pad_h;
    const int iw_base = ow * p.stride_w - p.pad_w;
    const int64_t row_base =
        (int64_t)batch * p.c * p.h * p.width + (int64_t)ih_base * p.width + iw_base;
    const int hw = p.h * p.width;
    const uint64_t x_base = p.x;
    const uint64_t w_base = p.w;

    const bool interior = row_valid &&
        ih_base >= 0 && ih_base + (fh - 1) * p.dilation_h < p.h &&
        iw_base >= 0 && iw_base + (fw - 1) * p.dilation_w < p.width;
    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
        if (tid < CI_HMMA_KTILE) {
            const int kk = k0 + tid;
            if (kk < K) {
                const int cc = kk / filter_size;
                const int rem = kk - cc * filter_size;
                const int rr = rem / fw;
                const int ss = rem - rr * fw;
                const uint32_t rh = (uint32_t)(rr * p.dilation_h);
                const uint32_t sw = (uint32_t)(ss * p.dilation_w);
                ci_koff[tid] = cc * hw + (int)rh * p.width + (int)sw;
                ci_kpack[tid] = (rh << 16) | sw;
            } else {
                ci_koff[tid] = 0;
                ci_kpack[tid] = 0;
            }
        }
        ci_stage_b_f16(b_stage, w_base, K, N, col0, k0, tid);
        __asm__ volatile("bar.sync 0;" ::: "memory");
#define CI_2D_EVAL_X(IN, OUT)                                                 \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _ki = _in - k0;                                      \
                const uint32_t _pk = ci_kpack[_ki];                            \
                const int _ih = ih_base + (int)(_pk >> 16);                    \
                const int _iw = iw_base + (int)(_pk & 0xffffu);                \
                if ((unsigned)_ih < (unsigned)p.h &&                           \
                    (unsigned)_iw < (unsigned)p.width)                         \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[                \
                        row_base + ci_koff[_ki]];                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_2D_PAIR(QA, BASE)                                                  \
        do {                                                                   \
            uint16_t _x0, _x1;                                                 \
            CI_2D_EVAL_X((BASE), _x0);                                         \
            CI_2D_EVAL_X((BASE) + 1, _x1);                                     \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
        } while (0)
        const bool fast_tile = (k0 + CI_HMMA_KTILE <= K) &&
            ci_all_sync(interior);
        if (fast_tile) {
            const uint16_t *xp = (const uint16_t *)(uintptr_t)x_base + row_base;
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint16_t v0 = xp[ci_koff[kb + 0]];
                uint16_t v1 = xp[ci_koff[kb + 1]];
                uint16_t v2 = xp[ci_koff[kb + 2]];
                uint16_t v3 = xp[ci_koff[kb + 3]];
                uint16_t v4 = xp[ci_koff[kb + 4]];
                uint16_t v5 = xp[ci_koff[kb + 5]];
                uint16_t v6 = xp[ci_koff[kb + 6]];
                uint16_t v7 = xp[ci_koff[kb + 7]];
                uint32_t qa0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
                uint32_t qa1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
                uint32_t qa2 = (uint32_t)v4 | ((uint32_t)v5 << 16);
                uint32_t qa3 = (uint32_t)v6 | ((uint32_t)v7 << 16);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        } else {
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint32_t qa0, qa1, qa2, qa3;
                CI_2D_PAIR(qa0, k0 + kb + 0);
                CI_2D_PAIR(qa1, k0 + kb + 2);
                CI_2D_PAIR(qa2, k0 + kb + 4);
                CI_2D_PAIR(qa3, k0 + kb + 6);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        }
#undef CI_2D_PAIR
#undef CI_2D_EVAL_X
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    CI_HMMA_EPILOGUE_HALF(p.y);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv2d_igemm_f16(nvk_conv_igemm_fwd_params p)
{
    ci_conv2d_f16_body<0, 0>(p);
}

#define CI_CONV2D_F16_KERNEL(NAME, FH, FW)                                    \
    extern "C" __global__ void __attribute__((launch_bounds(128)))            \
    NAME(nvk_conv_igemm_fwd_params p)                                         \
    {                                                                         \
        ci_conv2d_f16_body<FH, FW>(p);                                        \
    }
CI_CONV2D_F16_KERNEL(nvk_conv2d_igemm_f16_k1, 1, 1)
CI_CONV2D_F16_KERNEL(nvk_conv2d_igemm_f16_k3, 3, 3)
CI_CONV2D_F16_KERNEL(nvk_conv2d_igemm_f16_k7, 7, 7)

/* M128 variant: 256 threads / 8 warps, 128x64 block tile.  Halves the
 * weight-tile traffic per output row and gives more warps per block. */
template <int FH, int FW>
static __attribute__((device, always_inline)) void
ci_conv2d_f16_m256_body(const nvk_conv_igemm_fwd_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[256 * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) int ci_koff[CI_HMMA_KTILE];
    __attribute__((shared)) uint32_t ci_kpack[CI_HMMA_KTILE];

    const int M = p.out_h * p.out_w;
    const int N = p.k;
    const int fh = FH ? FH : p.fh;
    const int fw = FW ? FW : p.fw;
    const int filter_size = fh * fw;
    const int K = p.c * filter_size;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * 256;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 255;
    const int kgroup = tid >> 8;
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    int oh = 0, ow = 0;
    if (row_valid) {
        oh = row_m / p.out_w;
        ow = row_m - oh * p.out_w;
    }
    const int ih_base = oh * p.stride_h - p.pad_h;
    const int iw_base = ow * p.stride_w - p.pad_w;
    const int64_t row_base =
        (int64_t)batch * p.c * p.h * p.width + (int64_t)ih_base * p.width + iw_base;
    const int hw = p.h * p.width;
    const uint64_t x_base = p.x;
    const uint64_t w_base = p.w;

    const bool interior = row_valid &&
        ih_base >= 0 && ih_base + (fh - 1) * p.dilation_h < p.h &&
        iw_base >= 0 && iw_base + (fw - 1) * p.dilation_w < p.width;
    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
        if (tid < CI_HMMA_KTILE) {
            const int kk = k0 + tid;
            if (kk < K) {
                const int cc = kk / filter_size;
                const int rem = kk - cc * filter_size;
                const int rr = rem / fw;
                const int ss = rem - rr * fw;
                const uint32_t rh = (uint32_t)(rr * p.dilation_h);
                const uint32_t sw = (uint32_t)(ss * p.dilation_w);
                ci_koff[tid] = cc * hw + (int)rh * p.width + (int)sw;
                ci_kpack[tid] = (rh << 16) | sw;
            } else {
                ci_koff[tid] = 0;
                ci_kpack[tid] = 0;
            }
        }
        if (tid < 256)
            ci_stage_b_f16_256(b_stage, w_base, K, N, col0, k0, tid);
        __asm__ volatile("bar.sync 0;" ::: "memory");
#define CI_2DM_EVAL_X(IN, OUT)                                                \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _ki = _in - k0;                                      \
                const uint32_t _pk = ci_kpack[_ki];                            \
                const int _ih = ih_base + (int)(_pk >> 16);                    \
                const int _iw = iw_base + (int)(_pk & 0xffffu);                \
                if ((unsigned)_ih < (unsigned)p.h &&                           \
                    (unsigned)_iw < (unsigned)p.width)                         \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[                \
                        row_base + ci_koff[_ki]];                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_2DM_PAIR(QA, BASE)                                                 \
        do {                                                                   \
            uint16_t _x0, _x1;                                                 \
            CI_2DM_EVAL_X((BASE), _x0);                                        \
            CI_2DM_EVAL_X((BASE) + 1, _x1);                                    \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
        } while (0)
        const bool fast_tile = (k0 + CI_HMMA_KTILE <= K) &&
            ci_all_sync(interior);
        if (fast_tile) {
            const uint16_t *xp = (const uint16_t *)(uintptr_t)x_base + row_base;
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint16_t v0 = xp[ci_koff[kb + 0]];
                uint16_t v1 = xp[ci_koff[kb + 1]];
                uint16_t v2 = xp[ci_koff[kb + 2]];
                uint16_t v3 = xp[ci_koff[kb + 3]];
                uint16_t v4 = xp[ci_koff[kb + 4]];
                uint16_t v5 = xp[ci_koff[kb + 5]];
                uint16_t v6 = xp[ci_koff[kb + 6]];
                uint16_t v7 = xp[ci_koff[kb + 7]];
                uint32_t qa0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
                uint32_t qa1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
                uint32_t qa2 = (uint32_t)v4 | ((uint32_t)v5 << 16);
                uint32_t qa3 = (uint32_t)v6 | ((uint32_t)v7 << 16);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        } else {
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint32_t qa0, qa1, qa2, qa3;
                CI_2DM_PAIR(qa0, k0 + kb + 0);
                CI_2DM_PAIR(qa1, k0 + kb + 2);
                CI_2DM_PAIR(qa2, k0 + kb + 4);
                CI_2DM_PAIR(qa3, k0 + kb + 6);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        }
#undef CI_2DM_PAIR
#undef CI_2DM_EVAL_X
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    CI_HMMA_EPILOGUE_HALF(p.y);
}

extern "C" __global__ void __attribute__((launch_bounds(512)))
nvk_conv2d_igemm_f16_m256(nvk_conv_igemm_fwd_params p)
{
    ci_conv2d_f16_m256_body<0, 0>(p);
}
#define CI_CONV2D_F16_M256_KERNEL(NAME, FH, FW)                               \
    extern "C" __global__ void __attribute__((launch_bounds(512)))         \
    NAME(nvk_conv_igemm_fwd_params p)                                         \
    {                                                                         \
        ci_conv2d_f16_m256_body<FH, FW>(p);                                   \
    }
CI_CONV2D_F16_M256_KERNEL(nvk_conv2d_igemm_f16_m256_k3, 3, 3)
#undef CI_CONV2D_F16_M256_KERNEL

template <int FH, int FW>
static __attribute__((device, always_inline)) void
ci_conv2d_f16_m128_body(const nvk_conv_igemm_fwd_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[128 * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) int ci_koff[CI_HMMA_KTILE];
    __attribute__((shared)) uint32_t ci_kpack[CI_HMMA_KTILE];

    const int M = p.out_h * p.out_w;
    const int N = p.k;
    const int fh = FH ? FH : p.fh;
    const int fw = FW ? FW : p.fw;
    const int filter_size = fh * fw;
    const int K = p.c * filter_size;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * 128;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 127;
    const int kgroup = tid >> 7;
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    int oh = 0, ow = 0;
    if (row_valid) {
        oh = row_m / p.out_w;
        ow = row_m - oh * p.out_w;
    }
    const int ih_base = oh * p.stride_h - p.pad_h;
    const int iw_base = ow * p.stride_w - p.pad_w;
    const int64_t row_base =
        (int64_t)batch * p.c * p.h * p.width + (int64_t)ih_base * p.width + iw_base;
    const int hw = p.h * p.width;
    const uint64_t x_base = p.x;
    const uint64_t w_base = p.w;

    const bool interior = row_valid &&
        ih_base >= 0 && ih_base + (fh - 1) * p.dilation_h < p.h &&
        iw_base >= 0 && iw_base + (fw - 1) * p.dilation_w < p.width;
    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
        if (tid < CI_HMMA_KTILE) {
            const int kk = k0 + tid;
            if (kk < K) {
                const int cc = kk / filter_size;
                const int rem = kk - cc * filter_size;
                const int rr = rem / fw;
                const int ss = rem - rr * fw;
                const uint32_t rh = (uint32_t)(rr * p.dilation_h);
                const uint32_t sw = (uint32_t)(ss * p.dilation_w);
                ci_koff[tid] = cc * hw + (int)rh * p.width + (int)sw;
                ci_kpack[tid] = (rh << 16) | sw;
            } else {
                ci_koff[tid] = 0;
                ci_kpack[tid] = 0;
            }
        }
        ci_stage_b_f16_256(b_stage, w_base, K, N, col0, k0, tid);
        __asm__ volatile("bar.sync 0;" ::: "memory");
#define CI_2DM_EVAL_X(IN, OUT)                                                \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _ki = _in - k0;                                      \
                const uint32_t _pk = ci_kpack[_ki];                            \
                const int _ih = ih_base + (int)(_pk >> 16);                    \
                const int _iw = iw_base + (int)(_pk & 0xffffu);                \
                if ((unsigned)_ih < (unsigned)p.h &&                           \
                    (unsigned)_iw < (unsigned)p.width)                         \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[                \
                        row_base + ci_koff[_ki]];                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_2DM_PAIR(QA, BASE)                                                 \
        do {                                                                   \
            uint16_t _x0, _x1;                                                 \
            CI_2DM_EVAL_X((BASE), _x0);                                        \
            CI_2DM_EVAL_X((BASE) + 1, _x1);                                    \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
        } while (0)
        const bool fast_tile = (k0 + CI_HMMA_KTILE <= K) &&
            ci_all_sync(interior);
        if (fast_tile) {
            const uint16_t *xp = (const uint16_t *)(uintptr_t)x_base + row_base;
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint16_t v0 = xp[ci_koff[kb + 0]];
                uint16_t v1 = xp[ci_koff[kb + 1]];
                uint16_t v2 = xp[ci_koff[kb + 2]];
                uint16_t v3 = xp[ci_koff[kb + 3]];
                uint16_t v4 = xp[ci_koff[kb + 4]];
                uint16_t v5 = xp[ci_koff[kb + 5]];
                uint16_t v6 = xp[ci_koff[kb + 6]];
                uint16_t v7 = xp[ci_koff[kb + 7]];
                uint32_t qa0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
                uint32_t qa1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
                uint32_t qa2 = (uint32_t)v4 | ((uint32_t)v5 << 16);
                uint32_t qa3 = (uint32_t)v6 | ((uint32_t)v7 << 16);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        } else {
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint32_t qa0, qa1, qa2, qa3;
                CI_2DM_PAIR(qa0, k0 + kb + 0);
                CI_2DM_PAIR(qa1, k0 + kb + 2);
                CI_2DM_PAIR(qa2, k0 + kb + 4);
                CI_2DM_PAIR(qa3, k0 + kb + 6);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        }
#undef CI_2DM_PAIR
#undef CI_2DM_EVAL_X
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    CI_HMMA_EPILOGUE_HALF(p.y);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv2d_igemm_f16_m128(nvk_conv_igemm_fwd_params p)
{
    ci_conv2d_f16_m128_body<0, 0>(p);
}
#define CI_CONV2D_F16_M128_KERNEL(NAME, FH, FW)                               \
    extern "C" __global__ void __attribute__((launch_bounds(256)))         \
    NAME(nvk_conv_igemm_fwd_params p)                                         \
    {                                                                         \
        ci_conv2d_f16_m128_body<FH, FW>(p);                                   \
    }
CI_CONV2D_F16_M128_KERNEL(nvk_conv2d_igemm_f16_m128_k1, 1, 1)
CI_CONV2D_F16_M128_KERNEL(nvk_conv2d_igemm_f16_m128_k3, 3, 3)
CI_CONV2D_F16_M128_KERNEL(nvk_conv2d_igemm_f16_m128_k7, 7, 7)
#undef CI_CONV2D_F16_M128_KERNEL
#undef CI_CONV2D_F16_KERNEL

template <int TW>
static __attribute__((device, always_inline)) void
ci_conv2d_sp_epilogue(const nvk_conv_igemm_fwd_params &p,
                      uint16_t *c_stage, uint64_t y_base,
                      int batch, int N, int M, int col0,
                      int tile_h0, int tile_w0, int lane, int warp,
                      float acc[2][4][4])
{
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int fr = lane >> 2;
    const int fc = (lane & 3) * 2;
    const int64_t bb = (int64_t)batch * N * M;
    const int tid = (warp << 5) | lane;
    _Pragma("unroll 1") for (int half = 0; half < 2; ++half) {
        if ((warp & 1) == half) {
            _Pragma("unroll") for (int mt = 0; mt < 2; ++mt)
                _Pragma("unroll") for (int nt = 0; nt < 4; ++nt) {
                    const int nloc = nt * 8 + fc;
                    const int m0 = wm + mt * 16 + fr;
                    const int m1 = m0 + 8;
                    ci_sts_u16(&c_stage[nloc * 128 + m0],
                               nvk_gemm_float_to_f16(p.alpha * acc[mt][nt][0]));
                    ci_sts_u16(&c_stage[(nloc + 1) * 128 + m0],
                               nvk_gemm_float_to_f16(p.alpha * acc[mt][nt][1]));
                    ci_sts_u16(&c_stage[nloc * 128 + m1],
                               nvk_gemm_float_to_f16(p.alpha * acc[mt][nt][2]));
                    ci_sts_u16(&c_stage[(nloc + 1) * 128 + m1],
                               nvk_gemm_float_to_f16(p.alpha * acc[mt][nt][3]));
                }
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");
        _Pragma("unroll") for (int it = 0; it < 2; ++it) {
            const int chunk = tid + it * 256;
            const int nloc = chunk >> 4;
            const int mstart = (chunk & 15) * 8;
            const int gn = col0 + half * 32 + nloc;
            if (gn < N) {
                uint32_t q0, q1, q2, q3;
                ci_lds4(&c_stage[nloc * 128 + mstart], &q0, &q1, &q2, &q3);
                const int64_t out_base = bb + (int64_t)gn * M;
                if (TW >= 8) {
                    const int oh = tile_h0 + mstart / TW;
                    const int ow = tile_w0 + mstart - (mstart / TW) * TW;
                    const int64_t idx = (uint64_t)(out_base +
                                        (int64_t)oh * p.out_w + ow);
                    if (oh < p.out_h && ow + 8 <= p.out_w &&
                        ((uintptr_t)y_base & 15u) == 0u &&
                        (idx & 7u) == 0u) {
                        ci_stg4(y_base + idx * 2u, q0, q1, q2, q3);
                    } else if (oh < p.out_h) {
                        uint16_t *out = (uint16_t *)(uintptr_t)y_base;
                        uint32_t qv[4] = {q0, q1, q2, q3};
                        for (int j = 0; j < 8; ++j) {
                            if (ow + j < p.out_w) {
                                const int oo = oh * p.out_w + ow + j;
                                out[out_base + oo] =
                                    (uint16_t)((qv[j >> 1] >> ((j & 1) * 16)) & 0xffffu);
                            }
                        }
                    }
                } else {
                    uint16_t *out = (uint16_t *)(uintptr_t)y_base;
                    uint32_t qv[4] = {q0, q1, q2, q3};
                    for (int j = 0; j < 8; ++j) {
                        const int m = mstart + j;
                        const int oh = tile_h0 + m / TW;
                        const int ow = tile_w0 + m - (m / TW) * TW;
                        if (oh < p.out_h && ow < p.out_w) {
                            out[out_base + (int64_t)oh * p.out_w + ow] =
                                (uint16_t)((qv[j >> 1] >> ((j & 1) * 16)) & 0xffffu);
                        }
                    }
                }
            }
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
}

#define CI_HMMA_EPILOGUE_HALF_SP(YADDR, TW)                                   \
    do {                                                                       \
        const int _wm = (warp >> 1) * 32;                                      \
        const int _wn = (warp & 1) * 32;                                       \
        const int _fr = lane >> 2;                                             \
        const int _fc = (lane & 3) * 2;                                        \
        const int64_t _bb = (int64_t)batch * N * M;                            \
        _Pragma("unroll") for (int _mt = 0; _mt < 2; ++_mt)                    \
            _Pragma("unroll") for (int _nt = 0; _nt < 4; ++_nt) {              \
                const int _col = col0 + _wn + _nt * 8 + _fc;                   \
                const int _m0 = _wm + _mt * 16 + _fr;                          \
                const int _m1 = _m0 + 8;                                       \
                const int _oh0 = tile_h0 + _m0 / TW;                           \
                const int _ow0 = tile_w0 + _m0 - (_m0 / TW) * TW;              \
                const int _oh1 = tile_h0 + _m1 / TW;                           \
                const int _ow1 = tile_w0 + _m1 - (_m1 / TW) * TW;              \
                const int _ra = _oh0 * p.out_w + _ow0;                         \
                const int _rb = _oh1 * p.out_w + _ow1;                         \
                const bool _vra = _oh0 < p.out_h && _ow0 < p.out_w;            \
                const bool _vrb = _oh1 < p.out_h && _ow1 < p.out_w;            \
                const bool _c0 = _col < N;                                     \
                const bool _c1 = _col + 1 < N;                                 \
                const int64_t _b0 = _bb + (int64_t)_col * M;                   \
                const int64_t _b1 = _bb + (int64_t)(_col + 1) * M;             \
                ci_hmma_store_half((YADDR), _b0 + _ra, acc[_mt][_nt][0],       \
                                   p.alpha, p.beta, _c0 && _vra);              \
                ci_hmma_store_half((YADDR), _b1 + _ra, acc[_mt][_nt][1],       \
                                   p.alpha, p.beta, _c1 && _vra);              \
                ci_hmma_store_half((YADDR), _b0 + _rb, acc[_mt][_nt][2],       \
                                   p.alpha, p.beta, _c0 && _vrb);              \
                ci_hmma_store_half((YADDR), _b1 + _rb, acc[_mt][_nt][3],       \
                                   p.alpha, p.beta, _c1 && _vrb);              \
            }                                                                  \
    } while (0)

template <int FH, int FW, int TW>
static __attribute__((device, always_inline)) void
ci_conv2d_f16_m128_sp_body(const nvk_conv_igemm_fwd_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[128 * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared, aligned(16))) int ci_koff[CI_HMMA_KTILE];
    __attribute__((shared)) uint32_t ci_kpack[CI_HMMA_KTILE];

    const int M = p.out_h * p.out_w;
    const int N = p.k;
    const int fh = FH ? FH : p.fh;
    const int fw = FW ? FW : p.fw;
    const int filter_size = fh * fw;
    const int K = p.c * filter_size;
    constexpr int TH = 128 / TW;
    const int n_tiles = (N + CI_HMMA_TILE - 1) / CI_HMMA_TILE;
    const int y_tile = (int)blockIdx.y;
    const int tile_h_idx = y_tile / n_tiles;
    const int tile_n_idx = y_tile - tile_h_idx * n_tiles;
    const int batch = (int)blockIdx.z;
    const int tile_w0 = (int)blockIdx.x * TW;
    const int tile_h0 = tile_h_idx * TH;
    const int col0 = tile_n_idx * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 127;
    const int kgroup = tid >> 7;
    const int oh = tile_h0 + row_off / TW;
    const int ow = tile_w0 + row_off - (row_off / TW) * TW;
    const bool row_valid = oh < p.out_h && ow < p.out_w;
    const int ih_base = oh * p.stride_h - p.pad_h;
    const int iw_base = ow * p.stride_w - p.pad_w;
    const int64_t row_base =
        (int64_t)batch * p.c * p.h * p.width + (int64_t)ih_base * p.width + iw_base;
    const int hw = p.h * p.width;
    const uint64_t x_base = p.x;
    const uint64_t w_base = p.w;

    const bool interior = row_valid &&
        ih_base >= 0 && ih_base + (fh - 1) * p.dilation_h < p.h &&
        iw_base >= 0 && iw_base + (fw - 1) * p.dilation_w < p.width;
    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
        if (tid < CI_HMMA_KTILE) {
            const int kk = k0 + tid;
            if (kk < K) {
                const int cc = kk / filter_size;
                const int rem = kk - cc * filter_size;
                const int rr = rem / fw;
                const int ss = rem - rr * fw;
                const uint32_t rh = (uint32_t)(rr * p.dilation_h);
                const uint32_t sw = (uint32_t)(ss * p.dilation_w);
                ci_koff[tid] = cc * hw + (int)rh * p.width + (int)sw;
                ci_kpack[tid] = (rh << 16) | sw;
            } else {
                ci_koff[tid] = 0;
                ci_kpack[tid] = 0;
            }
        }
        ci_stage_b_f16_256(b_stage, w_base, K, N, col0, k0, tid);
        __asm__ volatile("bar.sync 0;" ::: "memory");
#define CI_2DM_EVAL_X(IN, OUT)                                                \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _ki = _in - k0;                                      \
                const uint32_t _pk = ci_kpack[_ki];                            \
                const int _ih = ih_base + (int)(_pk >> 16);                    \
                const int _iw = iw_base + (int)(_pk & 0xffffu);                \
                if ((unsigned)_ih < (unsigned)p.h &&                           \
                    (unsigned)_iw < (unsigned)p.width)                         \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[                \
                        row_base + ci_koff[_ki]];                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_2DM_PAIR(QA, BASE)                                                 \
        do {                                                                   \
            uint16_t _x0, _x1;                                                 \
            CI_2DM_EVAL_X((BASE), _x0);                                        \
            CI_2DM_EVAL_X((BASE) + 1, _x1);                                    \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
        } while (0)
        const bool fast_tile = (k0 + CI_HMMA_KTILE <= K) &&
            ci_all_sync(interior);
        if (fast_tile) {
            const uint16_t *xp = (const uint16_t *)(uintptr_t)x_base + row_base;
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                typedef int ci_i4 __attribute__((vector_size(16)));
                const ci_i4 oa = *(const ci_i4 *)&ci_koff[kb];
                const ci_i4 ob = *(const ci_i4 *)&ci_koff[kb + 4];
                uint16_t v0 = xp[oa[0]];
                uint16_t v1 = xp[oa[1]];
                uint16_t v2 = xp[oa[2]];
                uint16_t v3 = xp[oa[3]];
                uint16_t v4 = xp[ob[0]];
                uint16_t v5 = xp[ob[1]];
                uint16_t v6 = xp[ob[2]];
                uint16_t v7 = xp[ob[3]];
                uint32_t qa0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
                uint32_t qa1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
                uint32_t qa2 = (uint32_t)v4 | ((uint32_t)v5 << 16);
                uint32_t qa3 = (uint32_t)v6 | ((uint32_t)v7 << 16);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        } else {
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int kb = kgroup * 16 + chunk * 8;
                uint32_t qa0, qa1, qa2, qa3;
                CI_2DM_PAIR(qa0, k0 + kb + 0);
                CI_2DM_PAIR(qa1, k0 + kb + 2);
                CI_2DM_PAIR(qa2, k0 + kb + 4);
                CI_2DM_PAIR(qa3, k0 + kb + 6);
                ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            }
        }
#undef CI_2DM_PAIR
#undef CI_2DM_EVAL_X
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }

    CI_HMMA_EPILOGUE_HALF_SP(p.y, TW);
}

extern "C" __global__ void __attribute__((launch_bounds(256, 3)))
nvk_conv2d_igemm_f16_m128_sp4_k3(nvk_conv_igemm_fwd_params p)
{
    ci_conv2d_f16_m128_sp_body<3, 3, 4>(p);
}
extern "C" __global__ void __attribute__((launch_bounds(256, 3)))
nvk_conv2d_igemm_f16_m128_sp8_k3(nvk_conv_igemm_fwd_params p)
{
    ci_conv2d_f16_m128_sp_body<3, 3, 8>(p);
}
extern "C" __global__ void __attribute__((launch_bounds(256, 3)))
nvk_conv2d_igemm_f16_m128_sp16_k3(nvk_conv_igemm_fwd_params p)
{
    ci_conv2d_f16_m128_sp_body<3, 3, 16>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv2d_f16_wpack_k3(nvk_conv_igemm_fwd_params p)
{
    const int C = p.c;
    const int N = p.k;
    const int K = C * 9;
    const int chunks = (C + 7) / 8;
    const int total = chunks * 9 * N * 8;
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
        return;
    const int cl = idx & 7;
    const int t = idx >> 3;
    const int nloc = t % N;
    const int t2 = t / N;
    const int tap = t2 % 9;
    const int chunk = t2 / 9;
    const int c = chunk * 8 + cl;
    uint16_t val = 0;
    if (c < C) {
        const uint16_t *w16 = (const uint16_t *)(uintptr_t)p.w;
        val = w16[(int64_t)nloc * K + (int64_t)c * 9 + tap];
    }
    ((uint16_t *)(uintptr_t)p.y)[idx] = val;
}

template <int TW>
static __attribute__((device, always_inline)) void
ci_conv2d_f16_patch_ldm_body(const nvk_conv_igemm_fwd_params &p)
{
    constexpr int TH = 128 / TW;
    constexpr int PW = TW + 2;
    constexpr int PH = TH + 2;
    constexpr int PELEMS = PW * PH;
    constexpr int CC = 8;
    constexpr int WT_TAP = 64 * CC + 8;
    union Pk3Shared {
        struct {
            uint16_t patch[PELEMS * CC];
            uint16_t wT[9 * WT_TAP];
        } m;
        uint16_t epi[8 * 32 * 40];
    };
    __attribute__((shared, aligned(16))) Pk3Shared pk_smem;
    uint16_t *patch = pk_smem.m.patch;
    uint16_t *wT = pk_smem.m.wT;

    const int N = p.k;
    const int C = p.c;
    const int out_h = p.out_h, out_w = p.out_w;
    const int M = out_h * out_w;
    const int n_tiles = (N + 63) / 64;
    const int y_tile = (int)blockIdx.y;
    const int tile_h_idx = y_tile / n_tiles;
    const int tile_n_idx = y_tile - tile_h_idx * n_tiles;
    const int batch = (int)blockIdx.z;
    const int tile_w0 = (int)blockIdx.x * TW;
    const int tile_h0 = tile_h_idx * TH;
    const int col0 = tile_n_idx * 64;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t x_base = p.x;
    (void)x_base;
    const uint64_t wp = p.w;

    const int warp_m = (warp >> 1) * 32;
    const int warp_n = (warp & 1) * 32;
    const int row_m = warp_m + lane;
    const int ly = row_m / TW;
    const int lx = row_m - ly * TW;
    const int lane_pix = ly * PW + lx;
    const unsigned patch_base = ci_smem_base(patch);
    const unsigned wt_base = ci_smem_base(wT);
    const unsigned a_lane_base = patch_base + (unsigned)(lane_pix * 16);
    const unsigned b_lane_base = wt_base + (unsigned)((warp_n + lane) * 16);
    constexpr unsigned WT_TAP_BYTES = WT_TAP * 2;

    const int ih0 = tile_h0 - p.pad_h;
    const int iw0 = tile_w0 - p.pad_w;
    const int hw = p.h * p.width;
    const uint16_t *x16 = (const uint16_t *)(uintptr_t)x_base;
    const int64_t batch_x = (int64_t)batch * C * hw;

    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    int chunk = 0;
    for (int c0 = 0; c0 < C; c0 += CC, ++chunk) {
        if (tid < PELEMS) {
            const int pr = tid / PW;
            const int pc = tid - pr * PW;
            const int ih = ih0 + pr;
            const int iw = iw0 + pc;
            uint16_t vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if ((unsigned)ih < (unsigned)p.h &&
                (unsigned)iw < (unsigned)p.width) {
                const uint16_t *src = x16 + batch_x +
                    (int64_t)c0 * hw + (int64_t)ih * p.width + iw;
                if (c0 + 8 <= C) {
#pragma unroll
                    for (int cl = 0; cl < 8; ++cl)
                        vals[cl] = src[(int64_t)cl * hw];
                } else {
#pragma unroll
                    for (int cl = 0; cl < 8; ++cl)
                        if (c0 + cl < C)
                            vals[cl] = src[(int64_t)cl * hw];
                }
            }
            const uint32_t q0 = (uint32_t)vals[0] | ((uint32_t)vals[1] << 16);
            const uint32_t q1 = (uint32_t)vals[2] | ((uint32_t)vals[3] << 16);
            const uint32_t q2 = (uint32_t)vals[4] | ((uint32_t)vals[5] << 16);
            const uint32_t q3 = (uint32_t)vals[6] | ((uint32_t)vals[7] << 16);
            ci_sts4(&patch[tid * CC], q0, q1, q2, q3);
        }
        for (int v = tid; v < 9 * 64; v += 256) {
            const int tap = v >> 6;
            const int nloc = v & 63;
            const int gn = col0 + nloc;
            uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (gn < N) {
                const uint64_t off = ((((uint64_t)chunk * 9 + tap) * N +
                                       (uint64_t)gn) * 8) * 2;
                ci_ld_global_u32x4(wp + off, &q0, &q1, &q2, &q3);
            }
            ci_sts4(&wT[tap * WT_TAP + nloc * CC], q0, q1, q2, q3);
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int kh = tap / 3;
            const int kw = tap - kh * 3;
            const unsigned a_addr = a_lane_base + (unsigned)((kh * PW + kw) * 16);
            const unsigned b_addr = b_lane_base + (unsigned)(tap * WT_TAP_BYTES);
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            ci_ldmatrix_x4(a_addr, &a0, &a1, &a2, &a3);
            ci_ldmatrix_x4(b_addr, &b0, &b1, &b2, &b3);
            ci_hmma_mma(&acc[0][0][0], &acc[0][0][1], &acc[0][0][2], &acc[0][0][3], a0, a1, b0);
            ci_hmma_mma(&acc[0][1][0], &acc[0][1][1], &acc[0][1][2], &acc[0][1][3], a0, a1, b1);
            ci_hmma_mma(&acc[0][2][0], &acc[0][2][1], &acc[0][2][2], &acc[0][2][3], a0, a1, b2);
            ci_hmma_mma(&acc[0][3][0], &acc[0][3][1], &acc[0][3][2], &acc[0][3][3], a0, a1, b3);
            ci_hmma_mma(&acc[1][0][0], &acc[1][0][1], &acc[1][0][2], &acc[1][0][3], a2, a3, b0);
            ci_hmma_mma(&acc[1][1][0], &acc[1][1][1], &acc[1][1][2], &acc[1][1][3], a2, a3, b1);
            ci_hmma_mma(&acc[1][2][0], &acc[1][2][1], &acc[1][2][2], &acc[1][2][3], a2, a3, b2);
            ci_hmma_mma(&acc[1][3][0], &acc[1][3][1], &acc[1][3][2], &acc[1][3][3], a2, a3, b3);
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    if (p.alpha == 1.0f && p.beta == 0.0f) {
        const int fr = lane >> 2;
        const int fc = (lane & 3) * 2;
        uint16_t *ebase = pk_smem.epi + warp * (32 * 40);
        {
            {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int ch = nt * 8 + fc;
                        const int rr = mt * 16 + fr;
                        ebase[ch * 40 + rr] = ci_f32_to_f16_bits(acc[mt][nt][0]);
                        ebase[(ch + 1) * 40 + rr] = ci_f32_to_f16_bits(acc[mt][nt][1]);
                        ebase[ch * 40 + rr + 8] = ci_f32_to_f16_bits(acc[mt][nt][2]);
                        ebase[(ch + 1) * 40 + rr + 8] = ci_f32_to_f16_bits(acc[mt][nt][3]);
                    }
                }
            }
            __syncthreads();
            {
                const uint64_t yout = p.y;
                const int64_t bb = (int64_t)batch * N * M;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int vid = lane + 32 * s;
                    const int ch = vid >> 2;
                    const int ck = vid & 3;
                    const int gcol = col0 + warp_n + ch;
                    const int rloc = warp_m + ck * 8;
                    const uint32_t saddr = ci_smem_base(ebase + ch * 40 + ck * 8);
                    uint32_t q0, q1, q2, q3;
                    __asm__ volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(q0), "=r"(q1), "=r"(q2), "=r"(q3)
                                     : "r"(saddr));
                    const int tr = rloc / TW;
                    const int tc = rloc - tr * TW;
                    const int oh = tile_h0 + tr;
                    const int ow = tile_w0 + tc;
                    const int64_t off = (int64_t)oh * p.out_w + ow;
                    if (gcol < N && oh < p.out_h && ow + 7 < p.out_w &&
                        (((bb + (int64_t)gcol * M + off) & 7) == 0)) {
                        const uint64_t addr = yout + (uint64_t)(bb + (int64_t)gcol * M + off) * 2u;
                        __asm__ volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                                         :: "l"(addr), "r"(q0), "r"(q1), "r"(q2), "r"(q3) : "memory");
                    } else {
                        uint32_t qs[4] = {q0, q1, q2, q3};
                        for (int i = 0; i < 8; ++i) {
                            const int ri = rloc + i;
                            const int tri = ri / TW;
                            const int tci = ri - tri * TW;
                            const int ohi = tile_h0 + tri;
                            const int owi = tile_w0 + tci;
                            if (gcol < N && ohi < p.out_h && owi < p.out_w) {
                                const uint16_t hv = (uint16_t)((qs[i >> 1] >> ((i & 1) * 16)) & 0xffffu);
                                *((uint16_t *)(uintptr_t)yout +
                                  ((bb + (int64_t)gcol * M + (int64_t)ohi * p.out_w + owi))) = hv;
                            }
                        }
                    }
                }
            }
        }
    } else {
        (void)col0;
        CI_HMMA_EPILOGUE_HALF_SP(p.y, TW);
    }
}

extern "C" __global__ void __attribute__((launch_bounds(256, 3)))
nvk_conv2d_igemm_f16_m128_pk3(nvk_conv_igemm_fwd_params p)
{
    ci_conv2d_f16_patch_ldm_body<16>(p);
}

/* ---- Spatial 16x16 tiled f16 conv2d k3 s1 (HMMA) -----------------------
 * For stride=1/dilation=1 3x3 convolutions the flat M128 kernel re-reads
 * every 3x3 input window from global memory.  This kernel stages the unique
 * (16+2)x(16+2) input patch for the channels touched by each K tile into
 * shared memory, so the A-tile population is a pure shared-memory gather.
 * Block tile is 256x64 (16 warps / 512 threads), 2 blocks/SM for full
 * 1024-thread occupancy while cutting global A traffic by ~5x. */
#define CI_SPACE_H 16
#define CI_SPACE_W 16
#define CI_SPACE_M (CI_SPACE_H * CI_SPACE_W)
#define CI_SPACE_PH (CI_SPACE_H + 2)
#define CI_SPACE_PW (CI_SPACE_W + 2)
#define CI_SPACE_PATCH_ELEMS (CI_SPACE_PH * CI_SPACE_PW)
#define CI_SPACE_PATCH_CH 5

extern "C" __global__ void __attribute__((launch_bounds(512)))
nvk_conv2d_igemm_f16_space_k3(nvk_conv_igemm_fwd_params p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[CI_SPACE_M * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t patch[CI_SPACE_PATCH_CH * CI_SPACE_PATCH_ELEMS];
    __attribute__((shared)) int ci_poff[CI_HMMA_KTILE];

    const int out_h = p.out_h;
    const int out_w = p.out_w;
    const int M = out_h * out_w;
    const int N = p.k;
    const int K = p.c * 9;
    const int batch = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 255;
    const int kgroup = tid >> 8;
    const int tiles_h = (out_h + CI_SPACE_H - 1) / CI_SPACE_H;
    const int tiles_w = (out_w + CI_SPACE_W - 1) / CI_SPACE_W;
    const int n_tiles = (N + CI_HMMA_TILE - 1) / CI_HMMA_TILE;
    const int by = (int)blockIdx.y;
    const int tile_n = by / tiles_h;
    const int tile_h = by - tile_n * tiles_h;
    const int tile_w = (int)blockIdx.x;
    const int col0 = tile_n * CI_HMMA_TILE;
    (void)tiles_w;
    (void)n_tiles;

    const int local_oh = row_off >> 4;
    const int local_ow = row_off & 15;
    const int ih0 = tile_h * CI_SPACE_H - p.pad_h;
    const int iw0 = tile_w * CI_SPACE_W - p.pad_w;
    const int hw = p.h * p.width;
    const uint64_t w_base = p.w;
    const uint16_t *x16 = (const uint16_t *)(uintptr_t)p.x;
    const int64_t batch_x = (int64_t)batch * p.c * hw;
    const int stage_row_off = local_oh * CI_SPACE_PW + local_ow;

    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
        const int cbase = k0 / 9;
        const int cend = (k0 + CI_HMMA_KTILE - 1) / 9;
        const int nch = cend - cbase + 1;
        if (tid < CI_HMMA_KTILE) {
            const int kk = k0 + tid;
            if (kk < K) {
                const int cc = kk / 9;
                const int rem = kk - cc * 9;
                const int rr = rem / 3;
                const int ss = rem - rr * 3;
                ci_poff[tid] = (cc - cbase) * CI_SPACE_PATCH_ELEMS +
                               rr * CI_SPACE_PW + ss;
            } else {
                ci_poff[tid] = 0;
            }
        }
        if (tid < 256)
            ci_stage_b_f16_256(b_stage, w_base, K, N, col0, k0, tid);
        for (int idx = tid; idx < nch * CI_SPACE_PATCH_ELEMS; idx += 512) {
            const int lc = idx / CI_SPACE_PATCH_ELEMS;
            const int rem = idx - lc * CI_SPACE_PATCH_ELEMS;
            const int pr = rem / CI_SPACE_PW;
            const int pc = rem - pr * CI_SPACE_PW;
            const int cc = cbase + lc;
            const int ih = ih0 + pr;
            const int iw = iw0 + pc;
            uint16_t value = 0;
            if (cc < p.c && (unsigned)ih < (unsigned)p.h &&
                (unsigned)iw < (unsigned)p.width)
                value = x16[batch_x + (int64_t)cc * hw +
                            (int64_t)ih * p.width + iw];
            patch[idx] = value;
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");

        for (int chunk = 0; chunk < 2; ++chunk) {
            const int kb = kgroup * 16 + chunk * 8;
            const int q0 = ci_poff[kb + 0] + stage_row_off;
            const int q1 = ci_poff[kb + 1] + stage_row_off;
            const int q2 = ci_poff[kb + 2] + stage_row_off;
            const int q3 = ci_poff[kb + 3] + stage_row_off;
            const int q4 = ci_poff[kb + 4] + stage_row_off;
            const int q5 = ci_poff[kb + 5] + stage_row_off;
            const int q6 = ci_poff[kb + 6] + stage_row_off;
            const int q7 = ci_poff[kb + 7] + stage_row_off;
            const uint16_t v0 = patch[q0];
            const uint16_t v1 = patch[q1];
            const uint16_t v2 = patch[q2];
            const uint16_t v3 = patch[q3];
            const uint16_t v4 = patch[q4];
            const uint16_t v5 = patch[q5];
            const uint16_t v6 = patch[q6];
            const uint16_t v7 = patch[q7];
            const uint32_t qa0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
            const uint32_t qa1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
            const uint32_t qa2 = (uint32_t)v4 | ((uint32_t)v5 << 16);
            const uint32_t qa3 = (uint32_t)v6 | ((uint32_t)v7 << 16);
            ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }

    const int _wm = (warp >> 1) * 32;
    const int _wn = (warp & 1) * 32;
    const int _fr = lane >> 2;
    const int _fc = (lane & 3) * 2;
    const int64_t _bb = (int64_t)batch * N * M;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int _col = col0 + _wn + nt * 8 + _fc;
            const int _lr = _wm + mt * 16 + _fr;
            const int _oh_a = tile_h * CI_SPACE_H + (_lr >> 4);
            const int _ow_a = tile_w * CI_SPACE_W + (_lr & 15);
            const bool _va = _oh_a < out_h && _ow_a < out_w;
            const int _ra = _oh_a * out_w + _ow_a;
            const int _lr_b = _lr + 8;
            const int _oh_b = tile_h * CI_SPACE_H + (_lr_b >> 4);
            const int _ow_b = tile_w * CI_SPACE_W + (_lr_b & 15);
            const bool _vb = _oh_b < out_h && _ow_b < out_w;
            const int _rb = _oh_b * out_w + _ow_b;
            const bool _c0 = _col < N;
            const bool _c1 = _col + 1 < N;
            const int64_t _b0 = _bb + (int64_t)_col * M;
            const int64_t _b1 = _bb + (int64_t)(_col + 1) * M;
            ci_hmma_store_half(p.y, _b0 + _ra, acc[mt][nt][0],
                               p.alpha, p.beta, _c0 && _va);
            ci_hmma_store_half(p.y, _b1 + _ra, acc[mt][nt][1],
                               p.alpha, p.beta, _c1 && _va);
            ci_hmma_store_half(p.y, _b0 + _rb, acc[mt][nt][2],
                               p.alpha, p.beta, _c0 && _vb);
            ci_hmma_store_half(p.y, _b1 + _rb, acc[mt][nt][3],
                               p.alpha, p.beta, _c1 && _vb);
        }
    }
}

/* ---- f16 conv1d input gradient / ConvTranspose1d (HMMA) ---------------- */
extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv1d_igemm_dx_f16(nvk_conv_igemm_dx_params p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];

    const int M = p.dx_w;
    const int N = p.dx_c;
    const int K = p.dy_c * p.fw;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * CI_HMMA_TILE;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 63;
    const int kgroup = tid >> 6;
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    const int row_n = col0 + row_off;
    const bool row_n_valid = row_n < N;
    const uint64_t dy_base = p.dy;
    const uint64_t w_base = p.w;

    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
#define CI_DX1D_EVAL_D(IN, OUT)                                               \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _co = _in / p.fw;                                    \
                const int _kw = _in - _co * p.fw;                              \
                const int _num = row_m + p.pad_w - _kw;                        \
                if (_num >= 0 && (_num % p.stride_w) == 0) {                   \
                    const int _o = _num / p.stride_w;                          \
                    if (_o < p.dy_w)                                           \
                        _v = ((const uint16_t *)(uintptr_t)dy_base)[            \
                            ((int64_t)batch * p.dy_c + _co) * p.dy_w + _o];    \
                }                                                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_DX1D_EVAL_W(IN, OUT)                                               \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_n_valid && _in < K) {                                      \
                const int _co = _in / p.fw;                                    \
                const int _kw = _in - _co * p.fw;                              \
                _v = ((const uint16_t *)(uintptr_t)w_base)[                    \
                    ((int64_t)_co * N + row_n) * p.fw + _kw];                  \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_DX1D_PAIR(QA, QB, BASE)                                            \
        do {                                                                   \
            uint16_t _x0, _x1, _w0, _w1;                                       \
            CI_DX1D_EVAL_D((BASE), _x0);                                       \
            CI_DX1D_EVAL_D((BASE) + 1, _x1);                                   \
            CI_DX1D_EVAL_W((BASE), _w0);                                       \
            CI_DX1D_EVAL_W((BASE) + 1, _w1);                                   \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
            QB = (uint32_t)_w0 | ((uint32_t)_w1 << 16);                        \
        } while (0)
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int kb = kgroup * 16 + chunk * 8;
            uint32_t qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
            CI_DX1D_PAIR(qa0, qb0, k0 + kb + 0);
            CI_DX1D_PAIR(qa1, qb1, k0 + kb + 2);
            CI_DX1D_PAIR(qa2, qb2, k0 + kb + 4);
            CI_DX1D_PAIR(qa3, qb3, k0 + kb + 6);
            ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            ci_sts4(&b_stage[row_off * CI_HMMA_PITCH + kb], qb0, qb1, qb2, qb3);
        }
#undef CI_DX1D_PAIR
#undef CI_DX1D_EVAL_W
#undef CI_DX1D_EVAL_D
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    CI_HMMA_EPILOGUE_HALF(p.dx);
}

/* ---- f16 conv2d input gradient / ConvTranspose2d (HMMA) ---------------- */
template <int FH, int FW>
static __attribute__((device, always_inline)) void
ci_conv2d_dx_f16_body(const nvk_conv_igemm_dx_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];

    const int M = p.dx_h * p.dx_w;
    const int N = p.dx_c;
    const int fh = FH ? FH : p.fh;
    const int fw = FW ? FW : p.fw;
    const int filter_size = fh * fw;
    const int K = p.dy_c * filter_size;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * CI_HMMA_TILE;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 63;
    const int kgroup = tid >> 6;
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    const int row_n = col0 + row_off;
    const bool row_n_valid = row_n < N;
    int hi = 0, wi = 0;
    if (row_valid) {
        hi = row_m / p.dx_w;
        wi = row_m - hi * p.dx_w;
    }
    const uint64_t dy_base = p.dy;
    const uint64_t w_base = p.w;

    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
#define CI_DX2D_EVAL_D(IN, OUT)                                               \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _co = _in / filter_size;                             \
                const int _rem = _in - _co * filter_size;                      \
                const int _r = _rem / fw;                                      \
                const int _s = _rem - _r * fw;                                 \
                const int _nh = hi + p.pad_h - _r * p.dilation_h;              \
                const int _nw = wi + p.pad_w - _s * p.dilation_w;              \
                if (_nh >= 0 && (_nh % p.stride_h) == 0 &&                     \
                    _nw >= 0 && (_nw % p.stride_w) == 0) {                     \
                    const int _oh = _nh / p.stride_h;                          \
                    const int _ow = _nw / p.stride_w;                          \
                    if (_oh < p.dy_h && _ow < p.dy_w)                          \
                        _v = ((const uint16_t *)(uintptr_t)dy_base)[            \
                            (((int64_t)batch * p.dy_c + _co) * p.dy_h + _oh) * \
                                p.dy_w + _ow];                                 \
                }                                                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_DX2D_EVAL_W(IN, OUT)                                               \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_n_valid && _in < K) {                                      \
                const int _co = _in / filter_size;                             \
                const int _rem = _in - _co * filter_size;                      \
                const int _r = _rem / fw;                                      \
                const int _s = _rem - _r * fw;                                 \
                _v = ((const uint16_t *)(uintptr_t)w_base)[                    \
                    (((int64_t)_co * N + row_n) * fh + _r) * fw + _s];         \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_DX2D_PAIR(QA, QB, BASE)                                            \
        do {                                                                   \
            uint16_t _x0, _x1, _w0, _w1;                                       \
            CI_DX2D_EVAL_D((BASE), _x0);                                       \
            CI_DX2D_EVAL_D((BASE) + 1, _x1);                                   \
            CI_DX2D_EVAL_W((BASE), _w0);                                       \
            CI_DX2D_EVAL_W((BASE) + 1, _w1);                                   \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
            QB = (uint32_t)_w0 | ((uint32_t)_w1 << 16);                        \
        } while (0)
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int kb = kgroup * 16 + chunk * 8;
            uint32_t qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
            CI_DX2D_PAIR(qa0, qb0, k0 + kb + 0);
            CI_DX2D_PAIR(qa1, qb1, k0 + kb + 2);
            CI_DX2D_PAIR(qa2, qb2, k0 + kb + 4);
            CI_DX2D_PAIR(qa3, qb3, k0 + kb + 6);
            ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            ci_sts4(&b_stage[row_off * CI_HMMA_PITCH + kb], qb0, qb1, qb2, qb3);
        }
#undef CI_DX2D_PAIR
#undef CI_DX2D_EVAL_W
#undef CI_DX2D_EVAL_D
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    CI_HMMA_EPILOGUE_HALF(p.dx);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv2d_igemm_dx_f16(nvk_conv_igemm_dx_params p)
{
    ci_conv2d_dx_f16_body<0, 0>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv2d_igemm_dx_f16_k4(nvk_conv_igemm_dx_params p)
{
    ci_conv2d_dx_f16_body<4, 4>(p);
}

/* ---- tiled FP32-FMA implicit GEMM (f32 dx, bf16 forward/dx) ----------- */
template <uint32_t Type>
struct CiFwdGather {
    nvk_conv_igemm_fwd_params p;
    int batch;
    int M, N, K;
    int filter_size;

    __attribute__((device, always_inline)) float
    loadA(int row, int inner) const
    {
        const int oh = row / p.out_w;
        const int ow = row - oh * p.out_w;
        const int cc = inner / filter_size;
        const int rem = inner - cc * filter_size;
        const int r = rem / p.fw;
        const int s = rem - r * p.fw;
        const int ih = oh * p.stride_h - p.pad_h + r * p.dilation_h;
        const int iw = ow * p.stride_w - p.pad_w + s * p.dilation_w;
        if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.width)
            return 0.0f;
        const uint64_t index =
            (((uint64_t)batch * p.c + cc) * p.h + ih) * p.width + iw;
        return nvk_gemm_load(p.x, index, Type);
    }

    __attribute__((device, always_inline)) float
    loadB(int col, int inner) const
    {
        return nvk_gemm_load(p.w, (uint64_t)col * K + inner, Type);
    }

    __attribute__((device, always_inline)) void
    store(int row, int col, float accumulator) const
    {
        const int64_t index =
            (int64_t)batch * N * M + (int64_t)col * M + row;
        if (p.alpha == 0.0f) {
            if (p.beta == 0.0f) {
                nvk_gemm_store(p.y, (uint64_t)index, Type, 0.0f);
                return;
            }
            const float old = nvk_gemm_load(p.y, (uint64_t)index, Type);
            nvk_gemm_store(p.y, (uint64_t)index, Type, p.beta * old);
            return;
        }
        float value = p.alpha * accumulator;
        if (p.beta != 0.0f)
            value += p.beta * nvk_gemm_load(p.y, (uint64_t)index, Type);
        nvk_gemm_store(p.y, (uint64_t)index, Type, value);
    }
};

template <uint32_t Type>
struct CiDxGather {
    nvk_conv_igemm_dx_params p;
    int batch;
    int M, N, K;
    int filter_size;

    __attribute__((device, always_inline)) float
    loadA(int row, int inner) const
    {
        const int hi = row / p.dx_w;
        const int wi = row - hi * p.dx_w;
        const int co = inner / filter_size;
        const int rem = inner - co * filter_size;
        const int r = rem / p.fw;
        const int s = rem - r * p.fw;
        const int num_h = hi + p.pad_h - r * p.dilation_h;
        const int num_w = wi + p.pad_w - s * p.dilation_w;
        if (num_h < 0 || (num_h % p.stride_h) != 0 || num_w < 0 ||
            (num_w % p.stride_w) != 0)
            return 0.0f;
        const int oh = num_h / p.stride_h;
        const int ow = num_w / p.stride_w;
        if (oh >= p.dy_h || ow >= p.dy_w)
            return 0.0f;
        const uint64_t index =
            (((uint64_t)batch * p.dy_c + co) * p.dy_h + oh) * p.dy_w + ow;
        return nvk_gemm_load(p.dy, index, Type);
    }

    __attribute__((device, always_inline)) float
    loadB(int col, int inner) const
    {
        const int co = inner / filter_size;
        const int rem = inner - co * filter_size;
        const int r = rem / p.fw;
        const int s = rem - r * p.fw;
        const uint64_t index =
            (((uint64_t)co * N + col) * p.fh + r) * p.fw + s;
        return nvk_gemm_load(p.w, index, Type);
    }

    __attribute__((device, always_inline)) void
    store(int row, int col, float accumulator) const
    {
        const int64_t index =
            (int64_t)batch * N * M + (int64_t)col * M + row;
        if (p.alpha == 0.0f) {
            if (p.beta == 0.0f) {
                nvk_gemm_store(p.dx, (uint64_t)index, Type, 0.0f);
                return;
            }
            const float old = nvk_gemm_load(p.dx, (uint64_t)index, Type);
            nvk_gemm_store(p.dx, (uint64_t)index, Type, p.beta * old);
            return;
        }
        float value = p.alpha * accumulator;
        if (p.beta != 0.0f)
            value += p.beta * nvk_gemm_load(p.dx, (uint64_t)index, Type);
        nvk_gemm_store(p.dx, (uint64_t)index, Type, value);
    }
};

template <typename Gather>
static __attribute__((device, always_inline)) void
ci_fma_tile64(const Gather &g, float a_tile[16][68], float b_tile[16][68])
{
    const int tid = (int)threadIdx.x;
    const int row0 = (int)blockIdx.x * 64;
    const int col0 = (int)blockIdx.y * 64;
    const int thread_row = (tid >> 4) * 4;
    const int thread_col = (tid & 15) * 4;

    float acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < g.K; k0 += 16) {
        for (int i = tid; i < 64 * 16; i += 256) {
            const int r = i & 63;
            const int kk = i >> 6;
            const int row = row0 + r;
            const int inner = k0 + kk;
            a_tile[kk][r] =
                (row < g.M && inner < g.K) ? g.loadA(row, inner) : 0.0f;
        }
        for (int i = tid; i < 64 * 16; i += 256) {
            const int c = i & 63;
            const int kk = i >> 6;
            const int col = col0 + c;
            const int inner = k0 + kk;
            b_tile[kk][c] =
                (col < g.N && inner < g.K) ? g.loadB(col, inner) : 0.0f;
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");
        for (int kk = 0; kk < 16; ++kk) {
            float a0, a1, a2, a3, b0, b1, b2, b3;
            ig_lds4(&a_tile[kk][thread_row], a0, a1, a2, a3);
            ig_lds4(&b_tile[kk][thread_col], b0, b1, b2, b3);
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1;
            acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1;
            acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1;
            acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1;
            acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + thread_row + r;
        if (row >= g.M)
            continue;
        for (int c = 0; c < 4; ++c) {
            const int col = col0 + thread_col + c;
            if (col < g.N)
                g.store(row, col, acc[r][c]);
        }
    }
}

template <uint32_t Type>
static __attribute__((device, always_inline)) void
ci_run_fwd_fma(const nvk_conv_igemm_fwd_params &p)
{
    CiFwdGather<Type> g;
    g.p = p;
    g.batch = (int)blockIdx.z;
    g.M = p.out_h * p.out_w;
    g.N = p.k;
    g.filter_size = p.fh * p.fw;
    g.K = p.c * g.filter_size;
    __attribute__((shared)) float a_tile[16][68];
    __attribute__((shared)) float b_tile[16][68];
    ci_fma_tile64(g, a_tile, b_tile);
}

template <uint32_t Type>
static __attribute__((device, always_inline)) void
ci_run_dx_fma(const nvk_conv_igemm_dx_params &p)
{
    CiDxGather<Type> g;
    g.p = p;
    g.batch = (int)blockIdx.z;
    g.M = p.dx_h * p.dx_w;
    g.N = p.dx_c;
    g.filter_size = p.fh * p.fw;
    g.K = p.dy_c * g.filter_size;
    __attribute__((shared)) float a_tile[16][68];
    __attribute__((shared)) float b_tile[16][68];
    ci_fma_tile64(g, a_tile, b_tile);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv1d_igemm_bf16(nvk_conv_igemm_fwd_params p)
{
    ci_run_fwd_fma<NVK_GEMM_TYPE_BF16>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv2d_igemm_bf16(nvk_conv_igemm_fwd_params p)
{
    ci_run_fwd_fma<NVK_GEMM_TYPE_BF16>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv1d_igemm_dx_f32(nvk_conv_igemm_dx_params p)
{
    ci_run_dx_fma<NVK_GEMM_TYPE_F32>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv2d_igemm_dx_f32(nvk_conv_igemm_dx_params p)
{
    ci_run_dx_fma<NVK_GEMM_TYPE_F32>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv2d_igemm_dx_bf16(nvk_conv_igemm_dx_params p)
{
    ci_run_dx_fma<NVK_GEMM_TYPE_BF16>(p);
}

/* ---- filter-gradient (dW) implicit GEMM, groups supported ------------ */
template <uint32_t Type>
struct CiDwGather {
    nvk_conv_igemm_bwd_params p;
    int group;
    int out_per, in_per, filter_size, M, N, K;

    __attribute__((device, always_inline)) float
    loadA(int row, int inner) const
    {
        const int plane = p.out_h * p.out_w;
        const int batch = inner / plane;
        const int rem = inner - batch * plane;
        const int out_ch = group * out_per + row;
        const uint64_t index =
            ((uint64_t)batch * p.k + (uint64_t)out_ch) * plane + rem;
        return nvk_gemm_load(p.dy, index, Type);
    }

    __attribute__((device, always_inline)) float
    loadB(int col, int inner) const
    {
        const int plane = p.out_h * p.out_w;
        const int batch = inner / plane;
        const int rem = inner - batch * plane;
        const int oh = rem / p.out_w;
        const int ow = rem - oh * p.out_w;
        const int c_local = col / filter_size;
        const int f = col - c_local * filter_size;
        const int r = f / p.fw;
        const int s = f - r * p.fw;
        const int ih = oh * p.stride_h - p.pad_h + r * p.dilation_h;
        const int iw = ow * p.stride_w - p.pad_w + s * p.dilation_w;
        if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.width)
            return 0.0f;
        const int in_ch = group * in_per + c_local;
        const uint64_t index =
            (((uint64_t)batch * p.c + (uint64_t)in_ch) * p.h + ih) * p.width +
            iw;
        return nvk_gemm_load(p.x, index, Type);
    }

    __attribute__((device, always_inline)) void
    store(int row, int col, float accumulator) const
    {
        const int out_ch = group * out_per + row;
        const uint64_t index = (uint64_t)out_ch * N + col;
        if (p.alpha == 0.0f) {
            if (p.beta == 0.0f) {
                nvk_gemm_store(p.dw, index, Type, 0.0f);
                return;
            }
            const float old = nvk_gemm_load(p.dw, index, Type);
            nvk_gemm_store(p.dw, index, Type, p.beta * old);
            return;
        }
        float value = p.alpha * accumulator;
        if (p.beta != 0.0f)
            value += p.beta * nvk_gemm_load(p.dw, index, Type);
        nvk_gemm_store(p.dw, index, Type, value);
    }
};

template <uint32_t Type>
static __attribute__((device, always_inline)) void
ci_run_dw_fma(const nvk_conv_igemm_bwd_params &p)
{
    CiDwGather<Type> g;
    g.p = p;
    g.group = (int)blockIdx.z;
    g.in_per = p.c / p.groups;
    g.out_per = p.k / p.groups;
    g.filter_size = p.fh * p.fw;
    g.M = g.out_per;
    g.N = g.in_per * g.filter_size;
    g.K = p.n * p.out_h * p.out_w;
    __attribute__((shared)) float a_tile[16][68];
    __attribute__((shared)) float b_tile[16][68];
    ci_fma_tile64(g, a_tile, b_tile);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv1d_igemm_dw_f32(nvk_conv_igemm_bwd_params p)
{
    ci_run_dw_fma<NVK_GEMM_TYPE_F32>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv2d_igemm_dw_f32(nvk_conv_igemm_bwd_params p)
{
    ci_run_dw_fma<NVK_GEMM_TYPE_F32>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv1d_igemm_dw_bf16(nvk_conv_igemm_bwd_params p)
{
    ci_run_dw_fma<NVK_GEMM_TYPE_BF16>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv2d_igemm_dw_bf16(nvk_conv_igemm_bwd_params p)
{
    ci_run_dw_fma<NVK_GEMM_TYPE_BF16>(p);
}

static __attribute__((device, always_inline)) void
ci_run_dw_hmma_f16(const nvk_conv_igemm_bwd_params &p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];

    const int group = (int)blockIdx.z;
    const int out_per = p.k / p.groups;
    const int in_per = p.c / p.groups;
    const int filter_size = p.fh * p.fw;
    const int M = out_per;
    const int N = in_per * filter_size;
    const int plane = p.out_h * p.out_w;
    const int K = p.n * plane;
    const int row0 = (int)blockIdx.x * CI_HMMA_TILE;
    const int col0 = (int)blockIdx.y * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 63;
    const int kgroup = tid >> 6;
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    const int row_n = col0 + row_off;
    const bool row_n_valid = row_n < N;
    const int out_ch = group * out_per + row_m;
    const uint64_t x_base = p.x;
    const uint64_t dy_base = p.dy;

    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
#define CI_DW_EVAL_A(IN, OUT)                                                 \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _b = _in / plane;                                    \
                const int _rem = _in - _b * plane;                             \
                const uint64_t _idx =                                          \
                    ((uint64_t)_b * p.k + (uint64_t)out_ch) * plane + _rem;    \
                _v = ((const uint16_t *)(uintptr_t)dy_base)[_idx];             \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_DW_EVAL_B(IN, OUT)                                                 \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_n_valid && _in < K) {                                      \
                const int _b = _in / plane;                                    \
                const int _rem = _in - _b * plane;                             \
                const int _oh = _rem / p.out_w;                                \
                const int _ow = _rem - _oh * p.out_w;                          \
                const int _cl = row_n / filter_size;                           \
                const int _f = row_n - _cl * filter_size;                      \
                const int _r = _f / p.fw;                                      \
                const int _s = _f - _r * p.fw;                                 \
                const int _ih = _oh * p.stride_h - p.pad_h + _r * p.dilation_h;\
                const int _iw = _ow * p.stride_w - p.pad_w + _s * p.dilation_w;\
                if (_ih >= 0 && _ih < p.h && _iw >= 0 && _iw < p.width) {      \
                    const int _ic = group * in_per + _cl;                      \
                    const uint64_t _idx =                                      \
                        (((uint64_t)_b * p.c + (uint64_t)_ic) * p.h + _ih) *   \
                            p.width + _iw;                                     \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[_idx];          \
                }                                                              \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_DW_PAIR(QA, QB, BASE)                                              \
        do {                                                                   \
            uint16_t _a0, _a1, _b0, _b1;                                       \
            CI_DW_EVAL_A((BASE), _a0);                                         \
            CI_DW_EVAL_A((BASE) + 1, _a1);                                     \
            CI_DW_EVAL_B((BASE), _b0);                                         \
            CI_DW_EVAL_B((BASE) + 1, _b1);                                     \
            QA = (uint32_t)_a0 | ((uint32_t)_a1 << 16);                        \
            QB = (uint32_t)_b0 | ((uint32_t)_b1 << 16);                        \
        } while (0)
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int kb = kgroup * 16 + chunk * 8;
            uint32_t qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
            CI_DW_PAIR(qa0, qb0, k0 + kb + 0);
            CI_DW_PAIR(qa1, qb1, k0 + kb + 2);
            CI_DW_PAIR(qa2, qb2, k0 + kb + 4);
            CI_DW_PAIR(qa3, qb3, k0 + kb + 6);
            ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            ci_sts4(&b_stage[row_off * CI_HMMA_PITCH + kb], qb0, qb1, qb2, qb3);
        }
#undef CI_DW_PAIR
#undef CI_DW_EVAL_B
#undef CI_DW_EVAL_A
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }

    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int fr = lane >> 2;
    const int fc = (lane & 3) * 2;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = col0 + wn + nt * 8 + fc;
            const int ra = row0 + wm + mt * 16 + fr;
            const int rb = ra + 8;
            const bool c0 = col < N;
            const bool c1 = col + 1 < N;
            if (ra < M && c0) {
                const uint64_t idx =
                    (uint64_t)(group * out_per + ra) * N + col;
                if (p.alpha == 0.0f) {
                    const float old = p.beta == 0.0f
                        ? 0.0f : p.beta * nvk_gemm_load(p.dw, idx, NVK_GEMM_TYPE_F16);
                    nvk_gemm_store(p.dw, idx, NVK_GEMM_TYPE_F16, old);
                } else {
                    float v = p.alpha * acc[mt][nt][0];
                    if (p.beta != 0.0f)
                        v += p.beta * nvk_gemm_load(p.dw, idx, NVK_GEMM_TYPE_F16);
                    nvk_gemm_store(p.dw, idx, NVK_GEMM_TYPE_F16, v);
                }
            }
            if (ra < M && c1) {
                const uint64_t idx =
                    (uint64_t)(group * out_per + ra) * N + col + 1;
                float v = p.alpha * acc[mt][nt][1];
                if (p.alpha == 0.0f) v = 0.0f;
                if (p.beta != 0.0f)
                    v += p.beta * nvk_gemm_load(p.dw, idx, NVK_GEMM_TYPE_F16);
                nvk_gemm_store(p.dw, idx, NVK_GEMM_TYPE_F16, v);
            }
            if (rb < M && c0) {
                const uint64_t idx =
                    (uint64_t)(group * out_per + rb) * N + col;
                float v = p.alpha * acc[mt][nt][2];
                if (p.alpha == 0.0f) v = 0.0f;
                if (p.beta != 0.0f)
                    v += p.beta * nvk_gemm_load(p.dw, idx, NVK_GEMM_TYPE_F16);
                nvk_gemm_store(p.dw, idx, NVK_GEMM_TYPE_F16, v);
            }
            if (rb < M && c1) {
                const uint64_t idx =
                    (uint64_t)(group * out_per + rb) * N + col + 1;
                float v = p.alpha * acc[mt][nt][3];
                if (p.alpha == 0.0f) v = 0.0f;
                if (p.beta != 0.0f)
                    v += p.beta * nvk_gemm_load(p.dw, idx, NVK_GEMM_TYPE_F16);
                nvk_gemm_store(p.dw, idx, NVK_GEMM_TYPE_F16, v);
            }
        }
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv1d_igemm_dw_f16(nvk_conv_igemm_bwd_params p)
{
    ci_run_dw_hmma_f16(p);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv2d_igemm_dw_f16(nvk_conv_igemm_bwd_params p)
{
    ci_run_dw_hmma_f16(p);
}

/* ---- depthwise filter-gradient (groups == channels), filter_size <= 9 --
 * One block per channel keeps dy reads shared across all filter taps and
 * reduces each tap in shared memory; avoids wasting a 64-row GEMM tile on
 * the single output channel of a depthwise group. */
template <uint32_t Type>
static __attribute__((device, always_inline)) float
ci_dw_x(const nvk_conv_igemm_bwd_params &p, uint16_t dummy_unused,
        int batch, int ch, int ih, int iw) {
  (void)dummy_unused;
  if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.width)
    return 0.0f;
  const uint64_t idx =
      (((uint64_t)batch * p.c + (uint64_t)ch) * p.h + ih) * p.width + iw;
  return nvk_gemm_load(p.x, idx, Type);
}

template <uint32_t Type>
static __attribute__((device, always_inline)) void
ci_dw_reduce_store(const nvk_conv_igemm_bwd_params &p, int ch, int fh, int fw,
                   __attribute__((shared)) float *smem, int ntaps,
                   float *vals) {
  const int tid = (int)threadIdx.x;
  for (int t = 0; t < ntaps; ++t)
    smem[t * (int)blockDim.x + tid] = vals[t];
  __asm__ volatile("bar.sync 0;" ::: "memory");
  for (int stride = (int)blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride)
      for (int t = 0; t < ntaps; ++t)
        smem[t * (int)blockDim.x + tid] +=
            smem[t * (int)blockDim.x + tid + stride];
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  if (tid == 0)
    for (int t = 0; t < ntaps; ++t) {
      const uint64_t idx = (uint64_t)ch * (uint64_t)(p.fh * p.fw) + t;
      float v = p.alpha * smem[t * (int)blockDim.x];
      if (p.beta != 0.0f)
        v += p.beta * nvk_gemm_load(p.dw, idx, Type);
      nvk_gemm_store(p.dw, idx, Type, v);
    }
}

template <uint32_t Type>
static __attribute__((device, always_inline)) void
ci_run_dw_depthwise(const nvk_conv_igemm_bwd_params &p)
{
  const int ch = (int)blockIdx.x;
  if (ch >= p.k) return;
  const int tid = (int)threadIdx.x;
  const int block = (int)blockDim.x;
  const int plane = p.out_h * p.out_w;
  const int K = p.n * plane;
  __attribute__((shared)) float smem[9 * 256];
  if (p.fh == 3 && p.fw == 3) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    for (int base = 0; base < K; base += block) {
      const int idx = base + tid;
      if (idx >= K) continue;
      const int b = idx / plane;
      const int rem = idx - b * plane;
      const int oh = rem / p.out_w;
      const int ow = rem - oh * p.out_w;
      const int i0 = oh * p.stride_h - p.pad_h;
      const int j0 = ow * p.stride_w - p.pad_w;
      const float dyv = nvk_gemm_load(
          p.dy, ((uint64_t)b * p.k + (uint64_t)ch) * plane + rem, Type);
      a0 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0, j0);
      a1 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0, j0 + p.dilation_w);
      a2 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0, j0 + 2 * p.dilation_w);
      a3 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0 + p.dilation_h, j0);
      a4 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0 + p.dilation_h, j0 + p.dilation_w);
      a5 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0 + p.dilation_h, j0 + 2 * p.dilation_w);
      a6 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0 + 2 * p.dilation_h, j0);
      a7 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0 + 2 * p.dilation_h, j0 + p.dilation_w);
      a8 += dyv * ci_dw_x<Type>(p, 0, b, ch, i0 + 2 * p.dilation_h, j0 + 2 * p.dilation_w);
    }
    float vals[9] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
    ci_dw_reduce_store<Type>(p, ch, 3, 3, smem, 9, vals);
  } else if (p.fh == 1 && p.fw <= 9) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    for (int base = 0; base < K; base += block) {
      const int idx = base + tid;
      if (idx >= K) continue;
      const int b = idx / plane;
      const int rem = idx - b * plane;
      const int oh = rem / p.out_w;
      const int ow = rem - oh * p.out_w;
      const int j0 = ow * p.stride_w - p.pad_w;
      const float dyv = nvk_gemm_load(
          p.dy, ((uint64_t)b * p.k + (uint64_t)ch) * plane + rem, Type);
      const int fw = p.fw, dw = p.dilation_w;
#define CI_DW1_ADD(ACC, S)                                                    \
      if ((S) < fw) ACC += dyv * ci_dw_x<Type>(p, 0, b, ch, 0, j0 + (S) * dw)
      CI_DW1_ADD(a0, 0); CI_DW1_ADD(a1, 1); CI_DW1_ADD(a2, 2);
      CI_DW1_ADD(a3, 3); CI_DW1_ADD(a4, 4); CI_DW1_ADD(a5, 5);
      CI_DW1_ADD(a6, 6); CI_DW1_ADD(a7, 7); CI_DW1_ADD(a8, 8);
#undef CI_DW1_ADD
    }
    float vals[9] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
    ci_dw_reduce_store<Type>(p, ch, 1, p.fw, smem, p.fw, vals);
  }
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv_dw_bwd_depthwise_f16(nvk_conv_igemm_bwd_params p)
{
  ci_run_dw_depthwise<NVK_GEMM_TYPE_F16>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv_dw_bwd_depthwise_f32(nvk_conv_igemm_bwd_params p)
{
  ci_run_dw_depthwise<NVK_GEMM_TYPE_F32>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(256)))
nvk_conv_dw_bwd_depthwise_bf16(nvk_conv_igemm_bwd_params p)
{
  ci_run_dw_depthwise<NVK_GEMM_TYPE_BF16>(p);
}

/* ---- grouped conv1d forward (HMMA, one group per blockIdx.y tile) ------ */
extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv1d_grouped_hmma_f16(nvk_conv_dw_params p)
{
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t a_stage[CI_HMMA_TILE * CI_HMMA_PITCH];
    __attribute__((shared)) __attribute__((aligned(16)))
        uint16_t b_stage[CI_HMMA_TILE * CI_HMMA_PITCH];

    const int M = p.out_w;
    const int N = p.k;
    const int out_per = p.k / p.groups;
    const int in_per = p.c / p.groups;
    const int fw = p.fw;
    const int K = in_per * fw;
    const int ntiles = (out_per + CI_HMMA_TILE - 1) / CI_HMMA_TILE;
    const int group = (int)blockIdx.y / ntiles;
    const int ntile = (int)blockIdx.y - group * ntiles;
    const int local_col0 = ntile * CI_HMMA_TILE;
    const int col0 = group * out_per + local_col0;
    const int batch = (int)blockIdx.z;
    const int row0 = (int)blockIdx.x * CI_HMMA_TILE;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_off = tid & 63;
    const int kgroup = tid >> 6;
    const int row_m = row0 + row_off;
    const bool row_valid = row_m < M;
    const int row_n_local = local_col0 + row_off;
    const bool row_n_valid = row_n_local < out_per;
    const int row_n_global = group * out_per + row_n_local;
    const uint64_t x_base = p.x;
    const uint64_t w_base = p.w;

    float acc[2][4][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += CI_HMMA_KTILE) {
#define CI_G1D_EVAL_X(IN, OUT)                                                \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_valid && _in < K) {                                        \
                const int _cc = _in / fw;                                      \
                const int _kw = _in - _cc * fw;                                \
                const int _pos = row_m * p.stride_w +                         \
                                 _kw * p.dilation_w - p.pad_w;                 \
                if (_pos >= 0 && _pos < p.width)                               \
                    _v = ((const uint16_t *)(uintptr_t)x_base)[                \
                        ((int64_t)batch * p.c + group * in_per + _cc) *        \
                            p.width + _pos];                                   \
            }                                                                  \
            OUT = _v;                                                          \
        } while (0)
#define CI_G1D_EVAL_W(IN, OUT)                                                \
        do {                                                                   \
            const int _in = (IN);                                              \
            uint16_t _v = 0;                                                   \
            if (row_n_valid && _in < K)                                        \
                _v = ((const uint16_t *)(uintptr_t)w_base)[                    \
                    (int64_t)row_n_global * K + _in];                          \
            OUT = _v;                                                          \
        } while (0)
#define CI_G1D_PAIR(QA, QB, BASE)                                             \
        do {                                                                   \
            uint16_t _x0, _x1, _w0, _w1;                                       \
            CI_G1D_EVAL_X((BASE), _x0);                                        \
            CI_G1D_EVAL_X((BASE) + 1, _x1);                                    \
            CI_G1D_EVAL_W((BASE), _w0);                                        \
            CI_G1D_EVAL_W((BASE) + 1, _w1);                                    \
            QA = (uint32_t)_x0 | ((uint32_t)_x1 << 16);                        \
            QB = (uint32_t)_w0 | ((uint32_t)_w1 << 16);                        \
        } while (0)
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int kb = kgroup * 16 + chunk * 8;
            uint32_t qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
            CI_G1D_PAIR(qa0, qb0, k0 + kb + 0);
            CI_G1D_PAIR(qa1, qb1, k0 + kb + 2);
            CI_G1D_PAIR(qa2, qb2, k0 + kb + 4);
            CI_G1D_PAIR(qa3, qb3, k0 + kb + 6);
            ci_sts4(&a_stage[row_off * CI_HMMA_PITCH + kb], qa0, qa1, qa2, qa3);
            ci_sts4(&b_stage[row_off * CI_HMMA_PITCH + kb], qb0, qb1, qb2, qb3);
        }
#undef CI_G1D_PAIR
#undef CI_G1D_EVAL_W
#undef CI_G1D_EVAL_X
        __asm__ volatile("bar.sync 0;" ::: "memory");
        ci_hmma_tile(a_stage, b_stage, lane, warp, acc);
        __asm__ volatile("bar.sync 0;" ::: "memory");
    }

    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int fr = lane >> 2;
    const int fc = (lane & 3) * 2;
    const int col_limit = group * out_per + out_per;
    const int64_t bb = (int64_t)batch * N * M;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = col0 + wn + nt * 8 + fc;
            const int ra = row0 + wm + mt * 16 + fr;
            const int rb = ra + 8;
            const bool c0 = col < col_limit;
            const bool c1 = col + 1 < col_limit;
            const int64_t b0 = bb + (int64_t)col * M;
            const int64_t b1 = bb + (int64_t)(col + 1) * M;
            ci_hmma_store_half(p.y, b0 + ra, acc[mt][nt][0], p.alpha, p.beta,
                               c0 && ra < M);
            ci_hmma_store_half(p.y, b1 + ra, acc[mt][nt][1], p.alpha, p.beta,
                               c1 && ra < M);
            ci_hmma_store_half(p.y, b0 + rb, acc[mt][nt][2], p.alpha, p.beta,
                               c0 && rb < M);
            ci_hmma_store_half(p.y, b1 + rb, acc[mt][nt][3], p.alpha, p.beta,
                               c1 && rb < M);
        }
}

/* ---- grouped / depthwise forward (f16 / f32) -------------------------- */
#define CI_DW_WMAX 1024
#define CI_DW_OUTS 8

template <uint32_t Type>
static __attribute__((device, always_inline)) void
ci_conv1d_dw_body(const nvk_conv_dw_params &p)
{
    __attribute__((shared)) float wbuf[CI_DW_WMAX];

    const int out_ch = (int)blockIdx.y;
    const int batch = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int in_per_group = p.c / p.groups;
    const int out_per_group = p.k / p.groups;
    const int group = out_ch / out_per_group;
    const int cbase = group * in_per_group;
    const int M = p.out_w;
    const int base_o = (int)blockIdx.x * (128 * CI_DW_OUTS) + tid * CI_DW_OUTS;
    const int weight_count = in_per_group * p.fw;
    for (int i = tid; i < weight_count; i += 128)
        wbuf[i] = nvk_gemm_load(
            p.w, (uint64_t)out_ch * weight_count + i, Type);
    __syncthreads();
    if (base_o >= M)
        return;

    float acc[CI_DW_OUTS];
#pragma unroll
    for (int j = 0; j < CI_DW_OUTS; ++j)
        acc[j] = 0.0f;

    for (int ci = 0; ci < in_per_group; ++ci) {
        const float *wptr = wbuf + ci * p.fw;
        const int64_t row_base =
            ((int64_t)batch * p.c + (cbase + ci)) * p.width;
        if (p.stride_w == 1 && p.dilation_w == 1) {
#define CI_DW1D_FIXED(FWV)                                                    \
            do {                                                               \
                float win[FWV + CI_DW_OUTS - 1];                               \
                const int in0 = base_o - p.pad_w;                              \
                _Pragma("unroll") for (int j = 0; j < FWV + CI_DW_OUTS - 1; ++j) { \
                    const int pos = in0 + j;                                   \
                    win[j] = (pos >= 0 && pos < p.width)                       \
                                 ? nvk_gemm_load(p.x, (uint64_t)(row_base + pos), Type) \
                                 : 0.0f;                                      \
                }                                                              \
                _Pragma("unroll") for (int kw = 0; kw < FWV; ++kw) {           \
                    const float wv = wptr[kw];                                 \
                    _Pragma("unroll") for (int j = 0; j < CI_DW_OUTS; ++j)     \
                        acc[j] += wv * win[j + kw];                            \
                }                                                              \
            } while (0)
            if (p.fw == 3) {
                CI_DW1D_FIXED(3);
            } else if (p.fw == 7) {
                CI_DW1D_FIXED(7);
            } else {
                /* Sliding 8-output window for generic filter width. */
                float win[CI_DW_OUTS];
                const int in0 = base_o - p.pad_w;
#pragma unroll
                for (int j = 0; j < CI_DW_OUTS; ++j) {
                    const int pos = in0 + j;
                    win[j] = (pos >= 0 && pos < p.width)
                                 ? nvk_gemm_load(p.x, (uint64_t)(row_base + pos), Type)
                                 : 0.0f;
                }
                for (int kw = 0; kw < p.fw; ++kw) {
                    const float wv = wptr[kw];
#pragma unroll
                    for (int j = 0; j < CI_DW_OUTS; ++j)
                        acc[j] += wv * win[j];
                    const int pos = in0 + kw + CI_DW_OUTS;
                    const float next = (pos >= 0 && pos < p.width)
                                           ? nvk_gemm_load(p.x, (uint64_t)(row_base + pos), Type)
                                           : 0.0f;
#pragma unroll
                    for (int j = 0; j + 1 < CI_DW_OUTS; ++j)
                        win[j] = win[j + 1];
                    win[CI_DW_OUTS - 1] = next;
                }
            }
#undef CI_DW1D_FIXED
        } else if (p.dilation_w == 1) {
            /* Union of 8 windows: each input sample loaded at most once. */
            const int span = (CI_DW_OUTS - 1) * p.stride_w + p.fw;
            const int in_start = base_o * p.stride_w - p.pad_w;
            for (int t = 0; t < span; ++t) {
                const int pos = in_start + t;
                if (pos < 0 || pos >= p.width)
                    continue;
                const float xv = nvk_gemm_load(
                    p.x, (uint64_t)(row_base + pos), Type);
#pragma unroll
                for (int j = 0; j < CI_DW_OUTS; ++j) {
                    const int kw = t - j * p.stride_w;
                    if ((unsigned)kw < (unsigned)p.fw)
                        acc[j] += xv * wptr[kw];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < CI_DW_OUTS; ++j) {
                const int o = base_o + j;
                if (o >= M)
                    continue;
                for (int kw = 0; kw < p.fw; ++kw) {
                    const int pos = o * p.stride_w + kw * p.dilation_w -
                                    p.pad_w;
                    if (pos >= 0 && pos < p.width) {
                        const float xv = nvk_gemm_load(
                            p.x, (uint64_t)(row_base + pos), Type);
                        acc[j] += xv * wptr[kw];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < CI_DW_OUTS; ++j) {
        const int o = base_o + j;
        if (o >= M)
            continue;
        const int64_t y_index =
            ((int64_t)batch * p.k + out_ch) * M + o;
        float value = p.alpha * acc[j];
        if (p.beta != 0.0f)
            value += p.beta * nvk_gemm_load(p.y, (uint64_t)y_index, Type);
        nvk_gemm_store(p.y, (uint64_t)y_index, Type, value);
    }
}

template <uint32_t Type>
static __attribute__((device, always_inline)) void
ci_conv2d_dw_body(const nvk_conv_dw_params &p)
{
    __attribute__((shared)) float wbuf[CI_DW_WMAX];

    const int out_ch = (int)blockIdx.y;
    const int batch = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int in_per_group = p.c / p.groups;
    const int out_per_group = p.k / p.groups;
    const int group = out_ch / out_per_group;
    const int cbase = group * in_per_group;
    const int M = p.out_h * p.out_w;
    const int tiles_w = (p.out_w + 63) / 64;
    const int tile = (int)blockIdx.x;
    const int ty = tile / tiles_w;
    const int tx = tile - ty * tiles_w;
    const int lx = tid & 15;
    const int ly = tid >> 4;
    const int oh_base = ty * 16 + ly * 2;
    const int ow_base = tx * 64 + lx * 4;
    const int filter_size = p.fh * p.fw;
    const int weight_count = in_per_group * filter_size;
    for (int i = tid; i < weight_count; i += 128)
        wbuf[i] = nvk_gemm_load(
            p.w, (uint64_t)out_ch * weight_count + i, Type);
    __syncthreads();
    if (oh_base >= p.out_h || ow_base >= p.out_w)
        return;

    float acc[2][4];
#pragma unroll
    for (int jr = 0; jr < 2; ++jr)
#pragma unroll
        for (int jc = 0; jc < 4; ++jc)
            acc[jr][jc] = 0.0f;

    for (int ci = 0; ci < in_per_group; ++ci) {
        const float *wbase = wbuf + ci * filter_size;
        const int64_t row_base =
            ((int64_t)batch * p.c + (cbase + ci)) * p.h * p.width;
        if (p.dilation_h == 1 && p.dilation_w == 1 &&
            p.fh == 3 && p.fw == 3 &&
            p.stride_h == 1 && p.stride_w == 1) {
            float patch[4][6];
            const int ih0 = oh_base - p.pad_h;
            const int iw0 = ow_base - p.pad_w;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int ih = ih0 + rr;
#pragma unroll
                for (int cc = 0; cc < 6; ++cc) {
                    const int iw = iw0 + cc;
                    patch[rr][cc] =
                        (ih >= 0 && ih < p.h && iw >= 0 && iw < p.width)
                            ? nvk_gemm_load(
                                  p.x,
                                  (uint64_t)(row_base + (int64_t)ih * p.width + iw),
                                  Type)
                            : 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < 3; ++r) {
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const float wv = wbase[r * 3 + s];
#pragma unroll
                    for (int jr = 0; jr < 2; ++jr)
#pragma unroll
                        for (int jc = 0; jc < 4; ++jc)
                            acc[jr][jc] += wv * patch[jr + r][jc + s];
                }
            }
        } else if (p.dilation_h == 1 && p.dilation_w == 1) {
            const int span_h = p.stride_h + p.fh;
            const int span_w = 3 * p.stride_w + p.fw;
            const int ih0 = oh_base * p.stride_h - p.pad_h;
            const int iw0 = ow_base * p.stride_w - p.pad_w;
            for (int th = 0; th < span_h; ++th) {
                const int ih = ih0 + th;
                if (ih < 0 || ih >= p.h)
                    continue;
                const int r0 = th;
                const int r1 = th - p.stride_h;
                const bool v0 = r0 >= 0 && r0 < p.fh;
                const bool v1 = r1 >= 0 && r1 < p.fh &&
                                (oh_base + 1 < p.out_h);
                if (!v0 && !v1)
                    continue;
                const int64_t line_base = row_base + (int64_t)ih * p.width;
                for (int tw = 0; tw < span_w; ++tw) {
                    const int iw = iw0 + tw;
                    if (iw < 0 || iw >= p.width)
                        continue;
                    const float xv = nvk_gemm_load(
                        p.x, (uint64_t)(line_base + iw), Type);
#pragma unroll
                    for (int jc = 0; jc < 4; ++jc) {
                        const int s = tw - jc * p.stride_w;
                        if ((unsigned)s >= (unsigned)p.fw ||
                            ow_base + jc >= p.out_w)
                            continue;
                        if (v0)
                            acc[0][jc] += xv * wbase[r0 * p.fw + s];
                        if (v1)
                            acc[1][jc] += xv * wbase[r1 * p.fw + s];
                    }
                }
            }
        } else {
#pragma unroll
            for (int jr = 0; jr < 2; ++jr) {
                const int oh = oh_base + jr;
                if (oh >= p.out_h)
                    continue;
#pragma unroll
                for (int jc = 0; jc < 4; ++jc) {
                    const int ow = ow_base + jc;
                    if (ow >= p.out_w)
                        continue;
                    float sum = 0.0f;
                    for (int r = 0; r < p.fh; ++r) {
                        const int ih = oh * p.stride_h - p.pad_h +
                                       r * p.dilation_h;
                        if (ih < 0 || ih >= p.h)
                            continue;
                        for (int s = 0; s < p.fw; ++s) {
                            const int iw = ow * p.stride_w - p.pad_w +
                                           s * p.dilation_w;
                            if (iw < 0 || iw >= p.width)
                                continue;
                            const float xv = nvk_gemm_load(
                                p.x,
                                (uint64_t)(row_base + (int64_t)ih * p.width + iw),
                                Type);
                            sum += xv * wbase[r * p.fw + s];
                        }
                    }
                    acc[jr][jc] += sum;
                }
            }
        }
    }
#pragma unroll
    for (int jr = 0; jr < 2; ++jr) {
        const int oh = oh_base + jr;
        if (oh >= p.out_h)
            continue;
#pragma unroll
        for (int jc = 0; jc < 4; ++jc) {
            const int ow = ow_base + jc;
            if (ow >= p.out_w)
                continue;
            const int64_t y_index =
                ((int64_t)batch * p.k + out_ch) * M + oh * p.out_w + ow;
            float value = p.alpha * acc[jr][jc];
            if (p.beta != 0.0f)
                value += p.beta * nvk_gemm_load(p.y, (uint64_t)y_index, Type);
            nvk_gemm_store(p.y, (uint64_t)y_index, Type, value);
        }
    }
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv1d_dw_f16(nvk_conv_dw_params p)
{
    ci_conv1d_dw_body<NVK_GEMM_TYPE_F16>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv1d_dw_f32(nvk_conv_dw_params p)
{
    ci_conv1d_dw_body<NVK_GEMM_TYPE_F32>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv2d_dw_f16(nvk_conv_dw_params p)
{
    ci_conv2d_dw_body<NVK_GEMM_TYPE_F16>(p);
}

extern "C" __global__ void __attribute__((launch_bounds(128)))
nvk_conv2d_dw_f32(nvk_conv_dw_params p)
{
    ci_conv2d_dw_body<NVK_GEMM_TYPE_F32>(p);
}
