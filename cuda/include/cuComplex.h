#ifndef NVK_CU_COMPLEX_H
#define NVK_CU_COMPLEX_H

/* CUDA complex storage is the interleaved real/imaginary vector pair ABI.
 * 本头刻意不 include 任何系统头（官方版同样如此），因此 sqrtf 不能依赖
 * <math.h> 已被引入；用 __builtin_sqrtf，host 与 device 两端都能直接映射。 */
typedef struct __attribute__((aligned(8))) cuComplex {
    float x;
    float y;
} cuComplex;

typedef cuComplex cuFloatComplex;

typedef struct __attribute__((aligned(16))) cuDoubleComplex {
    double x;
    double y;
} cuDoubleComplex;

#if defined(__cplusplus)
static_assert(sizeof(cuComplex) == 8, "cuComplex ABI size");
static_assert(alignof(cuComplex) == 8, "cuComplex ABI alignment");
static_assert(sizeof(cuDoubleComplex) == 16, "cuDoubleComplex ABI size");
static_assert(alignof(cuDoubleComplex) == 16, "cuDoubleComplex ABI alignment");
#else
_Static_assert(sizeof(cuComplex) == 8, "cuComplex ABI size");
_Static_assert(_Alignof(cuComplex) == 8, "cuComplex ABI alignment");
_Static_assert(sizeof(cuDoubleComplex) == 16, "cuDoubleComplex ABI size");
_Static_assert(_Alignof(cuDoubleComplex) == 16, "cuDoubleComplex ABI alignment");
#endif

/* ---------------------------------------------------------------------------
 * 访问器与构造函数（CUDA cuComplex.h 的同名接口）。
 * CUTLASS 的 cutlass/complex.h 依赖 cuCrealf / cuCimagf / cuCreal / cuCimag /
 * make_cuFloatComplex 等名字。真实 CUDA 里这些是 __host__ __device__ inline；
 * 这里在 CUDA/clang 下同样给 host+device，普通 C/C++ 宿主编译退化为 static inline。
 * ------------------------------------------------------------------------- */
/* 注意不能只看 __clang__：本头同时被 driver 的 C 源（普通 clang C 编译）包含，
 * 那里 __device__ 属性非法且 -Werror 会直接失败。clang 在 -x cuda 模式下会定义
 * __CUDA__，用它区分「CUDA 编译」与「普通 C/C++ 编译」。 */
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__CUDA_ARCH__)
#define NVK_CUCOMPLEX_HD \
    __attribute__((host)) __attribute__((device, always_inline)) inline
#else
#define NVK_CUCOMPLEX_HD static inline
#endif

NVK_CUCOMPLEX_HD float cuCrealf(cuFloatComplex x) { return x.x; }
NVK_CUCOMPLEX_HD float cuCimagf(cuFloatComplex x) { return x.y; }
NVK_CUCOMPLEX_HD double cuCreal(cuDoubleComplex x) { return x.x; }
NVK_CUCOMPLEX_HD double cuCimag(cuDoubleComplex x) { return x.y; }

NVK_CUCOMPLEX_HD cuFloatComplex make_cuFloatComplex(float x, float y) {
    cuFloatComplex r;
    r.x = x;
    r.y = y;
    return r;
}
NVK_CUCOMPLEX_HD cuFloatComplex make_cuComplex(float x, float y) {
    return make_cuFloatComplex(x, y);
}
NVK_CUCOMPLEX_HD cuDoubleComplex make_cuDoubleComplex(double x, double y) {
    cuDoubleComplex r;
    r.x = x;
    r.y = y;
    return r;
}
NVK_CUCOMPLEX_HD cuFloatComplex cuConjf(cuFloatComplex x) {
    return make_cuFloatComplex(x.x, -x.y);
}
NVK_CUCOMPLEX_HD cuFloatComplex cuCaddf(cuFloatComplex a, cuFloatComplex b) {
    return make_cuFloatComplex(a.x + b.x, a.y + b.y);
}
NVK_CUCOMPLEX_HD cuFloatComplex cuCsubf(cuFloatComplex a, cuFloatComplex b) {
    return make_cuFloatComplex(a.x - b.x, a.y - b.y);
}
NVK_CUCOMPLEX_HD cuFloatComplex cuCmulf(cuFloatComplex a, cuFloatComplex b) {
    return make_cuFloatComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
NVK_CUCOMPLEX_HD cuFloatComplex cuCdivf(cuFloatComplex a, cuFloatComplex b) {
    const float d = b.x * b.x + b.y * b.y;
    return make_cuFloatComplex((a.x * b.x + a.y * b.y) / d,
                               (a.y * b.x - a.x * b.y) / d);
}
NVK_CUCOMPLEX_HD float cuCabsf(cuFloatComplex x) {
    return __builtin_sqrtf(x.x * x.x + x.y * x.y);
}

#undef NVK_CUCOMPLEX_HD

#endif /* NVK_CU_COMPLEX_H */
