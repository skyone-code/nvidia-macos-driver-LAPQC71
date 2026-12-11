/* Minimal cuda_fp16.h for the Hackintosh-cuda device builds that use the
 * small-header clang path (no official CUDA toolkit headers on this Mac).
 * Only the conversions the GEMM kernel needs are provided; half arithmetic is
 * done through float, as tinyblas_gemm_f32 does. */
#ifndef NVK_SM75_CUDA_FP16_H
#define NVK_SM75_CUDA_FP16_H

typedef unsigned short __half;

static __attribute__((device, always_inline)) float
__half2float(__half value)
{
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
    return result;
}

static __attribute__((device, always_inline)) __half
__float2half(float value)
{
    unsigned short result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}

#endif
