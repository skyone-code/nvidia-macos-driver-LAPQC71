/* Minimal cuda_bf16.h for the Hackintosh-cuda device builds that use the
 * small-header clang path. Turing has no bf16 conversion instructions, so the
 * widening read is a bit shift and the narrowing write rounds to nearest even
 * in 32-bit lanes (the same arithmetic cvt.rn.bf16.f32 performs). */
#ifndef NVK_SM75_CUDA_BF16_H
#define NVK_SM75_CUDA_BF16_H

typedef unsigned short __nv_bfloat16;

static __attribute__((device, always_inline)) float
__bfloat162float(__nv_bfloat16 value)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    union { unsigned int u; float f; } conv;
    conv.u = (unsigned int)value << 16;
    return conv.f;
#else
    float result;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(result) : "h"(value));
    return result;
#endif
}

static __attribute__((device, always_inline)) __nv_bfloat16
__float2bfloat16(float value)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    union { float f; unsigned int u; } conv;
    conv.f = value;
    const unsigned int rounding_bias = ((conv.u >> 16) & 1u) + 0x7fffu;
    return (__nv_bfloat16)((conv.u + rounding_bias) >> 16);
#else
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
#endif
}

#endif
