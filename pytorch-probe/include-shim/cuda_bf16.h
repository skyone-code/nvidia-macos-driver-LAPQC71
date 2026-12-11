/* PyTorch-specific minimal cuda_bf16.h.
 * `__nv_bfloat16` is a distinct aggregate type (not a typedef of unsigned
 * short) so that c10::BFloat16's converting constructors stay unambiguous.
 * Turing has no bf16 conversion instructions; the widening read is a bit
 * shift and the narrowing write rounds to nearest even, which is exactly
 * what cvt.rn.bf16.f32 computes in software. */
#ifndef NVK_PT_CUDA_BF16_H
#define NVK_PT_CUDA_BF16_H

/* libcu++ 的 cuda/std/limits 用 __nv_bfloat16_raw{...} 构造特殊值 */
struct __nv_bfloat16_raw {
  unsigned short x;
};

struct __nv_bfloat16 {
  unsigned short x;

  constexpr __nv_bfloat16() : x(0) {}
  constexpr __nv_bfloat16(__nv_bfloat16_raw hr) : x(hr.x) {}
};

struct __nv_bfloat162_raw {
  unsigned short x, y;
};

struct __nv_bfloat162 {
  __nv_bfloat16 x, y;
};

static __attribute__((host)) __attribute__((device, always_inline)) inline float
__bfloat162float(__nv_bfloat16 value) {
  union { unsigned int u; float f; } conv;
  conv.u = (unsigned int)value.x << 16;
  return conv.f;
}

static __attribute__((host)) __attribute__((device, always_inline)) inline __nv_bfloat16
__float2bfloat16(float value) {
  union { float f; unsigned int u; } conv;
  __nv_bfloat16 out;
  conv.f = value;
  const unsigned int bias = ((conv.u >> 16) & 1u) + 0x7fffu;
  out.x = (unsigned short)((conv.u + bias) >> 16);
  return out;
}

static __attribute__((host)) __attribute__((device, always_inline)) inline unsigned short
__bfloat16_as_ushort(__nv_bfloat16 value) {
  return value.x;
}

static __attribute__((host)) __attribute__((device, always_inline)) inline __nv_bfloat16
__ushort_as_bfloat16(unsigned short value) {
  __nv_bfloat16 out;
  out.x = value;
  return out;
}

/* bf16 版数学函数：libcu++ 的 NV_IS_DEVICE 分支同样直接调用 ::hlog 等 */
#define __NVK_BF16_BOTH static __attribute__((host)) __attribute__((device, always_inline)) inline
__NVK_BF16_BOTH __nv_bfloat16 hlog(__nv_bfloat16 x) {
  return __float2bfloat16(logf(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hlog2(__nv_bfloat16 x) {
  return __float2bfloat16(log2f(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hlog10(__nv_bfloat16 x) {
  return __float2bfloat16(log10f(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hexp(__nv_bfloat16 x) {
  return __float2bfloat16(expf(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hexp2(__nv_bfloat16 x) {
  return __float2bfloat16(exp2f(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hexp10(__nv_bfloat16 x) {
  return __float2bfloat16(powf(10.0f, __bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hsqrt(__nv_bfloat16 x) {
  return __float2bfloat16(sqrtf(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hrsqrt(__nv_bfloat16 x) {
  return __float2bfloat16((1.0f / sqrtf(__bfloat162float(x))));
}
__NVK_BF16_BOTH __nv_bfloat16 hrcp(__nv_bfloat16 x) {
  return __float2bfloat16(1.0f / __bfloat162float(x));
}
__NVK_BF16_BOTH __nv_bfloat16 hsin(__nv_bfloat16 x) {
  return __float2bfloat16(sinf(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 hcos(__nv_bfloat16 x) {
  return __float2bfloat16(cosf(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 htan(__nv_bfloat16 x) {
  return __float2bfloat16(tanf(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat16 __hmax(__nv_bfloat16 a, __nv_bfloat16 b) {
  const float x = __bfloat162float(a), y = __bfloat162float(b);
  return __float2bfloat16((y != y || x > y) ? x : y);
}
__NVK_BF16_BOTH __nv_bfloat16 __hmin(__nv_bfloat16 a, __nv_bfloat16 b) {
  const float x = __bfloat162float(a), y = __bfloat162float(b);
  return __float2bfloat16((y != y || x < y) ? x : y);
}
__NVK_BF16_BOTH bool __hisnan(__nv_bfloat16 x) {
  return ((x.x & 0x7FFFu) > 0x7F80u);
}
__NVK_BF16_BOTH bool __hisinf(__nv_bfloat16 x) {
  return ((x.x & 0x7FFFu) == 0x7F80u);
}
__NVK_BF16_BOTH __nv_bfloat16 __habs(__nv_bfloat16 x) {
  return __float2bfloat16(fabsf(__bfloat162float(x)));
}
__NVK_BF16_BOTH __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) {
  __nv_bfloat162 r;
  r.x = a;
  r.y = b;
  return r;
}
__NVK_BF16_BOTH __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
}
__NVK_BF16_BOTH __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) {
  return __halves2bfloat162(a, a);
}
__NVK_BF16_BOTH __nv_bfloat16 __low2bfloat16(__nv_bfloat162 a) { return a.x; }
__NVK_BF16_BOTH __nv_bfloat16 __high2bfloat16(__nv_bfloat162 a) { return a.y; }
#undef __NVK_BF16_BOTH

#endif
