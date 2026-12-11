/* PyTorch-specific minimal cuda_fp16.h.
 *
 * `__half` is a distinct aggregate type rather than a typedef of unsigned
 * short, otherwise c10::Half's converting constructors become ambiguous the
 * same way c10::BFloat16's did. Conversions are pure bit manipulation, so the
 * same definitions are valid in host and device code (no NVPTX asm, which
 * would break the host semantic pass). */
#ifndef NVK_PT_CUDA_FP16_H
#define NVK_PT_CUDA_FP16_H

#define __NVK_FP16_BOTH \
  static __attribute__((host)) __attribute__((device, always_inline)) inline

/* CUDA 的 __half_raw / __half2_raw：cuda/std/limits 等 libcu++ 头用
 * `type(__half_raw{0x7c00u})` 构造特殊值，所以 __half 必须有从 raw 的转换构造。 */
struct __half_raw {
  unsigned short x;
};

struct __half {
  unsigned short __x;

  constexpr __half() : __x(0) {}
  constexpr __half(__half_raw hr) : __x(hr.x) {}
};

struct __half2_raw {
  unsigned short x, y;
};

/* CUDA's cuda_fp16.hpp exposes the C++ aliases `half` / `half2`. */
typedef __half half;

struct __half2 {
  __half x;
  __half y;
};

typedef __half2 half2;

__NVK_FP16_BOTH float nvk_f16_to_f32(unsigned short h) {
  const unsigned int sign = (unsigned int)(h & 0x8000u) << 16;
  unsigned int exp = (h >> 10) & 0x1Fu;
  unsigned int mant = h & 0x3FFu;
  unsigned int out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 113u; /* 127 - 15 + 1 */
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      out = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  union { unsigned int u; float f; } conv;
  conv.u = out;
  return conv.f;
}

__NVK_FP16_BOTH unsigned short nvk_f32_to_f16(float f) {
  union { float f; unsigned int u; } conv;
  conv.f = f;
  const unsigned int u = conv.u;
  const unsigned int sign = (u >> 16) & 0x8000u;
  const unsigned int raw_exp = (u >> 23) & 0xFFu;
  const unsigned int mant = u & 0x7FFFFFu;

  if (raw_exp == 0xFFu)
    return (unsigned short)(sign | 0x7C00u | (mant ? 0x200u : 0u));

  const int exp = (int)raw_exp - 127 + 15;

  if (exp <= 0) {
    if (exp < -10)
      return (unsigned short)sign;
    const unsigned int full = mant | 0x800000u;
    const unsigned int shift = (unsigned int)(14 - exp);
    unsigned int half = full >> shift;
    const unsigned int rem = full & ((1u << shift) - 1u);
    const unsigned int halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (half & 1u)))
      ++half;
    return (unsigned short)(sign | half);
  }

  if (exp >= 31)
    return (unsigned short)(sign | 0x7C00u);

  unsigned int half_exp = (unsigned int)exp << 10;
  unsigned int half_mant = mant >> 13;
  const unsigned int rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
    if (++half_mant == 0x400u) {
      half_mant = 0;
      half_exp += 0x400u;
      if (half_exp >= (31u << 10))
        return (unsigned short)(sign | 0x7C00u);
    }
  }
  return (unsigned short)(sign | half_exp | half_mant);
}

__NVK_FP16_BOTH float __half2float(__half value) {
  return nvk_f16_to_f32(value.__x);
}

__NVK_FP16_BOTH __half __float2half(float value) {
  __half out;
  out.__x = nvk_f32_to_f16(value);
  return out;
}

__NVK_FP16_BOTH short __half_as_short(__half value) {
  return (short)value.__x;
}

__NVK_FP16_BOTH __half __short_as_half(short value) {
  __half out;
  out.__x = (unsigned short)value;
  return out;
}

__NVK_FP16_BOTH unsigned short __half_as_ushort(__half value) {
  return value.__x;
}

__NVK_FP16_BOTH __half __ushort_as_half(unsigned short value) {
  __half out;
  out.__x = value;
  return out;
}

__NVK_FP16_BOTH __half __hneg(__half value) {
  __half out;
  out.__x = (unsigned short)(value.__x ^ 0x8000u);
  return out;
}

__NVK_FP16_BOTH __half __habs(__half value) {
  __half out;
  out.__x = (unsigned short)(value.__x & 0x7FFFu);
  return out;
}

__NVK_FP16_BOTH __half __hadd(__half a, __half b) {
  return __float2half(__half2float(a) + __half2float(b));
}

__NVK_FP16_BOTH __half __hsub(__half a, __half b) {
  return __float2half(__half2float(a) - __half2float(b));
}

__NVK_FP16_BOTH __half __hmul(__half a, __half b) {
  return __float2half(__half2float(a) * __half2float(b));
}

__NVK_FP16_BOTH __half __hdiv(__half a, __half b) {
  return __float2half(__half2float(a) / __half2float(b));
}

__NVK_FP16_BOTH __half __hfma(__half a, __half b, __half c) {
  return __float2half(__half2float(a) * __half2float(b) + __half2float(c));
}

/* Round-toward-zero int->half. The float conversion rounds to nearest, which
 * differs only for magnitudes beyond fp16's 11-bit mantissa; KernelUtils.cuh
 * uses this solely to produce a zero, so the distinction is inert there. */
static __attribute__((device, always_inline)) inline __half __int2half_rz(
    int value) {
  return __float2half((float)value);
}

/* half2 atomicAdd: Turing has no packed 16-bit float atomics, so this is a
 * 32-bit CAS retry loop that unpacks, adds in float and repacks. */
static __attribute__((device, always_inline)) inline __half2 atomicAdd(
    __half2* address,
    __half2 val) {
  unsigned int* bits = reinterpret_cast<unsigned int*>(address);
  unsigned int old = *bits;
  unsigned int assumed;
  do {
    assumed = old;
    __half2 current;
    current.x.__x = (unsigned short)(assumed & 0xFFFFu);
    current.y.__x = (unsigned short)(assumed >> 16);
    __half2 sum;
    sum.x = __float2half(__half2float(current.x) + __half2float(val.x));
    sum.y = __float2half(__half2float(current.y) + __half2float(val.y));
    const unsigned int packed =
        (unsigned int)sum.x.__x | ((unsigned int)sum.y.__x << 16);
    old = atomicCAS(bits, assumed, packed);
  } while (assumed != old);
  __half2 result;
  result.x.__x = (unsigned short)(old & 0xFFFFu);
  result.y.__x = (unsigned short)(old >> 16);
  return result;
}

/* Turing has no native 16-bit float atomic add, so this is a CAS retry loop
 * on the 16-bit payload. Correctness over speed: PyTorch only reaches this on
 * the sm_70+ path, and ATen/cuda/Atomic.cuh is the only caller. */
static __attribute__((device, always_inline)) inline __half atomicAdd(
    __half* address,
    __half val) {
  unsigned short* bits = reinterpret_cast<unsigned short*>(address);
  unsigned short old = *bits;
  unsigned short assumed;
  do {
    assumed = old;
    const __half sum =
        __float2half(__half2float(__ushort_as_half(assumed)) + __half2float(val));
    old = atomicCAS(bits, assumed, sum.__x);
  } while (assumed != old);
  return __ushort_as_half(old);
}

/* c10::Half routes its __ldg overload through this type. */
static __attribute__((device, always_inline)) inline __half __ldg(
    const __half* ptr) {
  return *ptr;
}

/* ------------------------------------------------------------------
 * 半精度数学函数（对应 CUDA 的 cuda_fp16.hpp / math_functions.hpp）。
 * libcu++（cuda/std/__cmath/*）在 __CUDA_ARCH__ >= 530 时直接调用
 * ::hlog / ::hexp 等全局函数，CUB / thrust 会经由此路径，
 * 缺了它们 CUB 完全不可编译。这里用 float 中转实现等价语义。
 * 只在 device 侧展开（host 侧无对应语义，且我们从不做 host codegen）。
 * ------------------------------------------------------------------ */
#if defined(__cplusplus)
__NVK_FP16_BOTH __half hlog(__half x) {
  return __float2half(logf(__half2float(x)));
}
__NVK_FP16_BOTH __half hlog2(__half x) {
  return __float2half(log2f(__half2float(x)));
}
__NVK_FP16_BOTH __half hlog10(__half x) {
  return __float2half(log10f(__half2float(x)));
}
__NVK_FP16_BOTH __half hexp(__half x) {
  return __float2half(expf(__half2float(x)));
}
__NVK_FP16_BOTH __half hexp2(__half x) {
  return __float2half(exp2f(__half2float(x)));
}
__NVK_FP16_BOTH __half hexp10(__half x) {
  return __float2half(powf(10.0f, __half2float(x)));
}
__NVK_FP16_BOTH __half hsqrt(__half x) {
  return __float2half(sqrtf(__half2float(x)));
}
__NVK_FP16_BOTH __half hrsqrt(__half x) {
  return __float2half((1.0f / sqrtf(__half2float(x))));
}
__NVK_FP16_BOTH __half hrcp(__half x) {
  return __float2half(1.0f / __half2float(x));
}
__NVK_FP16_BOTH __half hsin(__half x) {
  return __float2half(sinf(__half2float(x)));
}
__NVK_FP16_BOTH __half hcos(__half x) {
  return __float2half(cosf(__half2float(x)));
}
__NVK_FP16_BOTH __half htan(__half x) {
  return __float2half(tanf(__half2float(x)));
}
__NVK_FP16_BOTH __half hceil(__half x) {
  return __float2half(ceilf(__half2float(x)));
}
__NVK_FP16_BOTH __half hfloor(__half x) {
  return __float2half(floorf(__half2float(x)));
}
__NVK_FP16_BOTH __half htrunc(__half x) {
  return __float2half(truncf(__half2float(x)));
}
__NVK_FP16_BOTH __half hrint(__half x) {
  return __float2half(rintf(__half2float(x)));
}
#endif /* __cplusplus */

__NVK_FP16_BOTH __half __hmax(__half a, __half b) {
  const float x = __half2float(a), y = __half2float(b);
  return __float2half((y != y || x > y) ? x : y);
}
__NVK_FP16_BOTH __half __hmin(__half a, __half b) {
  const float x = __half2float(a), y = __half2float(b);
  return __float2half((y != y || x < y) ? x : y);
}
__NVK_FP16_BOTH bool __hisnan(__half x) {
  return ((x.__x & 0x7FFFu) > 0x7C00u);
}
__NVK_FP16_BOTH bool __hisinf(__half x) {
  return ((x.__x & 0x7FFFu) == 0x7C00u);
}
__NVK_FP16_BOTH __half2 __halves2half2(__half a, __half b) {
  __half2 r;
  r.x = a;
  r.y = b;
  return r;
}
__NVK_FP16_BOTH __half2 __half2half2(__half a) {
  return __halves2half2(a, a);
}
__NVK_FP16_BOTH __half2 __floats2half2_rn(float a, float b) {
  return __halves2half2(__float2half(a), __float2half(b));
}
__NVK_FP16_BOTH __half __low2half(__half2 a) { return a.x; }
__NVK_FP16_BOTH __half __high2half(__half2 a) { return a.y; }
__NVK_FP16_BOTH float2 __half22float2(__half2 a) {
  float2 r;
  r.x = __half2float(a.x);
  r.y = __half2float(a.y);
  return r;
}
__NVK_FP16_BOTH __half2 __hadd2(__half2 a, __half2 b) {
  return __halves2half2(__float2half(__half2float(a.x) + __half2float(b.x)),
                        __float2half(__half2float(a.y) + __half2float(b.y)));
}
__NVK_FP16_BOTH __half2 __hsub2(__half2 a, __half2 b) {
  return __halves2half2(__float2half(__half2float(a.x) - __half2float(b.x)),
                        __float2half(__half2float(a.y) - __half2float(b.y)));
}
__NVK_FP16_BOTH __half2 __hmul2(__half2 a, __half2 b) {
  return __halves2half2(__float2half(__half2float(a.x) * __half2float(b.x)),
                        __float2half(__half2float(a.y) * __half2float(b.y)));
}
__NVK_FP16_BOTH __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
  return __halves2half2(
      __float2half(__half2float(a.x) * __half2float(b.x) + __half2float(c.x)),
      __float2half(__half2float(a.y) * __half2float(b.y) + __half2float(c.y)));
}
__NVK_FP16_BOTH __half2 __hneg2(__half2 a) {
  return __halves2half2(__float2half(-__half2float(a.x)),
                        __float2half(-__half2float(a.y)));
}
__NVK_FP16_BOTH __half2 __habs2(__half2 a) {
  return __halves2half2(__float2half(fabsf(__half2float(a.x))),
                        __float2half(fabsf(__half2float(a.y))));
}
__NVK_FP16_BOTH __half2 __hmin2(__half2 a, __half2 b) {
  return __halves2half2(__hmin(a.x, b.x), __hmin(a.y, b.y));
}
__NVK_FP16_BOTH __half2 __hmax2(__half2 a, __half2 b) {
  return __halves2half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
}
/* ---- CUDA 的 half 转换/比较接口（cuda_fp16.hpp 提供）----
 * CUTLASS 的 cutlass/half.h、cutlass/float8.h 直接调用这些名字。 */
__NVK_FP16_BOTH __half __float2half_rn(float x) { return __float2half(x); }
__NVK_FP16_BOTH __half __float2half_rz(float x) { return __float2half(x); }
__NVK_FP16_BOTH __half __float2half_ru(float x) { return __float2half(x); }
__NVK_FP16_BOTH __half __float2half_rd(float x) { return __float2half(x); }
__NVK_FP16_BOTH __half __int2half_rn(int x) { return __float2half((float)x); }
__NVK_FP16_BOTH __half __uint2half_rn(unsigned int x) { return __float2half((float)x); }
__NVK_FP16_BOTH __half __uint2half_rz(unsigned int x) { return __float2half((float)x); }
__NVK_FP16_BOTH int __half2int_rn(__half x) { return (int)__half2float(x); }
__NVK_FP16_BOTH int __half2int_rz(__half x) { return (int)__half2float(x); }
__NVK_FP16_BOTH unsigned int __half2uint_rn(__half x) { return (unsigned int)__half2float(x); }
__NVK_FP16_BOTH unsigned int __half2uint_rz(__half x) { return (unsigned int)__half2float(x); }
__NVK_FP16_BOTH long long __half2ll_rn(__half x) { return (long long)__half2float(x); }
__NVK_FP16_BOTH __half __ll2half_rn(long long x) { return __float2half((float)x); }

__NVK_FP16_BOTH bool __heq(__half a, __half b) {
  return __half2float(a) == __half2float(b);
}
__NVK_FP16_BOTH bool __hne(__half a, __half b) {
  return __half2float(a) != __half2float(b);
}
__NVK_FP16_BOTH bool __hlt(__half a, __half b) {
  return __half2float(a) < __half2float(b);
}
__NVK_FP16_BOTH bool __hgt(__half a, __half b) {
  return __half2float(a) > __half2float(b);
}
__NVK_FP16_BOTH bool __hle(__half a, __half b) {
  return __half2float(a) <= __half2float(b);
}
__NVK_FP16_BOTH bool __hge(__half a, __half b) {
  return __half2float(a) >= __half2float(b);
}
/* 无序版本：把 NaN 视作相等（CUDA 的 __hbeq / __hequ 语义） */
__NVK_FP16_BOTH bool __hequ(__half a, __half b) {
  const float x = __half2float(a), y = __half2float(b);
  return (x != x) || (y != y) || x == y;
}
__NVK_FP16_BOTH bool __hneu(__half a, __half b) { return !__hequ(a, b); }
__NVK_FP16_BOTH bool __hltu(__half a, __half b) {
  const float x = __half2float(a), y = __half2float(b);
  return (x != x) || (y != y) || x < y;
}
__NVK_FP16_BOTH bool __hgtu(__half a, __half b) {
  const float x = __half2float(a), y = __half2float(b);
  return (x != x) || (y != y) || x > y;
}
__NVK_FP16_BOTH bool __hleu(__half a, __half b) { return !__hgtu(a, b); }
__NVK_FP16_BOTH bool __hgeu(__half a, __half b) { return !__hltu(a, b); }
__NVK_FP16_BOTH __half2 __h2div(__half2 a, __half2 b) {
  return __halves2half2(__float2half(__half2float(a.x) / __half2float(b.x)),
                        __float2half(__half2float(a.y) / __half2float(b.y)));
}
__NVK_FP16_BOTH __half2 __float22half2_rn(float2 a) {
  return __halves2half2(__float2half(a.x), __float2half(a.y));
}
__NVK_FP16_BOTH __half2 __float2half2_rn(float a) {
  return __halves2half2(__float2half(a), __float2half(a));
}
__NVK_FP16_BOTH __half2 __low2half2(__half2 a) {
  return __halves2half2(a.x, a.x);
}
__NVK_FP16_BOTH __half2 __high2half2(__half2 a) {
  return __halves2half2(a.y, a.y);
}
#undef __NVK_FP16_BOTH

#endif
