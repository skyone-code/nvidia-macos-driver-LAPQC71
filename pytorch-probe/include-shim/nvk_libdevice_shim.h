/* Stand-in for the handful of libdevice (__nv_*) entry points that clang's
 * device functions header lowers to, but which libnvJitLink cannot resolve
 * because no libdevice.10.bc exists on this machine.
 *
 * These are definitions of the same functions libdevice_declares.h declares
 * extern "C", so they satisfy the declaration and let ptxjit link without the
 * bitcode library. Only trivially-expressible ones are covered; anything else
 * still fails loudly with an undefined reference instead of wrong results. */
#ifndef NVK_PT_LIBDEVICE_SHIM_H
#define NVK_PT_LIBDEVICE_SHIM_H

/* 当 clang 通过 --cuda-path 找到并内联 libdevice.10.bc 时（-DNVK_HAVE_LIBDEVICE=1），
 * 这些手写替身必须全部让位：否则同名 inline 定义会盖掉 libdevice 的精确实现
 * （例如 __nv_isinff 的边界语义）。只有在完全没有 libdevice 的裸链法里才启用。 */
#if !defined(NVK_HAVE_LIBDEVICE)

extern "C" {

__attribute__((device, always_inline)) inline int __nv_clz(int x) {
  return x == 0 ? 32 : __builtin_clz((unsigned int)x);
}

__attribute__((device, always_inline)) inline int __nv_clzll(long long x) {
  return x == 0 ? 64 : __builtin_clzll((unsigned long long)x);
}

__attribute__((device, always_inline)) inline int __nv_popc(int x) {
  return __builtin_popcount((unsigned int)x);
}

__attribute__((device, always_inline)) inline int __nv_popcll(long long x) {
  return __builtin_popcountll((unsigned long long)x);
}

__attribute__((device, always_inline)) inline int __nv_isnanf(float x) {
  return x != x;
}

__attribute__((device, always_inline)) inline int __nv_isnand(double x) {
  return x != x;
}

__attribute__((device, always_inline)) inline int __nv_isinff(float x) {
  return x != x ? 0 : (x - x != 0.0f);
}

__attribute__((device, always_inline)) inline unsigned int __nv_float_as_uint(
    float x) {
  union { float f; unsigned int u; } conv;
  conv.f = x;
  return conv.u;
}

__attribute__((device, always_inline)) inline float __nv_uint_as_float(
    unsigned int x) {
  union { unsigned int u; float f; } conv;
  conv.u = x;
  return conv.f;
}

__attribute__((device, always_inline)) inline unsigned int __nv_umulhi(
    unsigned int a,
    unsigned int b) {
  return (unsigned int)(((unsigned long long)a * (unsigned long long)b) >> 32);
}

__attribute__((device, always_inline)) inline int __nv_mulhi(int a, int b) {
  return (int)(((long long)a * (long long)b) >> 32);
}

/* CUB 的位反转 / 前导零族：__nv_brev / __nv_brevll / __nv_ffs / __nv_ffsll 等。
 * NVPTX 没有 brev 指令，用逐位循环实现（常量折叠后编译器会自己优化）。 */
__attribute__((device, always_inline)) inline unsigned int
__nv_brev(unsigned int x) {
  unsigned int r = 0;
  for (int i = 0; i < 32; ++i) {
    r = (r << 1) | (x & 1u);
    x >>= 1;
  }
  return r;
}

__attribute__((device, always_inline)) inline unsigned long long
__nv_brevll(unsigned long long x) {
  unsigned long long r = 0;
  for (int i = 0; i < 64; ++i) {
    r = (r << 1) | (x & 1ull);
    x >>= 1;
  }
  return r;
}

__attribute__((device, always_inline)) inline int __nv_ffs(int x) {
  return x == 0 ? 0 : __builtin_ffs(x);
}

__attribute__((device, always_inline)) inline int __nv_ffsll(long long x) {
  return x == 0 ? 0 : __builtin_ffsll(x);
}

__attribute__((device, always_inline)) inline int __nv_clz_i(int x) { return __nv_clz(x); }

} // extern "C"

#endif /* !NVK_HAVE_LIBDEVICE */

#endif
