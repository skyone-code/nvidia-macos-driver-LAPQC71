/* Device float overloads that clang's cmath patch does not provide.
 * It pulls ::hypot / ::hypotf into std, but there is no device `float` overload,
 * so std::hypot(float, float) promotes to the double version and braced returns
 * like `return {std::log(z0), theta}` fail with a double->float narrowing error.
 * Only the float forms are new; the double ones already exist in <cmath> and
 * defining them again is a redefinition error.
 * Included between __clang_cuda_math.h and __clang_cuda_cmath.h so the latter's
 * using-block picks these up. */
#ifndef NVK_PT_MATH_EXTRA_H
#define NVK_PT_MATH_EXTRA_H

#define __NVK_MATH_HD __attribute__((device, always_inline)) static inline

__NVK_MATH_HD float hypot(float x, float y) {
  return __builtin_hypotf(x, y);
}

__NVK_MATH_HD float log1p(float x) {
  return __builtin_log1pf(x);
}

#undef __NVK_MATH_HD

/* ------------------------------------------------------------------
 * libcu++ / CUB 需要的断言与 trap 入口。
 * 真实 CUDA 里它们在 crt/device_functions.h + assert.h 里；-nocudainc
 * 之后没有任何人提供，libcu++ 的 cuda/std/__atomic 与 CUB 的
 * CubDebug 都会调用它们。
 * ------------------------------------------------------------------ */
extern "C" __device__ __attribute__((noreturn)) inline void
__assert_rtn(const char* func, const char* file, int line, const char* msg) {
  (void)func; (void)file; (void)line; (void)msg;
  __builtin_trap();
}

extern "C" __device__ __attribute__((noreturn)) inline void
__assert_fail(const char* msg, const char* file, unsigned line,
              const char* func) {
  (void)msg; (void)file; (void)line; (void)func;
  __builtin_trap();
}

extern "C" __device__ __attribute__((noreturn)) inline void
__assertfail(const char* msg, const char* file, unsigned line, int /*size*/,
             const char* func) {
  (void)msg; (void)file; (void)line; (void)func;
  __builtin_trap();
}

/* ---- cvta 系列（crt/device_functions.h 提供）----
 * CCCL 的 cuda/__ptx/ptx_helper_functions.h 直接用 ::__cvta_generic_to_shared
 * 等名字。这里用与 clang 内建实现相同的 address_space 强制转换直接写，
 * 避免依赖 __clang_cuda_intrinsics.h 的 __nv_cvta_*_impl（本头在它之前展开）。 */
__device__ __attribute__((always_inline)) inline size_t
__cvta_generic_to_shared(const void* p) {
  return (size_t)(void __attribute__((address_space(3))) *)p;
}
__device__ __attribute__((always_inline)) inline size_t
__cvta_generic_to_global(const void* p) {
  return (size_t)(void __attribute__((address_space(1))) *)p;
}
__device__ __attribute__((always_inline)) inline size_t
__cvta_generic_to_constant(const void* p) {
  return (size_t)(void __attribute__((address_space(4))) *)p;
}
__device__ __attribute__((always_inline)) inline size_t
__cvta_generic_to_local(const void* p) {
  return (size_t)(void __attribute__((address_space(5))) *)p;
}
__device__ __attribute__((always_inline)) inline void*
__cvta_shared_to_generic(size_t p) {
  return (void *)(void __attribute__((address_space(3))) *)p;
}
__device__ __attribute__((always_inline)) inline void*
__cvta_global_to_generic(size_t p) {
  return (void *)(void __attribute__((address_space(1))) *)p;
}
__device__ __attribute__((always_inline)) inline void*
__cvta_constant_to_generic(size_t p) {
  return (void *)(void __attribute__((address_space(4))) *)p;
}
__device__ __attribute__((always_inline)) inline void*
__cvta_local_to_generic(size_t p) {
  return (void *)(void __attribute__((address_space(5))) *)p;
}
/* CUDA 12 的 __nanosleep（crt/device_functions.h）；Nanosleep 是 sm_70+ 指令。 */
__device__ __attribute__((always_inline)) inline void __nanosleep(unsigned ns) {
  asm volatile("nanosleep.u32 %0;" ::"r"(ns));
}

/* 定位 new（placement new）：CUB 的 block_load 等用 __shared__ 临时缓冲上的
 * `new (&x) T(...)`。真实 CUDA 的 <new> 由 libcu++ 提供 device 版本；
 * -nocudainc 之后需要自己给出 host+device 的这两个重载。 */
__attribute__((device, always_inline)) inline void*
operator new(unsigned long, void* __p) noexcept {
  return __p;
}
__attribute__((device, always_inline)) inline void*
operator new[](unsigned long, void* __p) noexcept {
  return __p;
}
__attribute__((device, always_inline)) inline void
operator delete(void*, void*) noexcept {}
__attribute__((device, always_inline)) inline void
operator delete[](void*, void*) noexcept {}

/* 设备端 printf：CUTLASS 的错误路径会用。真实 CUDA 由 crt/device_functions.h
 * 声明为可变参数；这里给一个空实现，避免 ptxjit 需要 vprintf 符号。
 * （-fcuda-allow-variadic-functions 已打开，否则 clang 直接拒绝。） */
#if defined(NVK_CCCL_NEEDS_PRINTF)
extern "C" __device__ __attribute__((always_inline)) inline int printf(
    const char*, ...) {
  return 0;
}
#endif

#endif

