/* Stand-in for CUDA's device_atomic_functions.h. clang's intrinsics header
 * only provides the float2/float4 atomicAdd overloads; the scalar forms live
 * in the CUDA toolkit header, which a -nocudainc build does not have.
 * Generic-address-space atom.* instructions cover global and shared memory. */
#ifndef NVK_PT_DEVICE_ATOMIC_H
#define NVK_PT_DEVICE_ATOMIC_H

#define __NVK_ATOM __attribute__((device, always_inline)) static inline

__NVK_ATOM int atomicAdd(int* address, int val) {
  int old;
  asm volatile("atom.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned int atomicAdd(unsigned int* address, unsigned int val) {
  unsigned int old;
  asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned long long atomicAdd(unsigned long long* address,
                                        unsigned long long val) {
  unsigned long long old;
  asm volatile("atom.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(address), "l"(val) : "memory");
  return old;
}

__NVK_ATOM float atomicAdd(float* address, float val) {
  float old;
  asm volatile("atom.add.f32 %0, [%1], %2;" : "=f"(old) : "l"(address), "f"(val) : "memory");
  return old;
}

__NVK_ATOM double atomicAdd(double* address, double val) {
  double old;
  asm volatile("atom.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(address), "d"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicSub(int* address, int val) {
  int old;
  asm volatile("atom.sub.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicMax(int* address, int val) {
  int old;
  asm volatile("atom.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned int atomicMax(unsigned int* address, unsigned int val) {
  unsigned int old;
  asm volatile("atom.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicMin(int* address, int val) {
  int old;
  asm volatile("atom.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned int atomicMin(unsigned int* address, unsigned int val) {
  unsigned int old;
  asm volatile("atom.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicExch(int* address, int val) {
  int old;
  asm volatile("atom.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned int atomicExch(unsigned int* address, unsigned int val) {
  unsigned int old;
  asm volatile("atom.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned long long atomicExch(unsigned long long* address,
                                         unsigned long long val) {
  unsigned long long old;
  asm volatile("atom.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(address), "l"(val) : "memory");
  return old;
}

__NVK_ATOM float atomicExch(float* address, float val) {
  float old;
  asm volatile("atom.exch.b32 %0, [%1], %2;" : "=f"(old) : "l"(address), "f"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicCAS(int* address, int compare, int val) {
  int old;
  asm volatile("atom.cas.b32 %0, [%1], %2, %3;"
               : "=r"(old) : "l"(address), "r"(compare), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned int atomicCAS(unsigned int* address, unsigned int compare,
                                  unsigned int val) {
  unsigned int old;
  asm volatile("atom.cas.b32 %0, [%1], %2, %3;"
               : "=r"(old) : "l"(address), "r"(compare), "r"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned long long atomicCAS(unsigned long long* address,
                                        unsigned long long compare,
                                        unsigned long long val) {
  unsigned long long old;
  asm volatile("atom.cas.b64 %0, [%1], %2, %3;"
               : "=l"(old) : "l"(address), "l"(compare), "l"(val) : "memory");
  return old;
}

__NVK_ATOM unsigned short atomicCAS(unsigned short* address,
                                   unsigned short compare,
                                   unsigned short val) {
  unsigned short old;
  asm volatile("atom.cas.b16 %0, [%1], %2, %3;"
               : "=h"(old) : "l"(address), "h"(compare), "h"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicAnd(int* address, int val) {
  int old;
  asm volatile("atom.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicOr(int* address, int val) {
  int old;
  asm volatile("atom.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

__NVK_ATOM int atomicXor(int* address, int val) {
  int old;
  asm volatile("atom.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(val) : "memory");
  return old;
}

#undef __NVK_ATOM

#endif
