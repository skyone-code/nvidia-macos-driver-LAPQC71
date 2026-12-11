/* 最小 cuda_fp8.h：Turing(SM75) 没有 FP8 硬件，但 CUB/CCCL 的 util_type 会
 * 无条件 include 这个头（CUDA >= 11.8 分支）并实例化类型 trait。
 * 这里只提供类型定义与最基本的结构，所有 FP8 数值路径在 sm_75 上都不会被选取。 */
#ifndef NVK_PT_CUDA_FP8_H
#define NVK_PT_CUDA_FP8_H

#include <cuda_fp16.h>

typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
typedef unsigned int __nv_fp8x4_storage_t;

enum __nv_fp8_interpretation_t {
  __NV_E4M3 = 0,
  __NV_E5M2 = 1,
};

struct __nv_fp8_e4m3 {
  unsigned char __x;
  constexpr __nv_fp8_e4m3() : __x(0) {}
  constexpr __nv_fp8_e4m3(unsigned char v) : __x(v) {}
};

struct __nv_fp8_e5m2 {
  unsigned char __x;
  constexpr __nv_fp8_e5m2() : __x(0) {}
  constexpr __nv_fp8_e5m2(unsigned char v) : __x(v) {}
};

struct __nv_fp8x2_e4m3 {
  __nv_fp8_e4m3 x, y;
};
struct __nv_fp8x2_e5m2 {
  __nv_fp8_e5m2 x, y;
};
struct __nv_fp8x4_e4m3 {
  __nv_fp8_e4m3 x, y, z, w;
};
struct __nv_fp8x4_e5m2 {
  __nv_fp8_e5m2 x, y, z, w;
};

static __attribute__((host)) __attribute__((device, always_inline)) inline
__nv_bfloat16 __nv_fp8_e4m3_to_bfloat16(__nv_fp8_e4m3) {
  return __float2bfloat16(0.0f);
}

#endif
