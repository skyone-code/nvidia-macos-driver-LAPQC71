/* Replaces CUDA's __clang_cuda_runtime_wrapper.h for a -nocudainc build of
 * PyTorch sources.
 *
 * Order:
 *   1. vector_types.h    - full CUDA vector surface (float4, dim3, make_*)
 *   2. builtin_vars.h    - threadIdx/blockIdx/warpSize, needed by intrinsics
 *   3. libdevice_declares + device_functions - __isnanf/__isinff/__finitef etc.
 *   4. __clang_cuda_math.h - global __device__ math overloads
 *   5. __clang_cuda_cmath.h - nvk-patched copy whose integral-argument
 *      templates are moved after the std using-block (stock clang order makes
 *      them resolve std::fma & friends before they are device-visible, which
 *      breaks under libc++).
 *   6. intrinsics.h      - __shfl_*_sync, __ldg, __match_*_sync
 */
#ifndef NVK_PT_CUDA_INJECT_H
#define NVK_PT_CUDA_INJECT_H

#include <cmath>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <cstdint>

#include <host_defines.h>
#include <vector_types.h>

/* CUDA driver types referenced by the intrinsics header. Redundant typedefs of
 * an identical type are legal, so this is safe even when cuda.h has them. */
typedef unsigned int cuuint32_t;
typedef unsigned long long cuuint64_t;

#include <__clang_cuda_builtin_vars.h>
#include <__clang_cuda_libdevice_declares.h>
#include <__clang_cuda_device_functions.h>
#include <__clang_cuda_math.h>
#include <nvk_math_extra.h>
#include <__clang_cuda_cmath.h>
#include <__clang_cuda_intrinsics.h>
#include <nvk_device_atomic.h>
#include <nvk_libdevice_shim.h>
#include <nvk_launch_shim.h>

/* 提前给出 __half / __nv_bfloat16：libcu++（CUB 依赖）在 cuda/std/__cmath
 * 里直接调用 ::hlog 等半精度函数，而这些类型不预先出现就会 "no matching
 * function"。真实 CUDA 里由 cuda_runtime.h 一并拉入，这里等价。 */
#include <cuda_fp16.h>
#include <cuda_bf16.h>

/* thrust::swap：ATen 的 LinearAlgebra.cu（LU 求逆的 pivot 交换）直接调用
 * thrust::swap，而它从不 include 任何 thrust 头——老版 thrust 的
 * thrust/complex.h 会顺带把 swap 带进来，CCCL 2.2 不会。这里显式引入
 * 官方 thrust/swap.h（内容极小，只依赖 detail/config）。 */
#include <thrust/swap.h>

#endif
