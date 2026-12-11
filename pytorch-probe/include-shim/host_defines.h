/* Stand-in for CUDA's host_defines.h: the decoration keywords that nvcc's
 * headers define as macros. Without these, -nocudainc leaves
 * C10_LAUNCH_BOUNDS_1() expanding to an unknown token and the whole
 * declaration that follows becomes garbage. */
#ifndef NVK_PT_HOST_DEFINES_H
#define NVK_PT_HOST_DEFINES_H

#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __align__(n) __attribute__((aligned(n)))
#define __noinline__ __attribute__((noinline))
#define __device_builtin__
#define __cudart_builtin__
#define __device_builtin_texture_type__
#define __device_builtin_surface_type__
#define __grid_constant__
#define __cluster_dims__(...) __attribute__((cluster_dims(__VA_ARGS__)))
#define __nv_restrict__ __restrict__

#endif
