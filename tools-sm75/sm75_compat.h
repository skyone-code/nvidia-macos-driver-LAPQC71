/* Compatibility shims for building Hackintosh-cuda device code on Turing
 * without the official CUDA header set (the small-header clang path used by
 * the repository's rebuilt kernels). */
#ifndef NVK_SM75_COMPAT_H
#define NVK_SM75_COMPAT_H

/* NullMoth's 0001 patch switches the batched GEMM to __nvvm_barrier_sync(0),
 * a libdevice/header intrinsic that the -nocudainc path does not provide.
 * Barrier 0 is exactly what bar.sync 0 / __syncthreads() is. */
#ifndef __nvvm_barrier_sync
#define __nvvm_barrier_sync(id) asm volatile("bar.sync 0;" ::: "memory")
#endif

#endif
