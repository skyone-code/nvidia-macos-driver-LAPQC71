/* Kernel-launch symbols clang emits for a `<<< >>>` in host code.
 * clang already declares cudaConfigureCall / cudaSetupArgument / cudaLaunch
 * itself in CUDA mode, so this only exists to pull <cuda_runtime.h> in early
 * (dim3, cudaStream_t) and must NOT redeclare them: doing so trips
 * "redefinition of default argument". */
#ifndef NVK_PT_LAUNCH_SHIM_H
#define NVK_PT_LAUNCH_SHIM_H

#include <cuda_runtime.h>

#endif
