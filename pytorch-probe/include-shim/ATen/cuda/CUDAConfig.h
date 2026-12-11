/* Stand-in for the CMake-configured ATen/cuda/CUDAConfig.h.in. Only the
 * feature macros ATen's headers test need to be present. */
#pragma once
#define AT_CUDA_ENABLED() 1
#define AT_CUDA_VERSION 12020
#define AT_CUDA_ARCH_LIST "7.5"
#define AT_ROCM_ENABLED() 0
