/* Empty stand-in for CUDA's crt/sm_70_rt.hpp, which we do not ship.
 * clang already defines the 32-bit __shfl_sync family itself a few lines
 * earlier; CUDA's file only adds the 64-bit overloads. Anything that needs
 * those will fail loudly instead of silently doing the wrong thing. */
#ifndef NVK_PT_SM_70_RT_HPP
#define NVK_PT_SM_70_RT_HPP
#endif
