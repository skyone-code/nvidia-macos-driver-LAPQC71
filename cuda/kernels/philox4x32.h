#ifndef NVK_CUDA_PHILOX4X32_H
#define NVK_CUDA_PHILOX4X32_H

#include <stdint.h>

/* The same word function runs on the device (CUDA compilation) and on the host
 * (the cuRAND host-generator path), so the generator state stays identical
 * whichever side consumes it. */
#if defined(__CUDA_ARCH__)
#define NVK_PHILOX_INLINE static __attribute__((device, always_inline)) inline
#else
#define NVK_PHILOX_INLINE static inline
#endif

struct nvk_philox_words {
  uint32_t x, y, z, w;
};

/* Random123 Philox4x32-10. Callers define their own mapping from tensor
   coordinates to the counter and subsequence. */
NVK_PHILOX_INLINE struct nvk_philox_words
nvk_philox4x32(uint64_t counter, uint64_t subsequence, uint64_t seed) {
  /* Written with plain member assignments so the header compiles as C
   * (curand_api.c) as well as C++ (the kernel). */
  struct nvk_philox_words result;
  result.x = (uint32_t)counter;
  result.y = (uint32_t)(counter >> 32);
  result.z = (uint32_t)subsequence;
  result.w = (uint32_t)(subsequence >> 32);
  uint32_t key_lo = (uint32_t)seed, key_hi = (uint32_t)(seed >> 32);
  for (unsigned round = 0; round < 10; ++round) {
    const uint64_t product_x = UINT64_C(0xd2511f53) * result.x;
    const uint64_t product_z = UINT64_C(0xcd9e8d57) * result.z;
    const uint32_t next_x =
        (uint32_t)(product_z >> 32) ^ result.y ^ key_lo;
    const uint32_t next_y = (uint32_t)product_z;
    const uint32_t next_z =
        (uint32_t)(product_x >> 32) ^ result.w ^ key_hi;
    const uint32_t next_w = (uint32_t)product_x;
    result.x = next_x;
    result.y = next_y;
    result.z = next_z;
    result.w = next_w;
    key_lo += UINT32_C(0x9e3779b9);
    key_hi += UINT32_C(0xbb67ae85);
  }
  return result;
}

#undef NVK_PHILOX_INLINE

#endif
