/* 最小 cooperative_groups.h（-nocudainc 路径）。
 *
 * 官方头会连带拉入 cuda_awbarrier_helpers.h / cuda_pipeline_helpers.h，
 * 进而要求 __isGlobal / __isShared / atomicAdd_block 等整套 crt 内建，
 * 与本次移植范围无关。CUB 实际只用这一小块：
 *   cooperative_groups::this_thread_block()
 *   cooperative_groups::memcpy_async(block, dst, src, bytes)
 *   cooperative_groups::wait(block)
 * 这里给出等价（同步）实现：memcpy_async 直接做一次块内拷贝，
 * wait 随之为空操作 —— 语义正确，只是退化为同步拷贝。 */
#ifndef NVK_PT_COOPERATIVE_GROUPS_H
#define NVK_PT_COOPERATIVE_GROUPS_H

namespace cooperative_groups {

class thread_block {
 public:
  __device__ __attribute__((always_inline)) inline void sync() const {
    __syncthreads();
  }
};

__device__ __attribute__((always_inline)) inline thread_block
this_thread_block() {
  return thread_block();
}

template <typename Dst, typename Src>
__device__ __attribute__((always_inline)) inline void memcpy_async(
    const thread_block&, Dst dst, Src src, unsigned long long bytes) {
  __builtin_memcpy(dst, src, (unsigned long)bytes);
}

__device__ __attribute__((always_inline)) inline void wait(
    const thread_block&) {}

}  // namespace cooperative_groups

#endif
