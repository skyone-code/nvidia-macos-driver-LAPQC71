/* Minimal thrust::pair for the -nocudainc PyTorch device build.
 * ATen's Reduce.cuh uses thrust::pair as its accumulator type. */
#ifndef NVK_PT_THRUST_PAIR_H
#define NVK_PT_THRUST_PAIR_H

namespace thrust {

template <typename T1, typename T2>
struct pair {
  T1 first;
  T2 second;

  pair() = default;
  __attribute__((host)) __attribute__((device, always_inline)) pair(
      const T1& a, const T2& b)
      : first(a), second(b) {}
};

template <typename T1, typename T2>
__attribute__((host)) __attribute__((device, always_inline)) pair<T1, T2>
make_pair(const T1& a, const T2& b) {
  return pair<T1, T2>(a, b);
}

template <typename T1, typename T2>
__attribute__((host)) __attribute__((device, always_inline)) bool operator==(
    const pair<T1, T2>& a,
    const pair<T1, T2>& b) {
  return a.first == b.first && a.second == b.second;
}

template <typename T1, typename T2>
__attribute__((host)) __attribute__((device, always_inline)) bool operator!=(
    const pair<T1, T2>& a,
    const pair<T1, T2>& b) {
  return !(a == b);
}

} // namespace thrust

#endif
