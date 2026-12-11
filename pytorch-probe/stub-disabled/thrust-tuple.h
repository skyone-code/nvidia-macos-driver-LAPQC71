/* Minimal thrust::tuple for the -nocudainc PyTorch device build.
 * Provides exactly what ATen's MemoryAccess.cuh uses: thrust::tuple<...>,
 * thrust::tuple_element<I, tuple<...>>::type and thrust::get<I>(t). */
#ifndef NVK_PT_THRUST_TUPLE_H
#define NVK_PT_THRUST_TUPLE_H

#include <cstddef>

namespace thrust {

template <typename... Ts>
struct tuple;

template <>
struct tuple<> {};

template <typename T, typename... Ts>
struct tuple<T, Ts...> {
  T head;
  tuple<Ts...> tail;

  tuple() = default;
  __attribute__((host)) __attribute__((device, always_inline)) tuple(
      T h, Ts... rest)
      : head(h), tail(rest...) {}
};

template <typename Tuple>
struct tuple_size;

template <typename... Ts>
struct tuple_size<tuple<Ts...>> {
  static const int value = (int)sizeof...(Ts);
};

template <std::size_t I, typename Tuple>
struct tuple_element;

template <typename T, typename... Ts>
struct tuple_element<0, tuple<T, Ts...>> {
  using type = T;
};

template <std::size_t I, typename T, typename... Ts>
struct tuple_element<I, tuple<T, Ts...>> {
  using type = typename tuple_element<I - 1, tuple<Ts...>>::type;
};

template <std::size_t I>
struct get_impl {
  template <typename T, typename... Ts>
  static __attribute__((host)) __attribute__((device, always_inline)) T& call(
      tuple<T, Ts...>& t) {
    return get_impl<I - 1>::call(t.tail);
  }
  template <typename T, typename... Ts>
  static __attribute__((host)) __attribute__((device, always_inline))
      const T& call(const tuple<T, Ts...>& t) {
    return get_impl<I - 1>::call(t.tail);
  }
};

template <>
struct get_impl<0> {
  template <typename T, typename... Ts>
  static __attribute__((host)) __attribute__((device, always_inline)) T& call(
      tuple<T, Ts...>& t) {
    return t.head;
  }
  template <typename T, typename... Ts>
  static __attribute__((host)) __attribute__((device, always_inline))
      const T& call(const tuple<T, Ts...>& t) {
    return t.head;
  }
};

template <std::size_t I, typename... Ts>
__attribute__((host)) __attribute__((device, always_inline)) typename tuple_element<
    I, tuple<Ts...>>::type&
get(tuple<Ts...>& t) {
  return get_impl<I>::call(t);
}

template <std::size_t I, typename... Ts>
__attribute__((host)) __attribute__((device, always_inline))
    const typename tuple_element<I, tuple<Ts...>>::type&
    get(const tuple<Ts...>& t) {
  return get_impl<I>::call(t);
}

template <typename... Ts>
__attribute__((host)) __attribute__((device, always_inline)) tuple<Ts...>
make_tuple(Ts... args) {
  return tuple<Ts...>(args...);
}

} // namespace thrust

#endif
