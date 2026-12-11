/* Minimal thrust::complex<T> for the -nocudainc PyTorch device build.
 *
 * c10/util/complex.h and c10/util/complex_math.h reference this exact surface:
 * complex<T>, abs, polar, proj, exp, log, log10, sqrt, pow, sin, cos, tan,
 * sinh, cosh, tanh, asin, acos, atan, asinh, acosh, atanh.
 * The implementations are the standard real-arithmetic identities, built on the
 * __device__ math overloads that nvk_cuda_inject.h installs. This is NOT a full
 * Thrust; anything outside this surface fails to compile rather than silently
 * diverging. */
#ifndef NVK_PT_THRUST_COMPLEX_H
#define NVK_PT_THRUST_COMPLEX_H

#define __NVK_THRUST_HD __attribute__((device, always_inline))

namespace thrust {

template <typename T>
struct complex {
  T x;
  T y;

  __NVK_THRUST_HD complex(T re = T(0), T im = T(0)) : x(re), y(im) {}

  template <typename U>
  __NVK_THRUST_HD complex(const complex<U>& other)
      : x(static_cast<T>(other.x)), y(static_cast<T>(other.y)) {}

  __NVK_THRUST_HD T real() const {
    return x;
  }
  __NVK_THRUST_HD T imag() const {
    return y;
  }
};

template <typename T>
__NVK_THRUST_HD complex<T> make_complex(T re, T im) {
  return complex<T>(re, im);
}

template <typename T>
__NVK_THRUST_HD complex<T> operator+(const complex<T>& a, const complex<T>& b) {
  return complex<T>(a.x + b.x, a.y + b.y);
}
template <typename T>
__NVK_THRUST_HD complex<T> operator-(const complex<T>& a, const complex<T>& b) {
  return complex<T>(a.x - b.x, a.y - b.y);
}
template <typename T>
__NVK_THRUST_HD complex<T> operator-(const complex<T>& a) {
  return complex<T>(-a.x, -a.y);
}
template <typename T>
__NVK_THRUST_HD complex<T> operator*(const complex<T>& a, const complex<T>& b) {
  return complex<T>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
template <typename T>
__NVK_THRUST_HD complex<T> operator*(const complex<T>& a, const T& s) {
  return complex<T>(a.x * s, a.y * s);
}
template <typename T>
__NVK_THRUST_HD complex<T> operator*(const T& s, const complex<T>& a) {
  return complex<T>(a.x * s, a.y * s);
}
template <typename T>
__NVK_THRUST_HD complex<T> operator/(const complex<T>& a, const complex<T>& b) {
  const T d = b.x * b.x + b.y * b.y;
  return complex<T>((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d);
}
template <typename T>
__NVK_THRUST_HD complex<T> operator/(const complex<T>& a, const T& s) {
  return complex<T>(a.x / s, a.y / s);
}
template <typename T>
__NVK_THRUST_HD bool operator==(const complex<T>& a, const complex<T>& b) {
  return a.x == b.x && a.y == b.y;
}
template <typename T>
__NVK_THRUST_HD bool operator!=(const complex<T>& a, const complex<T>& b) {
  return !(a == b);
}

template <typename T>
__NVK_THRUST_HD T abs(const complex<T>& z) {
  return ::sqrt(z.x * z.x + z.y * z.y);
}
template <typename T>
__NVK_THRUST_HD T arg(const complex<T>& z) {
  return ::atan2(z.y, z.x);
}
template <typename T>
__NVK_THRUST_HD T norm(const complex<T>& z) {
  return z.x * z.x + z.y * z.y;
}
template <typename T>
__NVK_THRUST_HD complex<T> conj(const complex<T>& z) {
  return complex<T>(z.x, -z.y);
}
template <typename T>
__NVK_THRUST_HD complex<T> polar(const T& r, const T& theta = T(0)) {
  return complex<T>(r * ::cos(theta), r * ::sin(theta));
}
template <typename T>
__NVK_THRUST_HD complex<T> proj(const complex<T>& z) {
  return z;
}

template <typename T>
__NVK_THRUST_HD complex<T> exp(const complex<T>& z) {
  const T mag = ::exp(z.x);
  return complex<T>(mag * ::cos(z.y), mag * ::sin(z.y));
}
template <typename T>
__NVK_THRUST_HD complex<T> log(const complex<T>& z) {
  return complex<T>(::log(abs(z)), ::atan2(z.y, z.x));
}
template <typename T>
__NVK_THRUST_HD complex<T> log10(const complex<T>& z) {
  return log(z) / complex<T>(::log(T(10)), T(0));
}
template <typename T>
__NVK_THRUST_HD complex<T> sqrt(const complex<T>& z) {
  const T r = ::sqrt(abs(z));
  const T t = ::atan2(z.y, z.x) * T(0.5);
  return complex<T>(r * ::cos(t), r * ::sin(t));
}
template <typename T>
__NVK_THRUST_HD complex<T> pow(const complex<T>& z, const complex<T>& w) {
  return exp(w * log(z));
}
template <typename T>
__NVK_THRUST_HD complex<T> pow(const complex<T>& z, const T& s) {
  return exp(log(z) * s);
}
template <typename T>
__NVK_THRUST_HD complex<T> pow(const T& s, const complex<T>& z) {
  return exp(log(complex<T>(s, T(0))) * z);
}

template <typename T>
__NVK_THRUST_HD complex<T> sin(const complex<T>& z) {
  return complex<T>(::sin(z.x) * ::cosh(z.y), ::cos(z.x) * ::sinh(z.y));
}
template <typename T>
__NVK_THRUST_HD complex<T> cos(const complex<T>& z) {
  return complex<T>(::cos(z.x) * ::cosh(z.y), -::sin(z.x) * ::sinh(z.y));
}
template <typename T>
__NVK_THRUST_HD complex<T> tan(const complex<T>& z) {
  return sin(z) / cos(z);
}
template <typename T>
__NVK_THRUST_HD complex<T> sinh(const complex<T>& z) {
  return complex<T>(::sinh(z.x) * ::cos(z.y), ::cosh(z.x) * ::sin(z.y));
}
template <typename T>
__NVK_THRUST_HD complex<T> cosh(const complex<T>& z) {
  return complex<T>(::cosh(z.x) * ::cos(z.y), ::sinh(z.x) * ::sin(z.y));
}
template <typename T>
__NVK_THRUST_HD complex<T> tanh(const complex<T>& z) {
  return sinh(z) / cosh(z);
}

/* Inverse functions, via the principal-branch logarithm identities. */
template <typename T>
__NVK_THRUST_HD complex<T> asin(const complex<T>& z) {
  const complex<T> i(T(0), T(1));
  const complex<T> one(T(1), T(0));
  return -i * log(i * z + sqrt(one - z * z));
}
template <typename T>
__NVK_THRUST_HD complex<T> acos(const complex<T>& z) {
  const complex<T> i(T(0), T(1));
  const complex<T> one(T(1), T(0));
  return -i * log(z + i * sqrt(one - z * z));
}
template <typename T>
__NVK_THRUST_HD complex<T> atan(const complex<T>& z) {
  const complex<T> i(T(0), T(1));
  const complex<T> one(T(1), T(0));
  return (i * T(0.5)) * log((one + i * z) / (one - i * z));
}
template <typename T>
__NVK_THRUST_HD complex<T> asinh(const complex<T>& z) {
  const complex<T> one(T(1), T(0));
  return log(z + sqrt(z * z + one));
}
template <typename T>
__NVK_THRUST_HD complex<T> acosh(const complex<T>& z) {
  const complex<T> one(T(1), T(0));
  return log(z + sqrt(z + one) * sqrt(z - one));
}
template <typename T>
__NVK_THRUST_HD complex<T> atanh(const complex<T>& z) {
  const complex<T> one(T(1), T(0));
  return log((one + z) / (one - z)) * T(0.5);
}

} // namespace thrust

#undef __NVK_THRUST_HD

#endif
