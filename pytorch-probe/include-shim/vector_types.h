/* Full CUDA vector_types.h surface, written for the -nocudainc path.
 * Declares the __VECTOR_TYPES_H__ guard so the project's own
 * cuda_runtime_api.h fallback (uint3/dim3 only) is skipped. */
#ifndef __VECTOR_TYPES_H__
#define __VECTOR_TYPES_H__

#define __NVK_HD __attribute__((device, always_inline))

struct __attribute__((aligned(1))) char1 { signed char x; };
struct __attribute__((aligned(2))) char2 { signed char x, y; };
struct __attribute__((aligned(1))) char3 { signed char x, y, z; };
struct __attribute__((aligned(4))) char4 { signed char x, y, z, w; };

struct __attribute__((aligned(1))) uchar1 { unsigned char x; };
struct __attribute__((aligned(2))) uchar2 { unsigned char x, y; };
struct __attribute__((aligned(1))) uchar3 { unsigned char x, y, z; };
struct __attribute__((aligned(4))) uchar4 { unsigned char x, y, z, w; };

struct __attribute__((aligned(2))) short1 { short x; };
struct __attribute__((aligned(4))) short2 { short x, y; };
struct __attribute__((aligned(2))) short3 { short x, y, z; };
struct __attribute__((aligned(8))) short4 { short x, y, z, w; };

struct __attribute__((aligned(2))) ushort1 { unsigned short x; };
struct __attribute__((aligned(4))) ushort2 { unsigned short x, y; };
struct __attribute__((aligned(2))) ushort3 { unsigned short x, y, z; };
struct __attribute__((aligned(8))) ushort4 { unsigned short x, y, z, w; };

struct __attribute__((aligned(4))) int1 { int x; };
struct __attribute__((aligned(8))) int2 { int x, y; };
struct __attribute__((aligned(4))) int3 { int x, y, z; };
struct __attribute__((aligned(16))) int4 { int x, y, z, w; };

struct __attribute__((aligned(4))) uint1 { unsigned int x; };
struct __attribute__((aligned(8))) uint2 { unsigned int x, y; };
struct __attribute__((aligned(4))) uint3 { unsigned int x, y, z; };
struct __attribute__((aligned(16))) uint4 { unsigned int x, y, z, w; };

struct __attribute__((aligned(8))) long1 { long x; };
struct __attribute__((aligned(16))) long2 { long x, y; };
struct __attribute__((aligned(8))) long3 { long x, y, z; };
struct __attribute__((aligned(16))) long4 { long x, y, z, w; };

struct __attribute__((aligned(8))) ulong1 { unsigned long x; };
struct __attribute__((aligned(16))) ulong2 { unsigned long x, y; };
struct __attribute__((aligned(8))) ulong3 { unsigned long x, y, z; };
struct __attribute__((aligned(16))) ulong4 { unsigned long x, y, z, w; };

struct __attribute__((aligned(8))) longlong1 { long long x; };
struct __attribute__((aligned(16))) longlong2 { long long x, y; };
struct __attribute__((aligned(8))) longlong3 { long long x, y, z; };
struct __attribute__((aligned(16))) longlong4 { long long x, y, z, w; };

struct __attribute__((aligned(8))) ulonglong1 { unsigned long long x; };
struct __attribute__((aligned(16))) ulonglong2 { unsigned long long x, y; };
struct __attribute__((aligned(8))) ulonglong3 { unsigned long long x, y, z; };
struct __attribute__((aligned(16))) ulonglong4 { unsigned long long x, y, z, w; };

struct __attribute__((aligned(4))) float1 { float x; };
struct __attribute__((aligned(8))) float2 { float x, y; };
struct __attribute__((aligned(4))) float3 { float x, y, z; };
struct __attribute__((aligned(16))) float4 { float x, y, z, w; };

struct __attribute__((aligned(8))) double1 { double x; };
struct __attribute__((aligned(16))) double2 { double x, y; };
struct __attribute__((aligned(8))) double3 { double x, y, z; };
struct __attribute__((aligned(16))) double4 { double x, y, z, w; };

struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
      : x(vx), y(vy), z(vz) {}
  constexpr dim3(uint3 value) : x(value.x), y(value.y), z(value.z) {}
  constexpr operator uint3() const { return uint3{x, y, z}; }
};

#define __NVK_MAKE1(T, S) \
  static __NVK_HD S make_##S(T x) { return S{x}; }
#define __NVK_MAKE2(T, S) \
  static __NVK_HD S make_##S(T x, T y) { return S{x, y}; }
#define __NVK_MAKE3(T, S) \
  static __NVK_HD S make_##S(T x, T y, T z) { return S{x, y, z}; }
#define __NVK_MAKE4(T, S) \
  static __NVK_HD S make_##S(T x, T y, T z, T w) { return S{x, y, z, w}; }

__NVK_MAKE1(signed char, char1) __NVK_MAKE2(signed char, char2)
__NVK_MAKE3(signed char, char3) __NVK_MAKE4(signed char, char4)
__NVK_MAKE1(unsigned char, uchar1) __NVK_MAKE2(unsigned char, uchar2)
__NVK_MAKE3(unsigned char, uchar3) __NVK_MAKE4(unsigned char, uchar4)
__NVK_MAKE1(short, short1) __NVK_MAKE2(short, short2)
__NVK_MAKE3(short, short3) __NVK_MAKE4(short, short4)
__NVK_MAKE1(unsigned short, ushort1) __NVK_MAKE2(unsigned short, ushort2)
__NVK_MAKE3(unsigned short, ushort3) __NVK_MAKE4(unsigned short, ushort4)
__NVK_MAKE1(int, int1) __NVK_MAKE2(int, int2) __NVK_MAKE3(int, int3)
__NVK_MAKE4(int, int4)
__NVK_MAKE1(unsigned int, uint1) __NVK_MAKE2(unsigned int, uint2)
__NVK_MAKE3(unsigned int, uint3) __NVK_MAKE4(unsigned int, uint4)
__NVK_MAKE1(long, long1) __NVK_MAKE2(long, long2) __NVK_MAKE3(long, long3)
__NVK_MAKE4(long, long4)
__NVK_MAKE1(unsigned long, ulong1) __NVK_MAKE2(unsigned long, ulong2)
__NVK_MAKE3(unsigned long, ulong3) __NVK_MAKE4(unsigned long, ulong4)
__NVK_MAKE1(long long, longlong1) __NVK_MAKE2(long long, longlong2)
__NVK_MAKE3(long long, longlong3) __NVK_MAKE4(long long, longlong4)
__NVK_MAKE1(unsigned long long, ulonglong1)
__NVK_MAKE2(unsigned long long, ulonglong2)
__NVK_MAKE3(unsigned long long, ulonglong3)
__NVK_MAKE4(unsigned long long, ulonglong4)
__NVK_MAKE1(float, float1) __NVK_MAKE2(float, float2) __NVK_MAKE3(float, float3)
__NVK_MAKE4(float, float4)
__NVK_MAKE1(double, double1) __NVK_MAKE2(double, double2)
__NVK_MAKE3(double, double3) __NVK_MAKE4(double, double4)

#undef __NVK_MAKE1
#undef __NVK_MAKE2
#undef __NVK_MAKE3
#undef __NVK_MAKE4

#endif /* __VECTOR_TYPES_H__ */
