#ifndef NVK_CURAND_H
#define NVK_CURAND_H

/* Experimental cuRAND host API ABI subset. This is not a complete NVIDIA
 * cuRAND header or implementation. */
#include <stddef.h>
#include "cuda_runtime_api.h"
#include "library_types.h"

#if defined(_WIN32)
#define CURANDAPI __stdcall
#else
#define CURANDAPI
#endif

/* Version macros mirror the NVIDIA curand.h layout: 10.3.10 reports 10310. */
#define CURAND_VER_MAJOR 10
#define CURAND_VER_MINOR 3
#define CURAND_VER_PATCH 10
#define CURAND_VERSION                                              \
  (CURAND_VER_MAJOR * 1000 + CURAND_VER_MINOR * 100 + CURAND_VER_PATCH)

#ifdef __cplusplus
extern "C" {
#endif

typedef enum curandRngType {
  CURAND_RNG_TEST = 0,
  CURAND_RNG_PSEUDO_DEFAULT = 100,
  CURAND_RNG_PSEUDO_XORWOW = 101,
  CURAND_RNG_PSEUDO_MRG32K3A = 121,
  CURAND_RNG_PSEUDO_MTGP32 = 141,
  CURAND_RNG_PSEUDO_MT19937 = 142,
  CURAND_RNG_PSEUDO_PHILOX4_32_10 = 161,
  CURAND_RNG_QUASI_DEFAULT = 200,
  CURAND_RNG_QUASI_SOBOL32 = 201,
  CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 = 202,
  CURAND_RNG_QUASI_SOBOL64 = 203,
  CURAND_RNG_QUASI_SCRAMBLED_SOBOL64 = 204
} curandRngType_t;

typedef enum curandStatus {
  CURAND_STATUS_SUCCESS = 0,
  CURAND_STATUS_VERSION_MISMATCH = 100,
  CURAND_STATUS_NOT_INITIALIZED = 101,
  CURAND_STATUS_ALLOCATION_FAILED = 102,
  CURAND_STATUS_TYPE_ERROR = 103,
  CURAND_STATUS_OUT_OF_RANGE = 104,
  CURAND_STATUS_LENGTH_NOT_MULTIPLE = 105,
  CURAND_STATUS_DOUBLE_PRECISION_REQUIRED = 106,
  CURAND_STATUS_LAUNCH_FAILURE = 201,
  CURAND_STATUS_PREEXISTING_FAILURE = 202,
  CURAND_STATUS_INITIALIZATION_FAILED = 203,
  CURAND_STATUS_ARCH_MISMATCH = 204,
  CURAND_STATUS_INTERNAL_ERROR = 999
} curandStatus_t;

struct curandGenerator_st;
typedef struct curandGenerator_st *curandGenerator_t;

typedef enum curandOrdering {
  CURAND_ORDERING_PSEUDO_BEST = 100,
  CURAND_ORDERING_PSEUDO_DEFAULT = 101,
  CURAND_ORDERING_PSEUDO_SEEDED = 102,
  CURAND_ORDERING_PSEUDO_LEGACY = 103,
  CURAND_ORDERING_PSEUDO_DYNAMIC = 104,
  CURAND_ORDERING_QUASI_DEFAULT = 201
} curandOrdering_t;

typedef enum curandMethod {
  CURAND_CHOOSE_BEST = 0,
  CURAND_ITR = 1,
  CURAND_KNUTH = 2,
  CURAND_HITR = 3,
  CURAND_M1 = 4,
  CURAND_M2 = 5,
  CURAND_BINARY_SEARCH = 6,
  CURAND_DISCRETE_GAUSS = 7,
  CURAND_REJECTION = 8,
  CURAND_DEVICE_API = 9,
  CURAND_FAST_REJECTION = 10,
  CURAND_3RD = 11,
  CURAND_DEFINITION = 12,
  CURAND_POISSON = 13
} curandMethod_t;

struct curandDiscreteDistribution_st;
typedef struct curandDiscreteDistribution_st *curandDiscreteDistribution_t;

curandStatus_t CURANDAPI curandCreateGenerator(curandGenerator_t *generator,
                                               curandRngType_t rng_type);
curandStatus_t CURANDAPI curandDestroyGenerator(curandGenerator_t generator);
curandStatus_t CURANDAPI curandSetPseudoRandomGeneratorSeed(
    curandGenerator_t generator, unsigned long long seed);
/* This Philox subset measures offsets in 32-bit output-word slots. Calls
 * advance by the consumed slots; double-uniform consumes two per result and
 * normal/log-normal consumes one per result (with an even-length requirement).
 * The local deterministic sequence is not claimed to match NVIDIA cuRAND
 * bit-for-bit. */
curandStatus_t CURANDAPI curandSetGeneratorOffset(
    curandGenerator_t generator, unsigned long long offset);
curandStatus_t CURANDAPI curandSetStream(curandGenerator_t generator,
                                         cudaStream_t stream);
curandStatus_t CURANDAPI curandGenerate(curandGenerator_t generator,
                                        unsigned int *outputPtr, size_t num);
curandStatus_t CURANDAPI curandGenerateUniform(curandGenerator_t generator,
                                               float *outputPtr, size_t num);
curandStatus_t CURANDAPI curandGenerateUniformDouble(
    curandGenerator_t generator, double *outputPtr, size_t num);
curandStatus_t CURANDAPI curandGenerateNormal(curandGenerator_t generator,
                                              float *outputPtr, size_t n,
                                              float mean, float stddev);
curandStatus_t CURANDAPI curandGenerateNormalDouble(
    curandGenerator_t generator, double *outputPtr, size_t n, double mean,
    double stddev);
curandStatus_t CURANDAPI curandGenerateLogNormal(
    curandGenerator_t generator, float *outputPtr, size_t n, float mean,
    float stddev);
curandStatus_t CURANDAPI curandGenerateLogNormalDouble(
    curandGenerator_t generator, double *outputPtr, size_t n, double mean,
    double stddev);

/* Host generators run the same Philox stream on the CPU, so a CUDA context is
 * not required and the output pointer is host memory. The math functions are
 * evaluated with libm rather than the device approximations: the stream words
 * match the device generator exactly, while normal/lognormal values agree to
 * float rounding instead of bit-for-bit. */
curandStatus_t CURANDAPI curandCreateGeneratorHost(curandGenerator_t *generator,
                                                   curandRngType_t rng_type);

/* Discrete distributions sample on the CPU and hand the result to the
 * generator's target: host memory for a host generator, the device buffer
 * through the generator's stream otherwise. Poisson advances by two 32-bit
 * words per rejection-loop draw and binomial by however many draws the
 * chooser consumes, so the offset lands wherever the sampling finished rather
 * than on a fixed stride. */
curandStatus_t CURANDAPI curandCreatePoissonDistribution(
    double lambda, curandDiscreteDistribution_t *discrete_distribution);
curandStatus_t CURANDAPI curandDestroyDistribution(
    curandDiscreteDistribution_t discrete_distribution);
curandStatus_t CURANDAPI curandGeneratePoisson(curandGenerator_t generator,
                                               unsigned int *outputPtr,
                                               size_t n, double lambda);
curandStatus_t CURANDAPI curandGeneratePoissonMethod(
    curandGenerator_t generator, unsigned int *outputPtr, size_t n,
    double lambda, curandMethod_t method);
curandStatus_t CURANDAPI curandGenerateBinomial(curandGenerator_t generator,
                                                unsigned int *outputPtr,
                                                size_t num, unsigned int n,
                                                double p);
curandStatus_t CURANDAPI curandGenerateBinomialMethod(
    curandGenerator_t generator, unsigned int *outputPtr, size_t num,
    unsigned int n, double p, curandMethod_t method);

/* 64-bit output belongs to the quasi-random Sobol64 generators; the pseudorandom
 * Philox generator rejects it. */
curandStatus_t CURANDAPI curandGenerateLongLong(curandGenerator_t generator,
                                                unsigned long long *outputPtr,
                                                size_t num);

/* curandGenerateSeeds() draws a fresh 64-bit seed from the OS entropy source
 * and rewinds the offset, so the generator restarts at the top of a new
 * stream. curandSetGeneratorOrdering() accepts the pseudo-random orderings
 * only; the quasi-random ordering needs a Sobol generator. */
curandStatus_t CURANDAPI curandGenerateSeeds(curandGenerator_t generator);
curandStatus_t CURANDAPI curandSetGeneratorOrdering(
    curandGenerator_t generator, curandOrdering_t order);

curandStatus_t CURANDAPI curandGetVersion(int *version);
curandStatus_t CURANDAPI curandGetProperty(libraryPropertyType type,
                                           int *value);

/* Not implemented: the quasi-random family (Sobol32/64 direction vectors,
 * scramble constants, dimension selection) needs a Sobol generator. */

#ifdef __cplusplus
}
#endif

#endif
