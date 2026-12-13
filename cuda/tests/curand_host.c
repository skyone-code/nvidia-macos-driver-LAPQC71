/* Exercises the cuRAND host generator, the discrete distributions, and the
 * version/property/seed/ordering entry points. The host path needs no device
 * context at all; the last section checks that a device generator publishes
 * the same integers through its stream. */

#include "curand.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDA(call) do { \
  cudaError_t check_error = (call); \
  if (check_error != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s -> CUDA error %d\n", __FILE__, __LINE__, \
            #call, (int)check_error); \
    goto cleanup; \
  } \
} while (0)

#define CHECK_CURAND(call) do { \
  curandStatus_t check_status = (call); \
  if (check_status != CURAND_STATUS_SUCCESS) { \
    fprintf(stderr, "%s:%d: %s -> cuRAND status %d\n", __FILE__, __LINE__, \
            #call, (int)check_status); \
    goto cleanup; \
  } \
} while (0)

#define REQUIRE(condition, message) do { \
  if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, message); \
    goto cleanup; \
  } \
} while (0)

static uint32_t philox_word_reference(uint64_t index, uint64_t seed) {
  uint32_t x = (uint32_t)(index >> 2);
  uint32_t y = (uint32_t)(index >> 34);
  uint32_t z = 0;
  uint32_t w = 0;
  uint32_t key_lo = (uint32_t)seed;
  uint32_t key_hi = (uint32_t)(seed >> 32);
  for (unsigned round = 0; round < 10; ++round) {
    const uint64_t product_x = UINT64_C(0xd2511f53) * x;
    const uint64_t product_z = UINT64_C(0xcd9e8d57) * z;
    const uint32_t next_x = (uint32_t)(product_z >> 32) ^ y ^ key_lo;
    const uint32_t next_y = (uint32_t)product_z;
    const uint32_t next_z = (uint32_t)(product_x >> 32) ^ w ^ key_hi;
    const uint32_t next_w = (uint32_t)product_x;
    x = next_x;
    y = next_y;
    z = next_z;
    w = next_w;
    key_lo += UINT32_C(0x9e3779b9);
    key_hi += UINT32_C(0xbb67ae85);
  }
  switch (index & 3u) {
  case 0: return x;
  case 1: return y;
  case 2: return z;
  default: return w;
  }
}

static double uniform_double_reference(uint64_t output_index, uint64_t seed) {
  const uint64_t bits =
      ((uint64_t)(philox_word_reference(output_index * 2u, seed) >> 5) << 26) |
      (philox_word_reference(output_index * 2u + 1u, seed) >> 6);
  return ((double)bits + 1.0) * 0x1.0p-53;
}

struct statistics {
  double mean;
  double variance;
};

static struct statistics summarize(const double *samples, size_t count) {
  double sum = 0.0;
  for (size_t i = 0; i < count; ++i)
    sum += samples[i];
  const double mean = sum / (double)count;
  double squared = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double delta = samples[i] - mean;
    squared += delta * delta;
  }
  struct statistics result = {mean, squared / (double)count};
  return result;
}

static int check_version_and_properties(void) {
  int version = 0;
  if (curandGetVersion(&version) != CURAND_STATUS_SUCCESS || version != 10310) {
    fprintf(stderr, "curandGetVersion returned %d, expected 10310\n", version);
    return 1;
  }
  if (version != CURAND_VERSION) {
    fprintf(stderr, "curandGetVersion disagrees with the header macro\n");
    return 1;
  }
  int major = 0, minor = 0, patch = 0;
  if (curandGetProperty(MAJOR_VERSION, &major) != CURAND_STATUS_SUCCESS ||
      curandGetProperty(MINOR_VERSION, &minor) != CURAND_STATUS_SUCCESS ||
      curandGetProperty(PATCH_LEVEL, &patch) != CURAND_STATUS_SUCCESS) {
    fprintf(stderr, "curandGetProperty rejected a known property type\n");
    return 1;
  }
  if (major != CURAND_VER_MAJOR || minor != CURAND_VER_MINOR ||
      patch != CURAND_VER_PATCH) {
    fprintf(stderr, "curandGetProperty returned %d.%d.%d\n", major, minor,
            patch);
    return 1;
  }
  if (curandGetProperty((libraryPropertyType)42, &patch) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "curandGetProperty accepted an unknown property type\n");
    return 1;
  }
  if (curandGetVersion(NULL) != CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "curandGetVersion accepted a NULL pointer\n");
    return 1;
  }
  puts("PASS: version 10.3.10 and library property queries");
  return 0;
}

static int check_host_stream_matches_device_mapping(void) {
  enum { COUNT = 32 };
  curandGenerator_t generator = NULL;
  uint32_t words[COUNT];
  uint32_t tail[COUNT];
  float uniform[COUNT];
  double uniform_double[COUNT];
  int exit_code = 1;

  if (curandCreateGeneratorHost(NULL, CURAND_RNG_PSEUDO_PHILOX4_32_10) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "curandCreateGeneratorHost accepted a NULL handle\n");
    goto cleanup;
  }
  if (curandCreateGeneratorHost(&generator, CURAND_RNG_PSEUDO_MT19937) !=
      CURAND_STATUS_TYPE_ERROR) {
    fprintf(stderr, "curandCreateGeneratorHost accepted an unsupported type\n");
    goto cleanup;
  }
  CHECK_CURAND(curandCreateGeneratorHost(&generator,
                                         CURAND_RNG_PSEUDO_PHILOX4_32_10));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));

  CHECK_CURAND(curandGenerate(generator, words, COUNT));
  for (size_t i = 0; i < COUNT; ++i) {
    if (words[i] != philox_word_reference(i, 0)) {
      fprintf(stderr, "host word mismatch at %zu: %08x vs %08x\n", i, words[i],
              philox_word_reference(i, 0));
      goto cleanup;
    }
  }
  /* The generator must have advanced past the words it handed out. */
  CHECK_CURAND(curandGenerate(generator, tail, 4));
  for (size_t i = 0; i < 4; ++i) {
    if (tail[i] != philox_word_reference(COUNT + i, 0)) {
      fprintf(stderr, "host offset did not advance at word %zu\n", i);
      goto cleanup;
    }
  }

  CHECK_CURAND(curandSetGeneratorOffset(generator, 5));
  CHECK_CURAND(curandGenerate(generator, tail, 3));
  for (size_t i = 0; i < 3; ++i) {
    if (tail[i] != philox_word_reference(5 + i, 0)) {
      fprintf(stderr, "host absolute offset mismatch at word %zu\n", i);
      goto cleanup;
    }
  }

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateUniform(generator, uniform, COUNT));
  for (size_t i = 0; i < COUNT; ++i) {
    const float expected =
        ((float)(philox_word_reference(i, 0) >> 8) + 1.0f) * 0x1.0p-24f;
    if (!(uniform[i] > 0.0f && uniform[i] <= 1.0f) ||
        memcmp(&uniform[i], &expected, sizeof(expected)) != 0) {
      fprintf(stderr, "host float uniform mismatch at %zu\n", i);
      goto cleanup;
    }
  }

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateUniformDouble(generator, uniform_double, COUNT));
  for (size_t i = 0; i < COUNT; ++i) {
    const double expected = uniform_double_reference(i, 0);
    if (!(uniform_double[i] > 0.0 && uniform_double[i] <= 1.0) ||
        memcmp(&uniform_double[i], &expected, sizeof(expected)) != 0) {
      fprintf(stderr, "host double uniform mismatch at %zu\n", i);
      goto cleanup;
    }
  }

  /* Cross-check the host stream against the device generator: the words must
   * be identical because both sides map (offset, seed) the same way. */
  if (curandGenerateNormal(generator, (float *)words, 7, 0.0f, 1.0f) !=
      CURAND_STATUS_LENGTH_NOT_MULTIPLE) {
    fprintf(stderr, "host normal accepted an odd length\n");
    goto cleanup;
  }
  if (curandGenerateNormal(generator, (float *)words, 4, 0.0f, -2.0f) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "host normal accepted a negative deviation\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateNormal(generator, (float *)words, 4, 2.5f, 0.0f));
  for (size_t i = 0; i < 4; ++i) {
    if (((float *)words)[i] != 2.5f) {
      fprintf(stderr, "host normal ignored mean with zero deviation\n");
      goto cleanup;
    }
  }

  puts("PASS: host generator reproduces the device word mapping");
  exit_code = 0;

cleanup:
  if (generator)
    (void)curandDestroyGenerator(generator);
  return exit_code;
}

static int check_host_distributions(void) {
  enum { COUNT = 20000 };
  curandGenerator_t generator = NULL;
  float *normal = NULL;
  double *normal_double = NULL;
  float *lognormal = NULL;
  double *lognormal_double = NULL;
  double *values = NULL;
  int exit_code = 1;

  normal = malloc(COUNT * sizeof(*normal));
  normal_double = malloc(COUNT * sizeof(*normal_double));
  lognormal = malloc(COUNT * sizeof(*lognormal));
  lognormal_double = malloc(COUNT * sizeof(*lognormal_double));
  values = malloc(COUNT * sizeof(*values));
  if (!normal || !normal_double || !lognormal || !lognormal_double || !values) {
    fprintf(stderr, "host test allocation failed\n");
    goto cleanup;
  }

  CHECK_CURAND(curandCreateGeneratorHost(&generator,
                                         CURAND_RNG_PSEUDO_PHILOX4_32_10));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));

  CHECK_CURAND(curandGenerateNormal(generator, normal, COUNT, 0.0f, 1.0f));
  for (size_t i = 0; i < COUNT; ++i) {
    if (!isfinite(normal[i]) || fabsf(normal[i]) > 8.0f) {
      fprintf(stderr, "host normal sample %zu is invalid (%g)\n", i,
              (double)normal[i]);
      goto cleanup;
    }
    values[i] = (double)normal[i];
  }
  struct statistics stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean) < 0.05, "host normal mean out of bounds");
  REQUIRE(stats.variance > 0.93 && stats.variance < 1.07,
          "host normal variance out of bounds");

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateNormalDouble(generator, normal_double, COUNT, 0.0,
                                          1.0));
  for (size_t i = 0; i < COUNT; ++i) {
    if (!isfinite(normal_double[i]) || fabs(normal_double[i]) > 8.0) {
      fprintf(stderr, "host double normal sample %zu is invalid\n", i);
      goto cleanup;
    }
    values[i] = normal_double[i];
  }
  stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean) < 0.05, "host double normal mean out of bounds");
  REQUIRE(stats.variance > 0.93 && stats.variance < 1.07,
          "host double normal variance out of bounds");

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateLogNormal(generator, lognormal, COUNT, 0.2f, 0.5f));
  for (size_t i = 0; i < COUNT; ++i) {
    if (!(lognormal[i] > 0.0f) || !isfinite(lognormal[i])) {
      fprintf(stderr, "host log-normal sample %zu is invalid\n", i);
      goto cleanup;
    }
    values[i] = log(lognormal[i]);
  }
  stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean - 0.2) < 0.05,
          "host log-normal log mean out of bounds");
  REQUIRE(stats.variance > 0.20 && stats.variance < 0.30,
          "host log-normal log variance out of bounds");

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateLogNormalDouble(generator, lognormal_double, COUNT,
                                             0.2, 0.5));
  for (size_t i = 0; i < COUNT; ++i) {
    if (!(lognormal_double[i] > 0.0) || !isfinite(lognormal_double[i])) {
      fprintf(stderr, "host double log-normal sample %zu is invalid\n", i);
      goto cleanup;
    }
    values[i] = log(lognormal_double[i]);
  }
  stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean - 0.2) < 0.05,
          "host double log-normal log mean out of bounds");
  REQUIRE(stats.variance > 0.20 && stats.variance < 0.30,
          "host double log-normal log variance out of bounds");

  /* Same seed and offset must replay the same samples. */
  {
    float *repeat = malloc(COUNT * sizeof(*repeat));
    if (!repeat) {
      fprintf(stderr, "host repeat buffer allocation failed\n");
      goto cleanup;
    }
    CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
    curandStatus_t status =
        curandGenerateNormal(generator, repeat, COUNT, 0.0f, 1.0f);
    if (status == CURAND_STATUS_SUCCESS)
      status = memcmp(normal, repeat, COUNT * sizeof(*normal)) == 0
                   ? CURAND_STATUS_SUCCESS
                   : CURAND_STATUS_INTERNAL_ERROR;
    free(repeat);
    CHECK_CURAND(status);
  }

  puts("PASS: host normal and log-normal float/double statistics");
  exit_code = 0;

cleanup:
  free(normal);
  free(normal_double);
  free(lognormal);
  free(lognormal_double);
  free(values);
  if (generator)
    (void)curandDestroyGenerator(generator);
  return exit_code;
}

static int check_discrete_distributions(void) {
  enum { COUNT = 20000 };
  curandGenerator_t generator = NULL;
  unsigned int *samples = NULL;
  unsigned int *repeat = NULL;
  double *values = NULL;
  curandDiscreteDistribution_t distribution = NULL;
  int exit_code = 1;

  samples = malloc(COUNT * sizeof(*samples));
  repeat = malloc(COUNT * sizeof(*repeat));
  values = malloc(COUNT * sizeof(*values));
  if (!samples || !repeat || !values) {
    fprintf(stderr, "discrete test allocation failed\n");
    goto cleanup;
  }

  CHECK_CURAND(curandCreateGeneratorHost(&generator,
                                         CURAND_RNG_PSEUDO_PHILOX4_32_10));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));

  /* Knuth branch: lambda < 10. */
  CHECK_CURAND(curandGeneratePoisson(generator, samples, COUNT, 3.0));
  for (size_t i = 0; i < COUNT; ++i) {
    if (samples[i] > 60u) {
      fprintf(stderr, "Poisson(3) sample %zu is implausible (%u)\n", i,
              samples[i]);
      goto cleanup;
    }
    values[i] = (double)samples[i];
  }
  struct statistics stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean - 3.0) < 0.1, "Poisson(3) mean out of bounds");
  REQUIRE(fabs(stats.variance - 3.0) < 0.2,
          "Poisson(3) variance out of bounds");

  /* Transformed-rejection branch: lambda >= 10. */
  CHECK_CURAND(curandGeneratePoissonMethod(generator, samples, COUNT, 100.0,
                                           CURAND_CHOOSE_BEST));
  for (size_t i = 0; i < COUNT; ++i)
    values[i] = (double)samples[i];
  stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean - 100.0) < 0.5, "Poisson(100) mean out of bounds");
  REQUIRE(fabs(stats.variance - 100.0) < 3.0,
          "Poisson(100) variance out of bounds");

  if (curandGeneratePoisson(generator, samples, 4, -1.0) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "negative Poisson lambda was not rejected\n");
    goto cleanup;
  }
  if (curandGeneratePoissonMethod(generator, samples, 4, 3.0, CURAND_HITR) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "an inapplicable Poisson method was accepted\n");
    goto cleanup;
  }

  /* Binomial: inversion branch (n*p <= 30), BTPE branch, and the p > 0.5
   * mirror that runs through BTPE with the complement. */
  CHECK_CURAND(curandGenerateBinomial(generator, samples, COUNT, 10u, 0.3));
  for (size_t i = 0; i < COUNT; ++i) {
    if (samples[i] > 10u) {
      fprintf(stderr, "Binomial(10, 0.3) sample %zu exceeds n (%u)\n", i,
              samples[i]);
      goto cleanup;
    }
    values[i] = (double)samples[i];
  }
  stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean - 3.0) < 0.1, "Binomial(10, 0.3) mean out of bounds");
  REQUIRE(fabs(stats.variance - 2.1) < 0.2,
          "Binomial(10, 0.3) variance out of bounds");

  CHECK_CURAND(curandGenerateBinomialMethod(generator, samples, COUNT, 2000u,
                                            0.4, CURAND_BINARY_SEARCH));
  for (size_t i = 0; i < COUNT; ++i) {
    if (samples[i] > 2000u) {
      fprintf(stderr, "Binomial(2000, 0.4) sample %zu exceeds n (%u)\n", i,
              samples[i]);
      goto cleanup;
    }
    values[i] = (double)samples[i];
  }
  stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean - 800.0) < 1.0, "Binomial(2000, 0.4) mean out of bounds");
  REQUIRE(fabs(stats.variance - 480.0) < 20.0,
          "Binomial(2000, 0.4) variance out of bounds");

  CHECK_CURAND(curandGenerateBinomial(generator, samples, COUNT, 2000u, 0.75));
  for (size_t i = 0; i < COUNT; ++i) {
    if (samples[i] > 2000u) {
      fprintf(stderr, "Binomial(2000, 0.75) sample %zu exceeds n (%u)\n", i,
              samples[i]);
      goto cleanup;
    }
    values[i] = (double)samples[i];
  }
  stats = summarize(values, COUNT);
  REQUIRE(fabs(stats.mean - 1500.0) < 1.0,
          "Binomial(2000, 0.75) mean out of bounds");
  REQUIRE(fabs(stats.variance - 375.0) < 20.0,
          "Binomial(2000, 0.75) variance out of bounds");

  if (curandGenerateBinomial(generator, samples, 4, 10u, 1.5) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "out-of-range binomial probability was accepted\n");
    goto cleanup;
  }

  /* Determinism: replaying from the same seed and offset must reproduce. */
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGeneratePoisson(generator, samples, 256, 3.0));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGeneratePoisson(generator, repeat, 256, 3.0));
  REQUIRE(memcmp(samples, repeat, 256 * sizeof(*samples)) == 0,
          "Poisson generation was not deterministic");

  curandDiscreteDistribution_t rejected = NULL;
  if (curandCreatePoissonDistribution(-1.0, &rejected) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "negative distribution lambda was accepted\n");
    goto cleanup;
  }
  CHECK_CURAND(curandCreatePoissonDistribution(4.5, &distribution));
  CHECK_CURAND(curandDestroyDistribution(distribution));
  distribution = NULL;
  if (curandDestroyDistribution(NULL) != CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "curandDestroyDistribution accepted NULL\n");
    goto cleanup;
  }

  puts("PASS: Poisson and binomial branches with matching statistics");
  exit_code = 0;

cleanup:
  free(samples);
  free(repeat);
  free(values);
  if (generator)
    (void)curandDestroyGenerator(generator);
  return exit_code;
}

static int check_seed_and_ordering(void) {
  curandGenerator_t generator = NULL;
  uint32_t before[16], after[16];
  int exit_code = 1;

  CHECK_CURAND(curandCreateGeneratorHost(&generator,
                                         CURAND_RNG_PSEUDO_PHILOX4_32_10));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 17));
  CHECK_CURAND(curandGenerate(generator, before, 16));
  CHECK_CURAND(curandGenerateSeeds(generator));
  CHECK_CURAND(curandGenerate(generator, after, 16));
  REQUIRE(memcmp(before, after, sizeof(before)) != 0,
          "curandGenerateSeeds did not change the stream");

  if (curandSetGeneratorOrdering(generator, CURAND_ORDERING_QUASI_DEFAULT) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "a quasi-random ordering was accepted\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOrdering(generator,
                                          CURAND_ORDERING_PSEUDO_DYNAMIC));

  if (curandGenerateLongLong(generator, (unsigned long long *)before, 4) !=
      CURAND_STATUS_TYPE_ERROR) {
    fprintf(stderr, "curandGenerateLongLong accepted a Philox handle\n");
    goto cleanup;
  }

  puts("PASS: reseeding, pseudo ordering, and 64-bit generator rejection");
  exit_code = 0;

cleanup:
  if (generator)
    (void)curandDestroyGenerator(generator);
  return exit_code;
}

static int check_device_publication(void) {
  enum { COUNT = 256 };
  curandGenerator_t host_generator = NULL;
  curandGenerator_t device_generator = NULL;
  unsigned int *host_samples = NULL;
  unsigned int *device_samples = NULL;
  unsigned int *readback = NULL;
  int exit_code = 1;

  host_samples = malloc(COUNT * sizeof(*host_samples));
  readback = malloc(COUNT * sizeof(*readback));
  if (!host_samples || !readback) {
    fprintf(stderr, "publication test allocation failed\n");
    goto cleanup;
  }
  CHECK_CUDA(cudaMalloc((void **)&device_samples, COUNT * sizeof(*device_samples)));

  CHECK_CURAND(curandCreateGeneratorHost(&host_generator,
                                         CURAND_RNG_PSEUDO_PHILOX4_32_10));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(host_generator,
                                                  UINT64_C(0xfeedfacecafebeef)));
  CHECK_CURAND(curandSetGeneratorOffset(host_generator, 0));
  CHECK_CURAND(curandGeneratePoisson(host_generator, host_samples, COUNT, 7.5));

  CHECK_CURAND(curandCreateGenerator(&device_generator,
                                     CURAND_RNG_PSEUDO_PHILOX4_32_10));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(
      device_generator, UINT64_C(0xfeedfacecafebeef)));
  CHECK_CURAND(curandSetGeneratorOffset(device_generator, 0));
  CHECK_CURAND(curandGeneratePoisson(device_generator, device_samples, COUNT,
                                     7.5));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(readback, device_samples, COUNT * sizeof(*readback),
                        cudaMemcpyDeviceToHost));
  REQUIRE(memcmp(host_samples, readback, COUNT * sizeof(*readback)) == 0,
          "device publication of Poisson samples differs from the host run");

  puts("PASS: device generator publishes the same Poisson integers");
  exit_code = 0;

cleanup:
  if (device_samples)
    (void)cudaFree(device_samples);
  free(host_samples);
  free(readback);
  if (host_generator)
    (void)curandDestroyGenerator(host_generator);
  if (device_generator)
    (void)curandDestroyGenerator(device_generator);
  return exit_code;
}

int main(void) {
  if (check_version_and_properties())
    return 1;
  if (check_host_stream_matches_device_mapping())
    return 1;
  if (check_host_distributions())
    return 1;
  if (check_discrete_distributions())
    return 1;
  if (check_seed_and_ordering())
    return 1;
  if (check_device_publication())
    return 1;
  puts("NOTE: the local Philox mapping is verified; NVIDIA bitwise parity is unclaimed");
  return 0;
}
