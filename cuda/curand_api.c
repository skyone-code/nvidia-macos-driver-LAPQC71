#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cubin_elf.h"   /* NVK_CUDA_BUNDLED_SM_STRING：内核文件名按构建 SM 选择 */
#include "include/curand.h"
#include "../kernels/philox4x32.h"
#include "kernels/curand/curand_philox_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <stdlib.h>   /* arc4random_buf */
#endif

#define CURAND_HANDLE_MAGIC UINT64_C(0x4e564b435552414e)
#define CURAND_KERNEL_ENV "NVK_CURAND_CUBIN"
#define CURAND_KERNEL_NAME "nvk_curand_philox_generate"

struct curandGenerator_st {
  uint64_t magic;
  curandRngType_t type;
  bool host;
  curandOrdering_t ordering;
  CUcontext context;
  unsigned long long context_id;
  unsigned long long seed;
  unsigned long long offset;
  cudaStream_t stream;
  CUmodule module;
  CUfunction function;
  struct curandGenerator_st *next;
};

struct curandDiscreteDistribution_st {
  double lambda;
};

static pthread_mutex_t g_generator_mutex = PTHREAD_MUTEX_INITIALIZER;
static curandGenerator_t g_generators;

static curandStatus_t map_runtime_error(cudaError_t error) {
  switch (error) {
  case cudaSuccess:
    return CURAND_STATUS_SUCCESS;
  case cudaErrorMemoryAllocation:
    return CURAND_STATUS_ALLOCATION_FAILED;
  case cudaErrorInvalidValue:
  case cudaErrorInvalidDevicePointer:
  case cudaErrorInvalidResourceHandle:
    return CURAND_STATUS_OUT_OF_RANGE;
  case cudaErrorNoDevice:
  case cudaErrorInvalidDevice:
  case cudaErrorDeviceUninitialized:
  case cudaErrorInitializationError:
    return CURAND_STATUS_INITIALIZATION_FAILED;
  default:
    return CURAND_STATUS_INTERNAL_ERROR;
  }
}

static curandStatus_t map_driver_error(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS:
    return CURAND_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CURAND_STATUS_ALLOCATION_FAILED;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CURAND_STATUS_OUT_OF_RANGE;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_NO_DEVICE:
  case CUDA_ERROR_INVALID_DEVICE:
    return CURAND_STATUS_INITIALIZATION_FAILED;
  case CUDA_ERROR_NO_BINARY_FOR_GPU:
  case CUDA_ERROR_NOT_SUPPORTED:
    return CURAND_STATUS_ARCH_MISMATCH;
  default:
    return CURAND_STATUS_INTERNAL_ERROR;
  }
}

static curandGenerator_t find_generator(curandGenerator_t candidate) {
  for (curandGenerator_t generator = g_generators; generator;
       generator = generator->next) {
    if (generator == candidate && generator->magic == CURAND_HANDLE_MAGIC)
      return generator;
  }
  return NULL;
}

static curandStatus_t validate_current_context(curandGenerator_t generator) {
  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (!current || current != generator->context)
    return CURAND_STATUS_NOT_INITIALIZED;

  unsigned long long context_id = 0;
  result = cuCtxGetId(current, &context_id);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  return context_id == generator->context_id ? CURAND_STATUS_SUCCESS
                                              : CURAND_STATUS_NOT_INITIALIZED;
}

static curandStatus_t validate_generator(curandGenerator_t generator) {
  /* Host generators carry no context: they exist precisely so callers can draw
   * samples without a live device context. */
  return generator->host ? CURAND_STATUS_SUCCESS
                         : validate_current_context(generator);
}

static bool find_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/curand/curand_philox.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../cuda/kernels/curand/curand_philox.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "kernels/curand/curand_philox.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../share/nvk-cuda/kernels/curand/curand_philox.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"};
  const char *override = getenv(CURAND_KERNEL_ENV);
  if (override && *override) {
    if (strlen(override) >= capacity || access(override, R_OK) != 0)
      return false;
    return snprintf(path, capacity, "%s", override) > 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)curandCreateGenerator, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s", library_path,
                          candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static curandStatus_t ensure_kernel(curandGenerator_t generator) {
  if (generator->function)
    return CURAND_STATUS_SUCCESS;

  char path[PATH_MAX];
  if (!find_kernel_path(path, sizeof(path)))
    return CURAND_STATUS_INITIALIZATION_FAILED;

  CUmodule module = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  CUfunction function = NULL;
  result = cuModuleGetFunction(&function, module, CURAND_KERNEL_NAME);
  uint32_t parameter_count = 0;
  if (result == CUDA_SUCCESS)
    result = nvkCuFunctionGetParameterCount(function, &parameter_count);
  size_t parameter_offset = 0, parameter_bytes = 0;
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_bytes);
  if (result != CUDA_SUCCESS || parameter_count != 1 || parameter_offset != 0 ||
      parameter_bytes != sizeof(nvk_curand_philox_params)) {
    (void)cuModuleUnload(module);
    return result == CUDA_SUCCESS ? CURAND_STATUS_INTERNAL_ERROR
                                  : map_driver_error(result);
  }

  generator->module = module;
  generator->function = function;
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandCreateGenerator(curandGenerator_t *generator,
                                               curandRngType_t rng_type) {
  if (!generator)
    return CURAND_STATUS_OUT_OF_RANGE;
  *generator = NULL;
  if (rng_type != CURAND_RNG_PSEUDO_PHILOX4_32_10)
    return CURAND_STATUS_TYPE_ERROR;

  int device = 0;
  cudaError_t runtime_result = cudaGetDevice(&device);
  if (runtime_result != cudaSuccess)
    return map_runtime_error(runtime_result);
  (void)device;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (!context)
    return CURAND_STATUS_INITIALIZATION_FAILED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  curandGenerator_t created = calloc(1, sizeof(*created));
  if (!created)
    return CURAND_STATUS_ALLOCATION_FAILED;
  created->magic = CURAND_HANDLE_MAGIC;
  created->type = rng_type;
  created->host = false;
  created->ordering = CURAND_ORDERING_PSEUDO_DEFAULT;
  created->context = context;
  created->context_id = context_id;
  created->seed = 0;
  created->offset = 0;

  pthread_mutex_lock(&g_generator_mutex);
  created->next = g_generators;
  g_generators = created;
  pthread_mutex_unlock(&g_generator_mutex);
  *generator = created;
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandCreateGeneratorHost(
    curandGenerator_t *generator, curandRngType_t rng_type) {
  if (!generator)
    return CURAND_STATUS_OUT_OF_RANGE;
  *generator = NULL;
  if (rng_type != CURAND_RNG_PSEUDO_PHILOX4_32_10)
    return CURAND_STATUS_TYPE_ERROR;

  curandGenerator_t created = calloc(1, sizeof(*created));
  if (!created)
    return CURAND_STATUS_ALLOCATION_FAILED;
  created->magic = CURAND_HANDLE_MAGIC;
  created->type = rng_type;
  created->host = true;
  created->ordering = CURAND_ORDERING_PSEUDO_DEFAULT;
  created->context = NULL;
  created->context_id = 0;
  created->seed = 0;
  created->offset = 0;
  created->stream = NULL;

  pthread_mutex_lock(&g_generator_mutex);
  created->next = g_generators;
  g_generators = created;
  pthread_mutex_unlock(&g_generator_mutex);
  *generator = created;
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandDestroyGenerator(curandGenerator_t candidate) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  if (!generator) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_NOT_INITIALIZED;
  }
  curandStatus_t status = validate_generator(generator);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }
  if (generator->module) {
    CUresult result = cuModuleUnload(generator->module);
    if (result != CUDA_SUCCESS) {
      pthread_mutex_unlock(&g_generator_mutex);
      return map_driver_error(result);
    }
  }
  curandGenerator_t *link = &g_generators;
  while (*link && *link != generator)
    link = &(*link)->next;
  *link = generator->next;
  generator->magic = 0;
  free(generator);
  pthread_mutex_unlock(&g_generator_mutex);
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandSetPseudoRandomGeneratorSeed(
    curandGenerator_t candidate, unsigned long long seed) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_generator(generator)
                                   : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS) {
    if (generator->type != CURAND_RNG_PSEUDO_PHILOX4_32_10)
      status = CURAND_STATUS_TYPE_ERROR;
    else
      generator->seed = seed;
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandSetGeneratorOffset(
    curandGenerator_t candidate, unsigned long long offset) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_generator(generator)
                                   : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS)
    generator->offset = offset;
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandSetStream(curandGenerator_t candidate,
                                         cudaStream_t stream) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_generator(generator)
                                   : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS) {
    if (generator->host) {
      /* A host generator never launches work, so the stream is only recorded:
       * the discrete samplers use it to publish into device memory. */
      generator->stream = stream;
    } else {
      CUcontext stream_context = NULL;
      CUresult result = cuStreamGetCtx((CUstream)stream, &stream_context);
      if (result != CUDA_SUCCESS)
        status = map_driver_error(result);
      else if (stream_context != generator->context)
        status = CURAND_STATUS_OUT_OF_RANGE;
      else
        generator->stream = stream;
    }
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

/* Host-side sampling.
 *
 * The CPU path reproduces the device stream word for word: the same Philox
 * counter mapping turns (offset, seed) into the same 32-bit words, so a host
 * generator and a device generator started from the same seed emit the same
 * values. Only the transcendental functions differ - the device uses
 * lg2/sqrt/ex2 approximations while this path uses libm, so normal and
 * log-normal results agree to float rounding instead of bit-for-bit. */

static uint32_t host_output_word(uint64_t output_word, uint64_t seed) {
  const struct nvk_philox_words words =
      nvk_philox4x32(output_word >> 2, 0, seed);
  switch (output_word & 3u) {
  case 0:
    return words.x;
  case 1:
    return words.y;
  case 2:
    return words.z;
  default:
    return words.w;
  }
}

/* Streaming cursor over the 32-bit output words of one generator. */
struct host_stream {
  uint64_t seed;
  uint64_t cursor;
};

/* Uniform in (0, 1] with 53 significant bits, consuming two words - the same
 * draw the device takes for uniform doubles. */
static double host_uniform(struct host_stream *stream) {
  const uint32_t high = host_output_word(stream->cursor++, stream->seed);
  const uint32_t low = host_output_word(stream->cursor++, stream->seed);
  const uint64_t bits = ((uint64_t)(high >> 5) << 26) | (low >> 6);
  return ((double)bits + 1.0) * 0x1.0p-53;
}

static float host_normal_f32(uint64_t pair_index, uint64_t seed,
                             uint32_t component) {
  float x = 0.0f, y = 0.0f, radius_squared = 0.0f;
  unsigned attempt = 0;
  for (; attempt < 256; ++attempt) {
    const struct nvk_philox_words words =
        nvk_philox4x32(attempt, pair_index, seed);
    x = 2.0f * (((float)(words.x >> 8) + 0.5f) * 0x1.0p-24f) - 1.0f;
    y = 2.0f * (((float)(words.y >> 8) + 0.5f) * 0x1.0p-24f) - 1.0f;
    radius_squared = x * x + y * y;
    if (radius_squared > 0.0f && radius_squared < 1.0f)
      break;
  }
  if (attempt == 256) {
    x = 0.5f;
    y = 0.25f;
    radius_squared = x * x + y * y;
  }
  const float scale = sqrtf(-2.0f * logf(radius_squared) / radius_squared);
  return (component == 0u ? x : y) * scale;
}

static double host_normal_f64(uint64_t pair_index, uint64_t seed,
                              uint32_t component) {
  double x = 0.0, y = 0.0, radius_squared = 0.0;
  unsigned attempt = 0;
  for (; attempt < 256; ++attempt) {
    const struct nvk_philox_words words =
        nvk_philox4x32(attempt, pair_index, seed);
    const uint64_t high_xy =
        ((uint64_t)(words.x >> 5) << 26) | (words.y >> 6);
    const uint64_t high_zw =
        ((uint64_t)(words.z >> 5) << 26) | (words.w >> 6);
    x = 2.0 * (((double)high_xy + 0.5) * 0x1.0p-53) - 1.0;
    y = 2.0 * (((double)high_zw + 0.5) * 0x1.0p-53) - 1.0;
    radius_squared = x * x + y * y;
    if (radius_squared > 0.0 && radius_squared < 1.0)
      break;
  }
  if (attempt == 256) {
    x = 0.5;
    y = 0.25;
    radius_squared = x * x + y * y;
  }
  const double scale = sqrt(-2.0 * log(radius_squared) / radius_squared);
  return (component == 0u ? x : y) * scale;
}

static curandStatus_t validate_output_span(const void *output, size_t bytes) {
  if (!output || bytes == 0)
    return CURAND_STATUS_OUT_OF_RANGE;
  const CUdeviceptr pointer = (CUdeviceptr)(uintptr_t)output;
  CUdeviceptr base = 0;
  size_t allocation_bytes = 0;
  CUresult result = cuMemGetAddressRange_v2(&base, &allocation_bytes, pointer);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (pointer < base || (size_t)(pointer - base) > allocation_bytes ||
      bytes > allocation_bytes - (size_t)(pointer - base))
    return CURAND_STATUS_OUT_OF_RANGE;
  return CURAND_STATUS_SUCCESS;
}

/* Host counterpart of the device kernel: same word mapping, libm maths. */
static curandStatus_t generate_host(curandGenerator_t generator, void *output,
                                    size_t num, uint32_t mode,
                                    uint32_t words_per_output, double mean,
                                    double stddev) {
  const uint64_t base = generator->offset;
  const uint64_t seed = generator->seed;

  switch (mode) {
  case NVK_CURAND_PHILOX_MODE_U32:
    for (size_t index = 0; index < num; ++index)
      ((uint32_t *)output)[index] = host_output_word(base + index, seed);
    break;
  case NVK_CURAND_PHILOX_MODE_UNIFORM_F32:
    for (size_t index = 0; index < num; ++index) {
      const uint32_t value = host_output_word(base + index, seed);
      ((float *)output)[index] = ((float)(value >> 8) + 1.0f) * 0x1.0p-24f;
    }
    break;
  case NVK_CURAND_PHILOX_MODE_UNIFORM_F64:
    for (size_t index = 0; index < num; ++index) {
      const uint64_t output_word = base + (uint64_t)index * 2u;
      const uint32_t high = host_output_word(output_word, seed);
      const uint32_t low = host_output_word(output_word + 1u, seed);
      const uint64_t bits = ((uint64_t)(high >> 5) << 26) | (low >> 6);
      ((double *)output)[index] = ((double)bits + 1.0) * 0x1.0p-53;
    }
    break;
  case NVK_CURAND_PHILOX_MODE_NORMAL_F32:
  case NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32:
  case NVK_CURAND_PHILOX_MODE_NORMAL_F64:
  case NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64: {
    const bool wide = mode == NVK_CURAND_PHILOX_MODE_NORMAL_F64 ||
                      mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64;
    const bool logarithmic = mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32 ||
                             mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64;
    for (size_t index = 0; index < num; ++index) {
      const uint64_t output_word = base + index;
      const uint64_t pair_index = output_word >> 1;
      const uint32_t component = (uint32_t)(output_word & 1u);
      if (wide) {
        const double z = host_normal_f64(pair_index, seed, component);
        double value = mean + stddev * z;
        if (logarithmic)
          value = exp(value);
        ((double *)output)[index] = value;
      } else {
        const float z = host_normal_f32(pair_index, seed, component);
        float value = (float)mean + (float)stddev * z;
        if (logarithmic)
          value = expf(value);
        ((float *)output)[index] = value;
      }
    }
    break;
  }
  default:
    return CURAND_STATUS_OUT_OF_RANGE;
  }

  generator->offset += (unsigned long long)num * words_per_output;
  return CURAND_STATUS_SUCCESS;
}

static curandStatus_t generate(curandGenerator_t candidate, void *output,
                               size_t num, uint32_t mode, size_t element_bytes,
                               uint32_t words_per_output, double mean,
                               double stddev) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  if (!generator) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_NOT_INITIALIZED;
  }
  curandStatus_t status = validate_generator(generator);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }
  if (generator->type != CURAND_RNG_PSEUDO_PHILOX4_32_10) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_TYPE_ERROR;
  }
  const bool normal_mode =
      mode == NVK_CURAND_PHILOX_MODE_NORMAL_F32 ||
      mode == NVK_CURAND_PHILOX_MODE_NORMAL_F64 ||
      mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32 ||
      mode == NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64;
  if (normal_mode) {
    if (num & 1u) {
      pthread_mutex_unlock(&g_generator_mutex);
      return CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    }
    if (!isfinite(mean) || !isfinite(stddev) || stddev < 0.0) {
      pthread_mutex_unlock(&g_generator_mutex);
      return CURAND_STATUS_OUT_OF_RANGE;
    }
  }
  if (num == 0) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_SUCCESS;
  }
  if (!output || element_bytes == 0 || words_per_output == 0 ||
      num > SIZE_MAX / element_bytes ||
      (unsigned long long)num > ULLONG_MAX / words_per_output) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_OUT_OF_RANGE;
  }
  const unsigned long long word_count =
      (unsigned long long)num * words_per_output;
  if (word_count > ULLONG_MAX - generator->offset) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_OUT_OF_RANGE;
  }

  if (generator->host) {
    const curandStatus_t host_status =
        generate_host(generator, output, num, mode, words_per_output, mean,
                      stddev);
    pthread_mutex_unlock(&g_generator_mutex);
    return host_status;
  }

  status = validate_output_span(output, num * element_bytes);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }
  CUcontext stream_context = NULL;
  CUresult result = cuStreamGetCtx((CUstream)generator->stream, &stream_context);
  if (result != CUDA_SUCCESS || stream_context != generator->context) {
    pthread_mutex_unlock(&g_generator_mutex);
    return result != CUDA_SUCCESS ? map_driver_error(result)
                                  : CURAND_STATUS_OUT_OF_RANGE;
  }
  status = ensure_kernel(generator);
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }

  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  int max_grid_x = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result != CUDA_SUCCESS || max_grid_x <= 0) {
    pthread_mutex_unlock(&g_generator_mutex);
    return result == CUDA_SUCCESS ? CURAND_STATUS_INITIALIZATION_FAILED
                                  : map_driver_error(result);
  }
  uint64_t max_chunk = (uint64_t)(unsigned int)max_grid_x *
                       NVK_CURAND_PHILOX_BLOCK_SIZE;
  if (max_chunk > UINT32_MAX)
    max_chunk = UINT32_MAX;
  if (normal_mode)
    max_chunk &= ~UINT64_C(1);

  size_t completed = 0;
  while (completed < num) {
    const size_t remaining = num - completed;
    const uint32_t chunk = remaining > max_chunk ? (uint32_t)max_chunk
                                                  : (uint32_t)remaining;
    nvk_curand_philox_params params = {
        .output = (uint64_t)(uintptr_t)((unsigned char *)output +
                                       completed * element_bytes),
        .seed = generator->seed,
        .offset = generator->offset,
        .count = chunk,
        .mode = mode,
        .mean = mean,
        .stddev = stddev};
    const uint64_t work_items = chunk;
    const unsigned int grid_x = (unsigned int)(
        (work_items + NVK_CURAND_PHILOX_BLOCK_SIZE - 1u) /
        NVK_CURAND_PHILOX_BLOCK_SIZE);
    void *kernel_params[] = {&params};
    result = cuLaunchKernel(generator->function, grid_x, 1, 1,
                            NVK_CURAND_PHILOX_BLOCK_SIZE, 1, 1, 0,
                            (CUstream)generator->stream, kernel_params, NULL);
    if (result != CUDA_SUCCESS) {
      status = CURAND_STATUS_LAUNCH_FAILURE;
      break;
    }
    completed += chunk;
    generator->offset += (unsigned long long)chunk * words_per_output;
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandGenerate(curandGenerator_t generator,
                                        unsigned int *outputPtr, size_t num) {
  return generate(generator, outputPtr, num, NVK_CURAND_PHILOX_MODE_U32,
                  sizeof(*outputPtr), 1, 0.0f, 0.0f);
}

curandStatus_t CURANDAPI curandGenerateUniform(curandGenerator_t generator,
                                               float *outputPtr, size_t num) {
  return generate(generator, outputPtr, num,
                  NVK_CURAND_PHILOX_MODE_UNIFORM_F32, sizeof(*outputPtr), 1,
                  0.0f, 0.0f);
}

curandStatus_t CURANDAPI curandGenerateUniformDouble(
    curandGenerator_t generator, double *outputPtr, size_t num) {
  return generate(generator, outputPtr, num,
                  NVK_CURAND_PHILOX_MODE_UNIFORM_F64, sizeof(*outputPtr), 2,
                  0.0f, 0.0f);
}

curandStatus_t CURANDAPI curandGenerateNormal(curandGenerator_t generator,
                                              float *outputPtr, size_t n,
                                              float mean, float stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_NORMAL_F32, sizeof(*outputPtr), 1,
                  (double)mean, (double)stddev);
}

curandStatus_t CURANDAPI curandGenerateNormalDouble(
    curandGenerator_t generator, double *outputPtr, size_t n, double mean,
    double stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_NORMAL_F64, sizeof(*outputPtr), 1,
                  mean, stddev);
}

curandStatus_t CURANDAPI curandGenerateLogNormal(
    curandGenerator_t generator, float *outputPtr, size_t n, float mean,
    float stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_LOGNORMAL_F32, sizeof(*outputPtr), 1,
                  (double)mean, (double)stddev);
}

curandStatus_t CURANDAPI curandGenerateLogNormalDouble(
    curandGenerator_t generator, double *outputPtr, size_t n, double mean,
    double stddev) {
  return generate(generator, outputPtr, n,
                  NVK_CURAND_PHILOX_MODE_LOGNORMAL_F64, sizeof(*outputPtr), 1,
                  mean, stddev);
}

/* ---- discrete distributions -------------------------------------------
 *
 * These run the sampling loop on the CPU over the generator's word stream and
 * then hand the finished integers to the target - the caller's buffer for a
 * host generator, the device buffer through the generator's stream otherwise.
 * The algorithms are the ones numpy uses: Knuth's product method and
 * Hoermann's transformed rejection (with Loader's stable Poisson pmf) for
 * Poisson, and Kachitvichyanukul & Schmeiser's BTPE plus the inversion
 * fallback for the binomial. Both consume a variable number of words per
 * result, so the generator offset lands wherever the loop finished. */

#define CURAND_LN_SQRT_2PI 0.91893853320467267

/* log(n!) - log(sqrt(2*pi*n) * (n/e)^n), Loader 2002. */
static double stirling_error(int64_t n) {
  static const double table[16] = {0.0,
                                   0.081061466795327258219670264,
                                   0.041340695955409294093822081,
                                   0.0276779256849983391487892927,
                                   0.020790672103765093111522771,
                                   0.0166446911898211921631948653,
                                   0.013876128823070747998745727,
                                   0.0118967099458917700950557241,
                                   0.010411265261972096497478567,
                                   0.0092554621827127329177286366,
                                   0.008330563433362871256469318,
                                   0.0075736754879518407949720242,
                                   0.006942840107209529865664152,
                                   0.006408994188004207068439631,
                                   0.005951370112758847735624416,
                                   0.00555473355196280137103869};
  const double s0 = 0.083333333333333333333;
  const double s1 = 0.00277777777777777777778;
  const double s2 = 0.00079365079365079365079365;
  const double s3 = 0.000595238095238095238095238;
  const double s4 = 0.0008417508417508417508417508;
  if (n < 16)
    return table[n];
  const double square = (double)n * (double)n;
  if (n > 500)
    return (s0 - s1 / square) / (double)n;
  if (n > 80)
    return (s0 - (s1 - s2 / square) / square) / (double)n;
  if (n > 35)
    return (s0 - (s1 - (s2 - s3 / square) / square) / square) / (double)n;
  return (s0 - (s1 - (s2 - (s3 - s4 / square) / square) / square) / square) /
         (double)n;
}

/* x*log(x/np) + np - x without cancellation when x is near np. */
static double poisson_deviance(double x, double np) {
  if (fabs(x - np) < 0.1 * (x + np)) {
    double sum = (x - np) * (x - np) / (x + np);
    double ratio = (x - np) / (x + np);
    double term = 2.0 * x * ratio;
    const double ratio_squared = ratio * ratio;
    for (int order = 1;; ++order) {
      term *= ratio_squared;
      const double next = sum + term / (2 * order + 1);
      if (next == sum)
        return next;
      sum = next;
    }
  }
  return x * log(x / np) + np - x;
}

static double poisson_logpmf(int64_t k, double lambda) {
  if (k == 0)
    return -lambda;
  return -stirling_error(k) - poisson_deviance((double)k, lambda) -
         CURAND_LN_SQRT_2PI - 0.5 * log((double)k);
}

static uint32_t sample_poisson_mult(struct host_stream *stream, double lambda) {
  const double limit = exp(-lambda);
  uint32_t count = 0;
  double product = 1.0;
  for (;;) {
    product *= host_uniform(stream);
    if (product > limit)
      ++count;
    else
      return count;
  }
}

static uint32_t sample_poisson_ptrs(struct host_stream *stream, double lambda) {
  const double root = sqrt(lambda);
  const double b = 0.931 + 2.53 * root;
  const double a = -0.059 + 0.02483 * b;
  const double inverse_alpha = 1.1239 + 1.1328 / (b - 3.4);
  const double squeeze = 0.9277 - 3.6224 / (b - 2);

  for (;;) {
    const double offset = host_uniform(stream) - 0.5;
    const double v = host_uniform(stream);
    const double distance = 0.5 - fabs(offset);
    const int64_t k =
        (int64_t)floor((2.0 * a / distance + b) * offset + lambda + 0.43);
    if (distance >= 0.07 && v <= squeeze)
      return (uint32_t)k;
    if (k < 0 || (distance < 0.013 && v > distance))
      continue;
    if ((log(v) + log(inverse_alpha) - log(a / (distance * distance) + b)) <=
        poisson_logpmf(k, lambda))
      return (uint32_t)k;
  }
}

static uint32_t sample_poisson(struct host_stream *stream, double lambda) {
  if (lambda == 0.0)
    return 0;
  return lambda >= 10.0 ? sample_poisson_ptrs(stream, lambda)
                        : sample_poisson_mult(stream, lambda);
}

static uint32_t sample_binomial_inversion(struct host_stream *stream, int64_t n,
                                          double p) {
  const double q = 1.0 - p;
  const double mass_zero = exp((double)n * log1p(-p));
  const double mean = (double)n * p;
  const double head = mean + 10.0 * sqrt(mean * q + 1.0);
  int64_t bound = n < head ? n : (int64_t)head;

  int64_t x = 0;
  double mass = mass_zero;
  double u = host_uniform(stream);
  while (u > mass) {
    ++x;
    if (x > bound) {
      /* The recursion lost precision before the walk reached u; restart with
       * a fresh draw rather than returning a biased value. */
      x = 0;
      mass = mass_zero;
      u = host_uniform(stream);
    } else {
      u -= mass;
      mass = ((double)(n - x + 1) * p * mass) / ((double)x * q);
    }
  }
  return (uint32_t)x;
}

/* Stirling correction for log(k!) in Boost's form: fc(k) is the error of
 * log ((k+1)!) under the Stirling approximation, i.e. stirling_error(k+1)
 * with the first ten values tabulated. */
static double binomial_stirling(int64_t k) {
  static const double table[10] = {0.08106146679532726, 0.04134069595540929,
                                   0.02767792568499834, 0.02079067210376509,
                                   0.01664469118982119, 0.01387612882307075,
                                   0.011896709945891770, 0.010411265261972096,
                                   0.009255462182712733, 0.008330563433362871};
  if (k < 10)
    return table[k];
  const double inverse = 1.0 / ((double)k + 1.0);
  return (1.0 / 12.0 -
          (1.0 / 360.0 - (1.0 / 1260.0) * (inverse * inverse)) *
              (inverse * inverse)) *
         inverse;
}

/* Hoermann's BTRD (transformed rejection with squeeze), the algorithm Boost
 * ships for binomial draws. Only valid for a reasonably large mean; callers
 * route small means to the inversion walk. p must already be <= 0.5. */
static uint32_t sample_binomial_btrd(struct host_stream *stream,
                                     int64_t trials, double p) {
  const double r = p / (1.0 - p);
  const double nr = ((double)trials + 1.0) * r;
  const double npq = (double)trials * p * (1.0 - p);
  const double root = sqrt(npq);
  const double b = 1.15 + 2.53 * root;
  const double a = -0.0873 + 0.0248 * b + 0.01 * p;
  const double c = (double)trials * p + 0.5;
  const double alpha = (2.83 + 5.1 / b) * root;
  const double squeeze = 0.92 - 4.2 / b;
  const double fast_limit = 0.86 * squeeze;
  const int64_t m = (int64_t)(((double)trials + 1.0) * p);

  for (;;) {
    double v = host_uniform(stream);
    if (v <= fast_limit) {
      const double u = v / squeeze - 0.43;
      return (uint32_t)(int64_t)floor(
          (2.0 * a / (0.5 - fabs(u)) + b) * u + c);
    }

    double u = 0.0;
    if (v >= squeeze) {
      u = host_uniform(stream) - 0.5;
    } else {
      u = v / squeeze - 0.93;
      u = ((u < 0.0) ? -0.5 : 0.5) - u;
      v = host_uniform(stream) * squeeze;
    }

    const double distance = 0.5 - fabs(u);
    if (distance <= 0.0)
      continue;
    const int64_t k = (int64_t)floor((2.0 * a / distance + b) * u + c);
    if (k < 0 || k > trials)
      continue;
    v = v * alpha / (a / (distance * distance) + b);
    const double deviation = fabs((double)k - (double)m);

    if (deviation <= 15.0) {
      /* Near the mode the mass function is walked term by term. */
      double mass = 1.0;
      if (m < k) {
        int64_t index = m;
        do {
          ++index;
          mass = mass * (nr / (double)index - r);
        } while (index != k);
      } else if (m > k) {
        int64_t index = k;
        do {
          ++index;
          v = v * (nr / (double)index - r);
        } while (index != m);
      }
      if (v <= mass)
        return (uint32_t)k;
      continue;
    }

    /* Far from the mode the squeeze around the normal tail decides. */
    v = log(v);
    const double rho =
        (deviation / npq) *
        (((deviation / 3.0 + 0.625) * deviation + 1.0 / 6.0) / npq + 0.5);
    const double t = -deviation * deviation / (2.0 * npq);
    if (v < t - rho)
      return (uint32_t)k;
    if (v > t + rho)
      continue;
    const double lower_mirror = (double)trials - (double)m + 1.0;
    const double correction =
        ((double)m + 0.5) * log(((double)m + 1.0) / (r * lower_mirror)) +
        binomial_stirling(m) + binomial_stirling(trials - m);
    const double lower_k = (double)trials - (double)k + 1.0;
    if (v <= correction +
                 ((double)trials + 1.0) * log(lower_mirror / lower_k) +
                 ((double)k + 0.5) * log(lower_k * r / ((double)k + 1.0)) -
                 binomial_stirling(k) - binomial_stirling(trials - k))
      return (uint32_t)k;
  }
}

static uint32_t sample_binomial(struct host_stream *stream, int64_t n,
                                double p) {
  if (n == 0 || p == 0.0)
    return 0;
  /* Both branches run on min(p, 1-p); the result is mirrored back after. */
  const bool mirror = p > 0.5;
  const double folded = mirror ? 1.0 - p : p;
  const double mean = ((double)n + 1.0) * folded;
  const uint32_t value =
      mean < 11.0 ? sample_binomial_inversion(stream, n, folded)
                  : sample_binomial_btrd(stream, n, folded);
  return mirror ? (uint32_t)(n - value) : value;
}

struct poisson_sample_context {
  double lambda;
};

struct binomial_sample_context {
  unsigned int trials;
  double probability;
};

static uint32_t sample_poisson_result(struct host_stream *stream,
                                      const void *context) {
  const struct poisson_sample_context *params = context;
  return sample_poisson(stream, params->lambda);
}

static uint32_t sample_binomial_result(struct host_stream *stream,
                                       const void *context) {
  const struct binomial_sample_context *params = context;
  return sample_binomial(stream, (int64_t)params->trials,
                         params->probability);
}

/* Runs a per-result CPU sampler over the generator stream and publishes the
 * integers to the generator target: the caller's buffer for a host generator,
 * the device buffer through the generator's stream otherwise. */
static curandStatus_t draw_discrete(
    curandGenerator_t candidate, unsigned int *output, size_t num,
    uint32_t (*sampler)(struct host_stream *, const void *),
    const void *context) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (num == 0)
    return CURAND_STATUS_SUCCESS;
  if (!output || num > SIZE_MAX / sizeof(uint32_t))
    return CURAND_STATUS_OUT_OF_RANGE;

  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_generator(generator)
                                    : CURAND_STATUS_NOT_INITIALIZED;
  if (status != CURAND_STATUS_SUCCESS) {
    pthread_mutex_unlock(&g_generator_mutex);
    return status;
  }
  if (generator->type != CURAND_RNG_PSEUDO_PHILOX4_32_10) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_TYPE_ERROR;
  }
  if (!generator->host) {
    status = validate_output_span(output, num * sizeof(uint32_t));
    if (status != CURAND_STATUS_SUCCESS) {
      pthread_mutex_unlock(&g_generator_mutex);
      return status;
    }
  }

  uint32_t *samples = malloc(num * sizeof(*samples));
  if (!samples) {
    pthread_mutex_unlock(&g_generator_mutex);
    return CURAND_STATUS_ALLOCATION_FAILED;
  }
  struct host_stream stream = {.seed = generator->seed,
                              .cursor = generator->offset};
  for (size_t index = 0; index < num; ++index)
    samples[index] = sampler(&stream, context);

  status = CURAND_STATUS_SUCCESS;
  if (generator->host) {
    memcpy(output, samples, num * sizeof(*samples));
  } else {
    /* Pageable host memory: cudaMemcpyAsync stages the buffer before it
     * returns, so samples can be released here and the DMA still lands in
     * stream order. */
    const cudaError_t error =
        cudaMemcpyAsync(output, samples, num * sizeof(*samples),
                        cudaMemcpyHostToDevice, generator->stream);
    if (error != cudaSuccess)
      status = map_runtime_error(error);
  }
  free(samples);
  if (status == CURAND_STATUS_SUCCESS)
    generator->offset = stream.cursor;
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandCreatePoissonDistribution(
    double lambda, curandDiscreteDistribution_t *discrete_distribution) {
  if (!discrete_distribution)
    return CURAND_STATUS_OUT_OF_RANGE;
  *discrete_distribution = NULL;
  if (!isfinite(lambda) || lambda < 0.0)
    return CURAND_STATUS_OUT_OF_RANGE;

  struct curandDiscreteDistribution_st *created = calloc(1, sizeof(*created));
  if (!created)
    return CURAND_STATUS_ALLOCATION_FAILED;
  created->lambda = lambda;
  *discrete_distribution = created;
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandDestroyDistribution(
    curandDiscreteDistribution_t discrete_distribution) {
  if (!discrete_distribution)
    return CURAND_STATUS_OUT_OF_RANGE;
  free(discrete_distribution);
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandGeneratePoissonMethod(
    curandGenerator_t generator, unsigned int *outputPtr, size_t n,
    double lambda, curandMethod_t method) {
  /* The SDK offers CURAND_KNUTH and CURAND_CHOOSE_BEST for this call; accept
   * both (and CURAND_POISSON, which the sampler effectively is) and reject
   * anything else rather than silently ignoring it. */
  if (method != CURAND_CHOOSE_BEST && method != CURAND_KNUTH &&
      method != CURAND_POISSON)
    return CURAND_STATUS_OUT_OF_RANGE;
  if (!isfinite(lambda) || lambda < 0.0 || lambda > 1.0e9)
    return CURAND_STATUS_OUT_OF_RANGE;

  struct poisson_sample_context context = {.lambda = lambda};
  return draw_discrete(generator, outputPtr, n, sample_poisson_result,
                       &context);
}

curandStatus_t CURANDAPI curandGeneratePoisson(curandGenerator_t generator,
                                               unsigned int *outputPtr,
                                               size_t n, double lambda) {
  return curandGeneratePoissonMethod(generator, outputPtr, n, lambda,
                                     CURAND_CHOOSE_BEST);
}

curandStatus_t CURANDAPI curandGenerateBinomialMethod(
    curandGenerator_t generator, unsigned int *outputPtr, size_t num,
    unsigned int n, double p, curandMethod_t method) {
  /* CURAND_BINARY_SEARCH is the SDK's binomial method; CURAND_CHOOSE_BEST is
   * the default alias. */
  if (method != CURAND_CHOOSE_BEST && method != CURAND_BINARY_SEARCH)
    return CURAND_STATUS_OUT_OF_RANGE;
  if (!isfinite(p) || p < 0.0 || p > 1.0)
    return CURAND_STATUS_OUT_OF_RANGE;

  struct binomial_sample_context context = {.trials = n, .probability = p};
  return draw_discrete(generator, outputPtr, num, sample_binomial_result,
                       &context);
}

curandStatus_t CURANDAPI curandGenerateBinomial(curandGenerator_t generator,
                                                unsigned int *outputPtr,
                                                size_t num, unsigned int n,
                                                double p) {
  return curandGenerateBinomialMethod(generator, outputPtr, num, n, p,
                                      CURAND_CHOOSE_BEST);
}

curandStatus_t CURANDAPI curandGenerateLongLong(
    curandGenerator_t candidate, unsigned long long *outputPtr, size_t num) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  (void)outputPtr;
  (void)num;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  pthread_mutex_unlock(&g_generator_mutex);
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  /* The SDK reserves this call for the 64-bit quasi-random generators, and
   * this subset ships no Sobol generator, so a Philox handle always fails
   * here; callers wanting 32-bit words use curandGenerate(). */
  return CURAND_STATUS_TYPE_ERROR;
}

static bool os_entropy(uint64_t *seed) {
#if defined(__APPLE__)
  arc4random_buf(seed, sizeof(*seed));
  return true;
#else
  FILE *random = fopen("/dev/urandom", "rb");
  if (!random)
    return false;
  const bool read_ok = fread(seed, sizeof(*seed), 1, random) == 1;
  fclose(random);
  return read_ok;
#endif
}

curandStatus_t CURANDAPI curandGenerateSeeds(curandGenerator_t candidate) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_generator(generator)
                                    : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS) {
    if (generator->type != CURAND_RNG_PSEUDO_PHILOX4_32_10) {
      status = CURAND_STATUS_TYPE_ERROR;
    } else {
      uint64_t seed = 0;
      if (!os_entropy(&seed))
        status = CURAND_STATUS_INTERNAL_ERROR;
      else {
        generator->seed = seed;
        /* A fresh seed starts a new stream, so the offset rewinds with it. */
        generator->offset = 0;
      }
    }
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandSetGeneratorOrdering(
    curandGenerator_t candidate, curandOrdering_t order) {
  if (!candidate)
    return CURAND_STATUS_NOT_INITIALIZED;
  switch (order) {
  case CURAND_ORDERING_PSEUDO_BEST:
  case CURAND_ORDERING_PSEUDO_DEFAULT:
  case CURAND_ORDERING_PSEUDO_SEEDED:
  case CURAND_ORDERING_PSEUDO_LEGACY:
  case CURAND_ORDERING_PSEUDO_DYNAMIC:
    break;
  default:
    return CURAND_STATUS_OUT_OF_RANGE;
  }

  pthread_mutex_lock(&g_generator_mutex);
  curandGenerator_t generator = find_generator(candidate);
  curandStatus_t status = generator ? validate_generator(generator)
                                    : CURAND_STATUS_NOT_INITIALIZED;
  if (status == CURAND_STATUS_SUCCESS) {
    if (generator->type != CURAND_RNG_PSEUDO_PHILOX4_32_10)
      status = CURAND_STATUS_TYPE_ERROR;
    else
      generator->ordering = order;
  }
  pthread_mutex_unlock(&g_generator_mutex);
  return status;
}

curandStatus_t CURANDAPI curandGetVersion(int *version) {
  if (!version)
    return CURAND_STATUS_OUT_OF_RANGE;
  *version = CURAND_VERSION;
  return CURAND_STATUS_SUCCESS;
}

curandStatus_t CURANDAPI curandGetProperty(libraryPropertyType type,
                                           int *value) {
  if (!value)
    return CURAND_STATUS_OUT_OF_RANGE;
  switch (type) {
  case MAJOR_VERSION:
    *value = CURAND_VER_MAJOR;
    return CURAND_STATUS_SUCCESS;
  case MINOR_VERSION:
    *value = CURAND_VER_MINOR;
    return CURAND_STATUS_SUCCESS;
  case PATCH_LEVEL:
    *value = CURAND_VER_PATCH;
    return CURAND_STATUS_SUCCESS;
  default:
    return CURAND_STATUS_OUT_OF_RANGE;
  }
}
