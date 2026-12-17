#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cubin_elf.h"
#include "cudnn_api_lock.h"
#include "include/cudnn.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/rnn_lstm_backward_f32_abi.h"
#include "kernels/cudnn/rnn_cells_f32_abi.h"
#include "cudnn_rnn_tanh_training_internal.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_RNN_BWD_KERNEL_ENV \
  "NVK_CUDNN_RNN_LSTM_BACKWARD_F32_CUBIN"
#define NVK_CUDNN_RNN_CELLS_KERNEL_ENV "NVK_CUDNN_RNN_CELLS_F32_CUBIN"
#define NVK_CUDNN_RNN_BWD_MAX_ELEMENTS UINT64_C(0x80000000)

typedef struct rnn_bwd_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction init;
  CUfunction gate;
  CUfunction recurrent;
  CUfunction input;
  CUfunction finish;
  CUfunction wgrad;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct rnn_bwd_module_cache *next;
} rnn_bwd_module_cache;

typedef struct rnn_bwd_descriptor_info {
  cudnnRNNAlgo_t algo;
  cudnnRNNMode_t cell_mode;
  cudnnRNNBiasMode_t bias_mode;
  cudnnDirectionMode_t direction_mode;
  cudnnRNNInputMode_t input_mode;
  cudnnDataType_t data_type;
  cudnnDataType_t math_precision;
  cudnnMathType_t math_type;
  int32_t input_size;
  int32_t hidden_size;
  int32_t projection_size;
  int32_t num_layers;
  cudnnDropoutDescriptor_t dropout_desc;
  uint32_t aux_flags;
  cudnnRNNClipMode_t clip_mode;
  double left_clip;
  double right_clip;
} rnn_bwd_descriptor_info;

typedef struct rnn_bwd_data_info {
  cudnnDataType_t data_type;
  cudnnRNNDataLayout_t layout;
  int max_sequence_length;
  int batch_size;
  int vector_size;
  int *sequence_lengths;
  float padding_fill;
} rnn_bwd_data_info;

typedef struct rnn_bwd_state_info {
  uint32_t batch_stride;
  uint32_t hidden_stride;
  uint32_t layer_stride;
  uint32_t layer_count;
  size_t span_bytes;
} rnn_bwd_state_info;

typedef struct rnn_cells_bwd_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction delta;
  CUfunction recurrent;
  CUfunction input;
  CUfunction finish;
  CUfunction wgrad_ih;
  CUfunction wgrad_hh;
  CUfunction wgrad_bias;
  CUfunction delta_f16;
  CUfunction recurrent_f16;
  CUfunction input_f16;
  CUfunction finish_f16;
  CUfunction wgrad_ih_f16;
  CUfunction wgrad_hh_f16;
  CUfunction wgrad_bias_f16;
  CUfunction unpack;
  CUfunction pack;
  CUfunction unpack_f16;
  CUfunction pack_f16;
  bool f16_ready;
  bool packed_ready;
  bool packed_f16_ready;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct rnn_cells_bwd_module_cache *next;
} rnn_cells_bwd_module_cache;

static pthread_mutex_t g_rnn_bwd_module_lock = PTHREAD_MUTEX_INITIALIZER;
static rnn_bwd_module_cache *g_rnn_bwd_modules;
static pthread_mutex_t g_rnn_cells_bwd_module_lock = PTHREAD_MUTEX_INITIALIZER;
static rnn_cells_bwd_module_cache *g_rnn_cells_bwd_modules;

static cudnnStatus_t rnn_bwd_record(cudnnStatus_t status,
                                    const char *operation) {
  nvk_cudnn_error_record(status, operation, NULL);
  return status;
}

static cudnnStatus_t rnn_bwd_map_driver_error(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS:
    return CUDNN_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CUDNN_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_NOT_SUPPORTED:
    return CUDNN_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_INVALID_IMAGE:
  case CUDA_ERROR_INVALID_PTX:
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  case CUDA_ERROR_FILE_NOT_FOUND:
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_NOT_FOUND:
    return CUDNN_STATUS_BAD_PARAM;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  }
}

static bool rnn_bwd_checked_mul_u64(uint64_t left, uint64_t right,
                                    uint64_t *result) {
  if (!result || (right && left > UINT64_MAX / right))
    return false;
  *result = left * right;
  return true;
}

static cudnnStatus_t rnn_bwd_get_stream(cudnnHandle_t handle,
                                        cudaStream_t *stream) {
  if (!stream)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  return cudnnGetStream(handle, stream);
}

static bool rnn_bwd_cells_mode_supported(cudnnRNNMode_t mode) {
  return mode == CUDNN_LSTM || mode == CUDNN_GRU || mode == CUDNN_RNN_RELU ||
         mode == CUDNN_RNN_TANH;
}

static uint32_t rnn_bwd_direction_count(cudnnDirectionMode_t mode) {
  return mode == CUDNN_BIDIRECTIONAL ? 2u : 1u;
}

static bool rnn_bwd_data_type_supported(cudnnDataType_t data_type) {
  return data_type == CUDNN_DATA_FLOAT || data_type == CUDNN_DATA_HALF;
}

static size_t rnn_bwd_element_size(cudnnDataType_t data_type) {
  return data_type == CUDNN_DATA_HALF ? 2u : sizeof(float);
}

static bool rnn_bwd_is_legacy_config(const rnn_bwd_descriptor_info *rnn) {
  return rnn && rnn->data_type == CUDNN_DATA_FLOAT &&
         ((rnn->cell_mode == CUDNN_LSTM || rnn->cell_mode == CUDNN_RNN_TANH) &&
          rnn->num_layers == 1 &&
          rnn->direction_mode == CUDNN_UNIDIRECTIONAL);
}

/* Packed sequences always run through the cells kernels; the legacy
 * single-layer FP32 kernels only handle the unpacked layout. */
static bool rnn_bwd_uses_cells(const rnn_bwd_descriptor_info *rnn,
                               cudnnRNNDataLayout_t layout) {
  return !rnn_bwd_is_legacy_config(rnn) ||
         layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED;
}

static cudnnStatus_t rnn_bwd_validate_configuration(
    cudnnRNNDescriptor_t descriptor, rnn_bwd_descriptor_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(info, 0, sizeof(*info));
  cudnnStatus_t status = cudnnGetRNNDescriptor_v8(
      descriptor, &info->algo, &info->cell_mode, &info->bias_mode,
      &info->direction_mode, &info->input_mode, &info->data_type,
      &info->math_precision, &info->math_type, &info->input_size,
      &info->hidden_size, &info->projection_size, &info->num_layers,
      &info->dropout_desc, &info->aux_flags);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnRNNGetClip_v9(descriptor, &info->clip_mode, &info->left_clip,
                              &info->right_clip);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  if ((info->algo != CUDNN_RNN_ALGO_STANDARD &&
       info->algo != CUDNN_RNN_ALGO_PERSIST_STATIC &&
       info->algo != CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H) ||
      !rnn_bwd_cells_mode_supported(info->cell_mode) ||
      info->bias_mode != CUDNN_RNN_DOUBLE_BIAS ||
      (info->direction_mode != CUDNN_UNIDIRECTIONAL &&
       info->direction_mode != CUDNN_BIDIRECTIONAL) ||
      info->input_mode != CUDNN_LINEAR_INPUT ||
      !rnn_bwd_data_type_supported(info->data_type) ||
      info->math_precision != CUDNN_DATA_FLOAT ||
      (info->math_type != CUDNN_DEFAULT_MATH &&
       info->math_type != CUDNN_FMA_MATH &&
       !(info->data_type == CUDNN_DATA_HALF &&
         info->math_type == CUDNN_TENSOR_OP_MATH)) ||
      info->input_size <= 0 || info->hidden_size <= 0 ||
      (info->projection_size != 0 &&
       info->projection_size != info->hidden_size) ||
      info->num_layers < 1 || !info->dropout_desc ||
      (info->aux_flags != CUDNN_RNN_PADDED_IO_ENABLED &&
       info->aux_flags != CUDNN_RNN_PADDED_IO_DISABLED) ||
      info->clip_mode != CUDNN_RNN_CLIP_NONE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  return CUDNN_STATUS_SUCCESS;
}

static float rnn_padding_fill_to_float(cudnnDataType_t data_type,
                                       const void *raw) {
  if (data_type == CUDNN_DATA_HALF) {
    uint16_t value = 0;
    memcpy(&value, raw, sizeof(value));
    const uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
    const uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t mantissa = value & 0x3ffu;
    uint32_t bits = 0;
    if (exponent == 0) {
      if (!mantissa) {
        bits = sign;
      } else {
        int adjusted = -14;
        while (!(mantissa & 0x400u)) {
          mantissa <<= 1;
          --adjusted;
        }
        mantissa &= 0x3ffu;
        bits = sign | ((uint32_t)(adjusted + 127) << 23) | (mantissa << 13);
      }
    } else if (exponent == 31) {
      bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
      bits = sign | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    memcpy(&result, &bits, sizeof(result));
    return result;
  }
  if (data_type == CUDNN_DATA_DOUBLE) {
    double value = 0.0;
    memcpy(&value, raw, sizeof(value));
    return (float)value;
  }
  float value = 0.0f;
  memcpy(&value, raw, sizeof(value));
  return value;
}

static cudnnStatus_t rnn_bwd_get_data_info(cudnnRNNDataDescriptor_t descriptor,
                                           rnn_bwd_data_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(info, 0, sizeof(*info));
  uint8_t padding_raw[sizeof(double)] = {0};
  cudnnStatus_t status = cudnnGetRNNDataDescriptor(
      descriptor, &info->data_type, &info->layout,
      &info->max_sequence_length, &info->batch_size, &info->vector_size, 0,
      NULL, padding_raw);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (info->batch_size <= 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  info->sequence_lengths =
      (int *)calloc((size_t)info->batch_size, sizeof(*info->sequence_lengths));
  if (!info->sequence_lengths)
    return CUDNN_STATUS_ALLOC_FAILED;
  status = cudnnGetRNNDataDescriptor(
      descriptor, &info->data_type, &info->layout,
      &info->max_sequence_length, &info->batch_size, &info->vector_size,
      info->batch_size, info->sequence_lengths, padding_raw);
  if (status != CUDNN_STATUS_SUCCESS) {
    free(info->sequence_lengths);
    info->sequence_lengths = NULL;
    return status;
  }
  info->padding_fill = rnn_padding_fill_to_float(info->data_type, padding_raw);
  return status;
}

static void rnn_bwd_free_data_info(rnn_bwd_data_info *info) {
  if (!info)
    return;
  free(info->sequence_lengths);
  info->sequence_lengths = NULL;
}

static cudnnStatus_t rnn_bwd_validate_data_pair(
    const rnn_bwd_descriptor_info *rnn, const rnn_bwd_data_info *x,
    const rnn_bwd_data_info *y, const int32_t *device_sequence_lengths) {
  if (!rnn || !x || !y)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (x->data_type != rnn->data_type || y->data_type != rnn->data_type ||
      !rnn_bwd_data_type_supported(rnn->data_type) ||
      (x->layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED &&
       x->layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED) ||
      y->layout != x->layout ||
      x->max_sequence_length != y->max_sequence_length ||
      x->batch_size != y->batch_size || x->vector_size != rnn->input_size ||
      y->vector_size !=
          rnn->hidden_size * (int)rnn_bwd_direction_count(rnn->direction_mode) ||
      x->max_sequence_length <= 0 || x->max_sequence_length > 65535)
    return CUDNN_STATUS_NOT_SUPPORTED;
  /* PADDED_IO_DISABLED accompanies the packed layout in PyTorch; the
   * unpacked path still expects the padded-IO flag enabled. */
  if (x->layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED &&
      rnn->aux_flags != CUDNN_RNN_PADDED_IO_ENABLED)
    return CUDNN_STATUS_NOT_SUPPORTED;
  for (int batch = 0; batch < x->batch_size; ++batch) {
    if (x->sequence_lengths[batch] != y->sequence_lengths[batch] ||
        x->sequence_lengths[batch] < 0 ||
        x->sequence_lengths[batch] > x->max_sequence_length)
      return CUDNN_STATUS_BAD_PARAM;
    if (!rnn_bwd_uses_cells(rnn, x->layout) &&
        rnn->cell_mode != CUDNN_RNN_TANH && !device_sequence_lengths &&
        x->sequence_lengths[batch] != x->max_sequence_length)
      return CUDNN_STATUS_BAD_PARAM;
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_read_state_info(cudnnTensorDescriptor_t descriptor,
                                            int batch_size, int hidden_size,
                                            int state_layers,
                                            cudnnDataType_t expected_data_type,
                                            rnn_bwd_state_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (batch_size <= 0 || hidden_size <= 0 || state_layers <= 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  cudnnDataType_t data_type = (cudnnDataType_t)-1;
  int rank = 0;
  int dimensions[5] = {0};
  int strides[5] = {0};
  cudnnStatus_t status = cudnnGetTensorNdDescriptor(
      descriptor, 5, &data_type, &rank, dimensions, strides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!rnn_bwd_data_type_supported(data_type) ||
      data_type != expected_data_type)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (rank < 3 || rank > 5)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  for (int index = 3; index < rank; ++index) {
    if (dimensions[index] != 1)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  if (dimensions[0] != state_layers || dimensions[1] != batch_size ||
      dimensions[2] != hidden_size)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (strides[0] <= 0 || strides[1] <= 0 || strides[2] <= 0 ||
      (uint64_t)(uint32_t)strides[1] <
          (uint64_t)(uint32_t)(hidden_size - 1) * (uint32_t)strides[2] + 1u)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  const uint64_t layer_stride = (uint64_t)(uint32_t)strides[0];
  if (state_layers > 1 &&
      layer_stride <
          (uint64_t)(uint32_t)(batch_size - 1) * (uint32_t)strides[1] +
              (uint64_t)(uint32_t)(hidden_size - 1) * (uint32_t)strides[2] +
              1u)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  const uint64_t span_elements =
      (uint64_t)(state_layers - 1) * layer_stride +
      (uint64_t)(uint32_t)(batch_size - 1) * (uint32_t)strides[1] +
      (uint64_t)(uint32_t)(hidden_size - 1) * (uint32_t)strides[2] + 1u;
  const size_t state_element_size = rnn_bwd_element_size(data_type);
  if (span_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      span_elements > SIZE_MAX / state_element_size ||
      layer_stride > (uint64_t)UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  info->batch_stride = (uint32_t)strides[1];
  info->hidden_stride = (uint32_t)strides[2];
  info->layer_stride = (uint32_t)layer_stride;
  info->layer_count = (uint32_t)state_layers;
  info->span_bytes = (size_t)span_elements * state_element_size;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_validate_device_pointer(const void *pointer,
                                                      size_t bytes) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(float) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static bool rnn_bwd_overlap(const void *left, size_t left_size,
                            const void *right, size_t right_size) {
  return left && right && left_size && right_size &&
         nvk_cudnn_pooling_internal_ranges_overlap(left, left_size, right,
                                                   right_size);
}

static bool rnn_bwd_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_RNN_BWD_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnRNNBackwardData_v8, &info) == 0 ||
      !info.dli_fname)
    return false;
  char library_path[PATH_MAX];
  const size_t library_length = strlen(info.dli_fname);
  if (library_length >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, library_length + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/rnn_lstm_backward_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../../kernels/cudnn/rnn_lstm_backward_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../cuda/kernels/cudnn/rnn_lstm_backward_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "kernels/cudnn/rnn_lstm_backward_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../share/nvk-cuda/kernels/cudnn/rnn_lstm_backward_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t rnn_bwd_validate_kernel_abi(CUfunction function,
                                                 size_t expected_size) {
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  CUresult result =
      nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);
  if (parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != expected_size)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static bool rnn_cells_bwd_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_RNN_CELLS_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnRNNBackwardData_v8, &info) == 0 ||
      !info.dli_fname)
    return false;
  char library_path[PATH_MAX];
  const size_t library_length = strlen(info.dli_fname);
  if (library_length >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, library_length + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/rnn_cells_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../../kernels/cudnn/rnn_cells_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../cuda/kernels/cudnn/rnn_cells_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "kernels/cudnn/rnn_cells_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
      "../share/nvk-cuda/kernels/cudnn/rnn_cells_f32.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void rnn_cells_bwd_discard_destroyed_contexts(void) {
  rnn_cells_bwd_module_cache **link = &g_rnn_cells_bwd_modules;
  while (*link) {
    rnn_cells_bwd_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult result = cuCtxGetId(entry->context, &live_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE ||
        (result == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
      continue;
    }
    link = &entry->next;
  }
}

static cudnnStatus_t rnn_cells_bwd_ensure_kernels(
    rnn_cells_bwd_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);

  pthread_mutex_lock(&g_rnn_cells_bwd_module_lock);
  rnn_cells_bwd_discard_destroyed_contexts();
  for (rnn_cells_bwd_module_cache *entry = g_rnn_cells_bwd_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_rnn_cells_bwd_module_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!rnn_cells_bwd_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_rnn_cells_bwd_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  rnn_cells_bwd_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_rnn_cells_bwd_module_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->delta, entry->module,
                                 NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_DELTA);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->recurrent, entry->module,
        NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_RECURRENT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->input, entry->module,
                                 NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_INPUT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->finish, entry->module,
        NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_FINISH);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->wgrad_ih, entry->module,
                                 NVK_CUDNN_RNN_CELLS_F32_KERNEL_WGRAD_IH);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->wgrad_hh, entry->module,
                                 NVK_CUDNN_RNN_CELLS_F32_KERNEL_WGRAD_HH);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->wgrad_bias, entry->module,
                                 NVK_CUDNN_RNN_CELLS_F32_KERNEL_WGRAD_BIAS);
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_cells_bwd_module_lock);
    return rnn_bwd_map_driver_error(result);
  }
  cudnnStatus_t status = rnn_bwd_validate_kernel_abi(
      entry->delta, sizeof(nvk_cudnn_rnn_cells_backward_delta_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->recurrent,
        sizeof(nvk_cudnn_rnn_cells_backward_recurrent_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->input, sizeof(nvk_cudnn_rnn_cells_backward_input_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->finish, sizeof(nvk_cudnn_rnn_cells_backward_finish_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->wgrad_ih, sizeof(nvk_cudnn_rnn_cells_wgrad_ih_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->wgrad_hh, sizeof(nvk_cudnn_rnn_cells_wgrad_hh_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->wgrad_bias, sizeof(nvk_cudnn_rnn_cells_wgrad_bias_f32_params));
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_cells_bwd_module_lock);
    return status;
  }
  /* FP16 flavour lives in the same cubin; a pre-f16 cubin leaves it off. */
  entry->f16_ready =
      cuModuleGetFunction(&entry->delta_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_DELTA) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->recurrent_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_RECURRENT) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->input_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_INPUT) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->finish_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_FINISH) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->wgrad_ih_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_WGRAD_IH) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->wgrad_hh_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_WGRAD_HH) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->wgrad_bias_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_WGRAD_BIAS) ==
          CUDA_SUCCESS;
  /* Packed sequence staging kernels are optional: a pre-packed cubin keeps
   * working for the unpacked layout. */
  entry->packed_ready =
      cuModuleGetFunction(&entry->unpack, entry->module,
                          NVK_CUDNN_RNN_CELLS_F32_KERNEL_UNPACK) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->pack, entry->module,
                          NVK_CUDNN_RNN_CELLS_F32_KERNEL_PACK) ==
          CUDA_SUCCESS &&
      rnn_bwd_validate_kernel_abi(
          entry->unpack,
          sizeof(nvk_cudnn_rnn_cells_pack_f32_params)) == CUDNN_STATUS_SUCCESS &&
      rnn_bwd_validate_kernel_abi(
          entry->pack,
          sizeof(nvk_cudnn_rnn_cells_pack_f32_params)) == CUDNN_STATUS_SUCCESS;
  entry->packed_f16_ready =
      entry->f16_ready &&
      cuModuleGetFunction(&entry->unpack_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_UNPACK) ==
          CUDA_SUCCESS &&
      cuModuleGetFunction(&entry->pack_f16, entry->module,
                          NVK_CUDNN_RNN_CELLS_F16_KERNEL_PACK) ==
          CUDA_SUCCESS &&
      rnn_bwd_validate_kernel_abi(
          entry->unpack_f16,
          sizeof(nvk_cudnn_rnn_cells_pack_f32_params)) == CUDNN_STATUS_SUCCESS &&
      rnn_bwd_validate_kernel_abi(
          entry->pack_f16,
          sizeof(nvk_cudnn_rnn_cells_pack_f32_params)) == CUDNN_STATUS_SUCCESS;

  CUdevice device = 0;
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  result = cuCtxGetDevice(&device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS || max_grid_x <= 0 ||
      max_threads_per_block < (int)NVK_CUDNN_RNN_CELLS_F32_BLOCK_SIZE) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_cells_bwd_module_lock);
    return result == CUDA_SUCCESS ? CUDNN_STATUS_NOT_SUPPORTED
                                  : rnn_bwd_map_driver_error(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_rnn_cells_bwd_modules;
  g_rnn_cells_bwd_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_rnn_cells_bwd_module_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_cells_bwd_launch(
    rnn_cells_bwd_module_cache *cache, CUfunction function,
    const void *parameters, uint64_t work_items, CUstream stream) {
  if (!cache || !function || !parameters || !work_items)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t blocks =
      (work_items + NVK_CUDNN_RNN_CELLS_F32_BLOCK_SIZE - 1u) /
      NVK_CUDNN_RNN_CELLS_F32_BLOCK_SIZE;
  if (!blocks || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)parameters};
  return rnn_bwd_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_RNN_CELLS_F32_BLOCK_SIZE, 1, 1, 0, stream, arguments, NULL));
}

static void rnn_bwd_discard_destroyed_contexts(void) {
  rnn_bwd_module_cache **link = &g_rnn_bwd_modules;
  while (*link) {
    rnn_bwd_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult result = cuCtxGetId(entry->context, &live_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE ||
        (result == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
      continue;
    }
    link = &entry->next;
  }
}

static cudnnStatus_t rnn_bwd_ensure_kernels(rnn_bwd_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return rnn_bwd_map_driver_error(result);

  pthread_mutex_lock(&g_rnn_bwd_module_lock);
  rnn_bwd_discard_destroyed_contexts();
  for (rnn_bwd_module_cache *entry = g_rnn_bwd_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_rnn_bwd_module_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!rnn_bwd_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  rnn_bwd_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->init, entry->module,
                                 NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_INIT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->gate, entry->module,
                                 NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_GATE);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->recurrent, entry->module,
        NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_RECURRENT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->input, entry->module,
                                 NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_INPUT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->finish, entry->module,
        NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_FINISH);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &entry->wgrad, entry->module,
        NVK_CUDNN_RNN_LSTM_BACKWARD_F32_KERNEL_WGRAD);
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return rnn_bwd_map_driver_error(result);
  }

  cudnnStatus_t status = rnn_bwd_validate_kernel_abi(
      entry->init, sizeof(nvk_cudnn_rnn_lstm_backward_init_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->gate, sizeof(nvk_cudnn_rnn_lstm_backward_gate_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->recurrent,
        sizeof(nvk_cudnn_rnn_lstm_backward_recurrent_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->input, sizeof(nvk_cudnn_rnn_lstm_backward_input_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->finish,
        sizeof(nvk_cudnn_rnn_lstm_backward_finish_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_bwd_validate_kernel_abi(
        entry->wgrad, sizeof(nvk_cudnn_rnn_lstm_backward_wgrad_f32_params));
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return status;
  }

  CUdevice device = 0;
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  result = cuCtxGetDevice(&device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS || max_grid_x <= 0 ||
      max_threads_per_block <
          (int)NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_bwd_module_lock);
    return result == CUDA_SUCCESS ? CUDNN_STATUS_NOT_SUPPORTED
                                  : rnn_bwd_map_driver_error(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_rnn_bwd_modules;
  g_rnn_bwd_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_rnn_bwd_module_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_launch(rnn_bwd_module_cache *cache,
                                    CUfunction function,
                                    const void *parameters,
                                    uint64_t work_items, CUstream stream) {
  if (!cache || !function || !parameters || !work_items)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t blocks =
      (work_items + NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE - 1u) /
      NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE;
  if (!blocks || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)parameters};
  return rnn_bwd_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_RNN_LSTM_BACKWARD_F32_BLOCK_SIZE, 1, 1, 0, stream, arguments,
      NULL));
}

static cudnnStatus_t rnn_bwd_validate_common(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    const int32_t *device_sequence_lengths,
    cudnnRNNDataDescriptor_t x_desc, cudnnRNNDataDescriptor_t y_desc,
    rnn_bwd_descriptor_info *rnn, rnn_bwd_data_info *x,
    rnn_bwd_data_info *y, cudaStream_t *stream, bool *x_ready,
    bool *y_ready) {
  cudnnStatus_t status = rnn_bwd_get_stream(handle, stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_bwd_validate_configuration(rnn_desc, rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_bwd_get_data_info(x_desc, x);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *x_ready = true;
  status = rnn_bwd_get_data_info(y_desc, y);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *y_ready = true;
  return rnn_bwd_validate_data_pair(rnn, x, y, device_sequence_lengths);
}

static cudnnStatus_t rnn_bwd_sizes(
    const rnn_bwd_descriptor_info *rnn, const rnn_bwd_data_info *x,
    size_t *weight_space_bytes, size_t *reserve_space_bytes,
    size_t *workspace_bytes, uint64_t *input_elements,
    uint64_t *output_elements, uint64_t *state_elements) {
  if (!rnn || !x || !weight_space_bytes || !reserve_space_bytes ||
      !workspace_bytes || !input_elements || !output_elements ||
      !state_elements)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *weight_space_bytes = 0;
  const uint64_t t = (uint32_t)x->max_sequence_length;
  const uint64_t b = (uint32_t)x->batch_size;
  const uint64_t i = (uint32_t)rnn->input_size;
  const uint64_t h = (uint32_t)rnn->hidden_size;
  const uint32_t dirs = rnn_bwd_direction_count(rnn->direction_mode);
  uint64_t sequence_count = 0;
  if (!rnn_bwd_checked_mul_u64(t, b, &sequence_count) ||
      !rnn_bwd_checked_mul_u64(sequence_count, i, input_elements) ||
      !rnn_bwd_checked_mul_u64(sequence_count, h * dirs, output_elements) ||
      !rnn_bwd_checked_mul_u64(b, h, state_elements) ||
      *input_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      *output_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      *state_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      *input_elements > SIZE_MAX / sizeof(float) ||
      *output_elements > SIZE_MAX / sizeof(float) ||
      *state_elements > SIZE_MAX / sizeof(float))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  if (!rnn_bwd_uses_cells(rnn, x->layout)) {
    const uint64_t gates = rnn->cell_mode == CUDNN_LSTM ? 4u : 1u;
    uint64_t matrix_ih = 0;
    uint64_t matrix_hh = 0;
    uint64_t weight_count = 0;
    if (!rnn_bwd_checked_mul_u64(h, i, &matrix_ih) ||
        !rnn_bwd_checked_mul_u64(h, h, &matrix_hh) ||
        !rnn_bwd_checked_mul_u64(matrix_ih, gates, &matrix_ih) ||
        !rnn_bwd_checked_mul_u64(matrix_hh, gates, &matrix_hh) ||
        !rnn_bwd_checked_mul_u64(h, 2u * gates, &weight_count) ||
        matrix_ih > UINT64_MAX - matrix_hh ||
        matrix_ih + matrix_hh > UINT64_MAX - weight_count)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    weight_count += matrix_ih + matrix_hh;
    if (weight_count > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
        weight_count > SIZE_MAX / sizeof(float))
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    *weight_space_bytes = (size_t)weight_count * sizeof(float);
    nvk_cudnn_rnn_lstm_training_workspace_v1 workspace_layout;
    if (nvk_cudnn_rnn_lstm_training_workspace_layout(
            (uint32_t)x->batch_size, (uint32_t)rnn->hidden_size,
            &workspace_layout) != 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    *workspace_bytes = (size_t)workspace_layout.total_bytes;
    nvk_cudnn_rnn_lstm_training_reserve_v1 layout;
    if (nvk_cudnn_rnn_lstm_training_reserve_layout(
            (uint32_t)x->max_sequence_length, (uint32_t)x->batch_size,
            (uint32_t)rnn->input_size, (uint32_t)rnn->hidden_size,
            &layout) != 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    *reserve_space_bytes = (size_t)layout.total_bytes;
    return CUDNN_STATUS_SUCCESS;
  }

  if (!rnn_bwd_cells_mode_supported(rnn->cell_mode))
    return CUDNN_STATUS_NOT_SUPPORTED;
  const uint32_t mode = (uint32_t)rnn->cell_mode;
  const size_t weight_element_size = rnn_bwd_element_size(rnn->data_type);
  uint64_t weight_elements = 0;
  if (nvk_cudnn_rnn_cells_weight_space_elements(
          mode, (uint32_t)rnn->input_size, (uint32_t)rnn->hidden_size,
          (uint32_t)rnn->num_layers, dirs, &weight_elements) != 0 ||
      weight_elements == 0 ||
      weight_elements > NVK_CUDNN_RNN_BWD_MAX_ELEMENTS ||
      weight_elements > SIZE_MAX / weight_element_size)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *weight_space_bytes = (size_t)weight_elements * weight_element_size;
  nvk_cudnn_rnn_cells_workspace_v1 workspace_layout;
  if (nvk_cudnn_rnn_cells_workspace_layout(
          (uint32_t)x->max_sequence_length, (uint32_t)x->batch_size,
          (uint32_t)rnn->hidden_size, (uint32_t)rnn->num_layers, dirs, mode,
          &workspace_layout) != 0 ||
      workspace_layout.total_bytes > SIZE_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  uint64_t workspace_total = workspace_layout.total_bytes;
  if (x->layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED) {
    uint64_t extra = 0;
    if (nvk_cudnn_rnn_cells_packed_workspace_layout(
            (uint32_t)x->max_sequence_length, (uint32_t)x->batch_size,
            (uint32_t)rnn->input_size, (uint32_t)rnn->hidden_size, dirs,
            (uint32_t)rnn_bwd_element_size(rnn->data_type), NULL, NULL, NULL,
            &extra) != 0 ||
        extra > SIZE_MAX - workspace_total)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    workspace_total += extra;
  }
  *workspace_bytes = (size_t)workspace_total;
  nvk_cudnn_rnn_cells_training_reserve_v1 reserve_layout;
  if (nvk_cudnn_rnn_cells_training_reserve_layout(
          (uint32_t)x->max_sequence_length, (uint32_t)x->batch_size,
          (uint32_t)rnn->input_size, (uint32_t)rnn->hidden_size,
          (uint32_t)rnn->num_layers, dirs, mode, &reserve_layout) != 0 ||
      reserve_layout.total_bytes > SIZE_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *reserve_space_bytes = (size_t)reserve_layout.total_bytes;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_bwd_cells_data(
    cudnnHandle_t handle, const rnn_bwd_descriptor_info *rnn,
    const int32_t device_sequence_lengths[], const rnn_bwd_data_info *x,
    const rnn_bwd_data_info *y, const void *y_pointer, const void *dy_pointer,
    void *dx_pointer, cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    const void *dhy_pointer, void *dhx_pointer, cudnnTensorDescriptor_t c_desc,
    const void *cx_pointer, const void *dcy_pointer, void *dcx_pointer,
    size_t weight_space_size, const void *weight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  rnn_bwd_state_info h_state;
  rnn_bwd_state_info c_state;
  rnn_cells_bwd_module_cache *kernels = NULL;
  size_t required_weight_bytes = 0;
  size_t required_reserve_bytes = 0;
  size_t required_workspace_bytes = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  cudaStream_t stream = NULL;
  memset(&h_state, 0, sizeof(h_state));
  memset(&c_state, 0, sizeof(c_state));

  if (!rnn || !x || !y)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (!rnn_bwd_cells_mode_supported(rnn->cell_mode))
    return CUDNN_STATUS_NOT_SUPPORTED;
  const uint32_t mode = (uint32_t)rnn->cell_mode;
  const uint32_t dirs = rnn_bwd_direction_count(rnn->direction_mode);
  const uint32_t layers = (uint32_t)rnn->num_layers;
  const uint32_t pseudo_layers = layers * dirs;
  const bool has_cells = rnn->cell_mode == CUDNN_LSTM;
  const uint32_t gate_count = nvk_cudnn_rnn_cells_gate_count(mode);
  const uint32_t gate_slots = nvk_cudnn_rnn_cells_gate_value_slots(mode);
  const size_t data_element_size = rnn_bwd_element_size(rnn->data_type);
  const bool packed = x->layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED;

  status = rnn_bwd_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!h_desc) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  status = rnn_bwd_read_state_info(h_desc, x->batch_size, rnn->hidden_size,
                                   (int)pseudo_layers, rnn->data_type,
                                   &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (has_cells) {
    if (!c_desc) {
      status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
      goto done;
    }
    status = rnn_bwd_read_state_info(c_desc, x->batch_size, rnn->hidden_size,
                                     (int)pseudo_layers, rnn->data_type,
                                     &c_state);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = rnn_bwd_sizes(rnn, x, &required_weight_bytes,
                         &required_reserve_bytes, &required_workspace_bytes,
                         &input_elements, &output_elements, &state_elements);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_weight_bytes ||
      reserve_space_size < required_reserve_bytes ||
      work_space_size < required_workspace_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!y_pointer || !dx_pointer || !weight_space || !work_space ||
      !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  size_t input_bytes = (size_t)input_elements * data_element_size;
  size_t output_bytes = (size_t)output_elements * data_element_size;
  if (packed) {
    /* The packed buffers hold only sum(lengths) rows instead of T * B. */
    uint64_t rows = 0;
    for (int batch = 0; batch < x->batch_size; ++batch)
      rows += (uint64_t)x->sequence_lengths[batch];
    const uint64_t packed_input =
        rows * (uint64_t)rnn->input_size * data_element_size;
    const uint64_t packed_output = rows * (uint64_t)rnn->hidden_size *
                                   (uint64_t)dirs * data_element_size;
    if (packed_input > SIZE_MAX || packed_output > SIZE_MAX) {
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    input_bytes = (size_t)packed_input;
    output_bytes = (size_t)packed_output;
  }
  status = rnn_bwd_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (dy_pointer) {
    status = rnn_bwd_validate_device_pointer(dy_pointer, output_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = rnn_bwd_validate_device_pointer(dx_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(weight_space,
                                           required_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(work_space,
                                           required_workspace_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if ((uintptr_t)reserve_space % _Alignof(uint64_t)) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  status = rnn_bwd_validate_device_pointer(reserve_space,
                                           required_reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_bwd_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhy_pointer) {
    status = rnn_bwd_validate_device_pointer(dhy_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhx_pointer) {
    status = rnn_bwd_validate_device_pointer(dhx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (has_cells && cx_pointer) {
    status = rnn_bwd_validate_device_pointer(cx_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (has_cells && dcy_pointer) {
    status = rnn_bwd_validate_device_pointer(dcy_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (has_cells && dcx_pointer) {
    status = rnn_bwd_validate_device_pointer(dcx_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  const size_t lengths_bytes = (size_t)x->batch_size * sizeof(int32_t);
  if (device_sequence_lengths) {
    if (((uintptr_t)device_sequence_lengths & (sizeof(int32_t) - 1u)) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths, lengths_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (rnn_bwd_overlap(dx_pointer, input_bytes, dy_pointer, output_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, y_pointer, output_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, work_space,
                      required_workspace_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(work_space, required_workspace_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(work_space, required_workspace_bytes, weight_space,
                      required_weight_bytes) ||
      rnn_bwd_overlap(reserve_space, required_reserve_bytes, weight_space,
                      required_weight_bytes) ||
      rnn_bwd_overlap(dhx_pointer, h_state.span_bytes, dcx_pointer,
                      c_state.span_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, dhx_pointer,
                      h_state.span_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, dcx_pointer,
                      c_state.span_bytes) ||
      rnn_bwd_overlap(y_pointer, output_bytes, work_space,
                      required_workspace_bytes) ||
      rnn_bwd_overlap(y_pointer, output_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(device_sequence_lengths, lengths_bytes, y_pointer,
                      output_bytes) ||
      rnn_bwd_overlap(device_sequence_lengths, lengths_bytes, dx_pointer,
                      input_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = rnn_cells_bwd_ensure_kernels(&kernels);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const bool use_f16 = rnn->data_type == CUDNN_DATA_HALF;
  if (use_f16 && !kernels->f16_ready) {
    status = CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
    goto done;
  }
  CUfunction kernel_delta = use_f16 ? kernels->delta_f16 : kernels->delta;
  CUfunction kernel_recurrent =
      use_f16 ? kernels->recurrent_f16 : kernels->recurrent;
  CUfunction kernel_input = use_f16 ? kernels->input_f16 : kernels->input;
  CUfunction kernel_finish = use_f16 ? kernels->finish_f16 : kernels->finish;
  if (packed &&
      !(use_f16 ? kernels->packed_f16_ready : kernels->packed_ready)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
    goto done;
  }
  CUfunction kernel_unpack = use_f16 ? kernels->unpack_f16 : kernels->unpack;
  CUfunction kernel_pack = use_f16 ? kernels->pack_f16 : kernels->pack;
  const uint32_t T = (uint32_t)x->max_sequence_length;
  const uint32_t B = (uint32_t)x->batch_size;
  const uint32_t I = (uint32_t)rnn->input_size;
  const uint32_t H = (uint32_t)rnn->hidden_size;
  const uint64_t per_pseudo = (uint64_t)T * B * H;
  nvk_cudnn_rnn_cells_workspace_v1 ws_layout;
  if (nvk_cudnn_rnn_cells_workspace_layout(T, B, H, layers, dirs, mode,
                                           &ws_layout) != 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  nvk_cudnn_rnn_cells_training_reserve_v1 rl;
  if (nvk_cudnn_rnn_cells_training_reserve_layout(T, B, I, H, layers, dirs,
                                                  mode, &rl) != 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  uint8_t *const work_bytes = (uint8_t *)work_space;
  uint8_t *const rsv = (uint8_t *)reserve_space;
  uint8_t *const buffer0 =
      layers > 1 ? work_bytes + ws_layout.buffers_offset : NULL;
  const uint64_t buffer_bytes = per_pseudo * dirs * data_element_size;
  uint8_t *const buffer1 = layers > 1 ? buffer0 + buffer_bytes : NULL;
  float *const dh_carry =
      (float *)(work_bytes + ws_layout.dh_carry_offset);
  float *const dc_carry =
      (float *)(work_bytes + ws_layout.dc_carry_offset);
  const int32_t *const lengths =
      (const int32_t *)(rsv + rl.lengths_offset);
  const uint64_t gate_values_base = (uint64_t)(uintptr_t)rsv +
                                    rl.gate_values_offset;
  const uint64_t cell_values_base =
      has_cells ? (uint64_t)(uintptr_t)rsv + rl.cell_values_offset : 0;
  const uint64_t hidden_values_base =
      (uint64_t)(uintptr_t)rsv + rl.hidden_values_offset;

  uint8_t *dy_stage = NULL;
  uint8_t *dx_stage = NULL;
  int32_t *packed_offsets = NULL;
  if (packed) {
    uint64_t x_stage_offset = 0, y_stage_offset = 0, offsets_offset = 0;
    uint64_t stage_total = 0;
    if (nvk_cudnn_rnn_cells_packed_workspace_layout(
            T, B, I, H, dirs, (uint32_t)data_element_size, &x_stage_offset,
            &y_stage_offset, &offsets_offset, &stage_total) != 0) {
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    const uint64_t stage_base = ws_layout.total_bytes;
    dx_stage = work_bytes + stage_base + x_stage_offset;
    dy_stage = work_bytes + stage_base + y_stage_offset;
    packed_offsets = (int32_t *)(work_bytes + stage_base + offsets_offset);
    int32_t *host_offsets = (int32_t *)malloc((size_t)T * sizeof(int32_t));
    if (!host_offsets) {
      status = CUDNN_STATUS_ALLOC_FAILED;
      goto done;
    }
    uint64_t running = 0;
    for (uint32_t time_step = 0; time_step < T; ++time_step) {
      if (running > (uint64_t)INT32_MAX) {
        free(host_offsets);
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto done;
      }
      host_offsets[time_step] = (int32_t)running;
      uint32_t active = 0;
      for (uint32_t batch = 0; batch < B; ++batch) {
        if (x->sequence_lengths[batch] > (int32_t)time_step)
          ++active;
      }
      running += active;
    }
    if (running > (uint64_t)INT32_MAX) {
      free(host_offsets);
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    CUresult result = cuMemcpyHtoD_v2((CUdeviceptr)packed_offsets,
                                      host_offsets,
                                      (size_t)T * sizeof(int32_t));
    free(host_offsets);
    if (result != CUDA_SUCCESS) {
      status = rnn_bwd_map_driver_error(result);
      goto done;
    }
    if (dy_pointer) {
      nvk_cudnn_rnn_cells_pack_f32_params unpack_params = {0};
      unpack_params.src = (uint64_t)(uintptr_t)dy_pointer;
      unpack_params.dst = (uint64_t)(uintptr_t)dy_stage;
      unpack_params.lengths = (uint64_t)(uintptr_t)lengths;
      unpack_params.offsets = (uint64_t)(uintptr_t)packed_offsets;
      unpack_params.max_sequence_length = T;
      unpack_params.batch_size = B;
      unpack_params.vector_size = H * dirs;
      status = rnn_cells_bwd_launch(kernels, kernel_unpack, &unpack_params,
                                    (uint64_t)T * B * H * dirs,
                                    (CUstream)stream);
      if (status != CUDNN_STATUS_SUCCESS)
        goto done;
    } else {
      result = cuMemsetD8Async((CUdeviceptr)dy_stage, 0,
                               (size_t)T * B * H * dirs * data_element_size,
                               (CUstream)stream);
      if (result != CUDA_SUCCESS) {
        status = rnn_bwd_map_driver_error(result);
        goto done;
      }
    }
  }

  const void *dy_layer = packed ? (const void *)dy_stage : dy_pointer;
  bool toggle = false;
  for (int32_t layer_signed = (int32_t)layers - 1; layer_signed >= 0;
       --layer_signed) {
    const uint32_t layer = (uint32_t)layer_signed;
    const uint32_t feature = layer == 0 ? I : H * dirs;
    uint8_t *target_bytes = NULL;
    if (layer == 0) {
      target_bytes = packed ? dx_stage : (uint8_t *)dx_pointer;
    } else {
      target_bytes = toggle ? buffer1 : buffer0;
      toggle = !toggle;
    }
    CUresult result = cuMemsetD8Async(
        (CUdeviceptr)(uintptr_t)target_bytes, 0,
        (size_t)T * B * feature * data_element_size, (CUstream)stream);
    if (result != CUDA_SUCCESS) {
      status = rnn_bwd_map_driver_error(result);
      goto done;
    }
    for (uint32_t dir = 0; dir < dirs; ++dir) {
      const uint32_t pseudo = layer * dirs + dir;
      uint64_t layer_weight_offset = 0;
      if (nvk_cudnn_rnn_cells_layer_weight_offset(
              mode, I, H, layers, dirs, pseudo,
              &layer_weight_offset) != 0) {
        status = CUDNN_STATUS_BAD_PARAM;
        goto done;
      }
      const uint64_t layer_weights =
          (uint64_t)((uintptr_t)weight_space +
                     (uintptr_t)(layer_weight_offset * data_element_size));
      const uint64_t hx_offset = (uint64_t)pseudo * h_state.layer_stride *
                                 (uint64_t)data_element_size;
      const uint64_t cx_offset = (uint64_t)pseudo * c_state.layer_stride *
                                 (uint64_t)data_element_size;
      const uint64_t dhy_pointer_value =
          dhy_pointer
              ? (uint64_t)((uintptr_t)dhy_pointer + (uintptr_t)hx_offset)
              : 0;
      const uint64_t dhx_pointer_value =
          dhx_pointer
              ? (uint64_t)((uintptr_t)dhx_pointer + (uintptr_t)hx_offset)
              : 0;
      const uint64_t dcy_pointer_value =
          (has_cells && dcy_pointer)
              ? (uint64_t)((uintptr_t)dcy_pointer + (uintptr_t)cx_offset)
              : 0;
      const uint64_t dcx_pointer_value =
          (has_cells && dcx_pointer)
              ? (uint64_t)((uintptr_t)dcx_pointer + (uintptr_t)cx_offset)
              : 0;
      const uint64_t cx_pointer_value =
          (has_cells && cx_pointer)
              ? (uint64_t)((uintptr_t)cx_pointer + (uintptr_t)cx_offset)
              : 0;
      const uint64_t hx_pointer_value =
          hx_pointer
              ? (uint64_t)((uintptr_t)hx_pointer + (uintptr_t)hx_offset)
              : 0;
      const uint64_t hidden_base =
          hidden_values_base + (uint64_t)pseudo * per_pseudo * sizeof(float);
      const uint64_t gate_base =
          gate_slots > 0
              ? gate_values_base +
                    (uint64_t)pseudo * gate_slots * per_pseudo * sizeof(float)
              : 0;
      const uint64_t cell_base =
          has_cells
              ? cell_values_base +
                    (uint64_t)pseudo * per_pseudo * sizeof(float)
              : 0;
      const uint64_t gate_delta =
          (uint64_t)((uintptr_t)rsv + rl.gate_deltas_offset) +
          (uint64_t)pseudo * (2u * gate_count) * per_pseudo * sizeof(float);
      result = cuMemsetD32Async((CUdeviceptr)(uintptr_t)dh_carry, 0,
                                (size_t)B * H, (CUstream)stream);
      if (result != CUDA_SUCCESS) {
        status = rnn_bwd_map_driver_error(result);
        goto done;
      }
      if (has_cells) {
        result = cuMemsetD32Async((CUdeviceptr)(uintptr_t)dc_carry, 0,
                                  (size_t)B * H, (CUstream)stream);
        if (result != CUDA_SUCCESS) {
          status = rnn_bwd_map_driver_error(result);
          goto done;
        }
      }
      for (uint32_t step_index = 0; step_index < T; ++step_index) {
        const uint32_t time =
            dir == 0u ? (T - 1u - step_index) : step_index;
        nvk_cudnn_rnn_cells_backward_delta_f32_params delta = {0};
        delta.dy = dy_layer ? (uint64_t)(uintptr_t)dy_layer : 0;
        delta.dhy = dhy_pointer_value;
        delta.dcy = dcy_pointer_value;
        delta.cx = cx_pointer_value;
        delta.hx = hx_pointer_value;
        delta.dh_carry = (uint64_t)(uintptr_t)dh_carry;
        delta.dc_carry = (uint64_t)(uintptr_t)dc_carry;
        delta.gate_delta = gate_delta;
        delta.hidden_base = hidden_base;
        delta.gate_base = gate_base;
        delta.cell_base = cell_base;
        delta.lengths = (uint64_t)(uintptr_t)lengths;
        delta.time = time;
        delta.max_sequence_length = T;
        delta.batch_size = B;
        delta.input_size = I;
        delta.hidden_size = H;
        delta.mode = mode;
        delta.direction = dir;
        delta.num_directions = dirs;
        delta.dhy_batch_stride = h_state.batch_stride;
        delta.dhy_hidden_stride = h_state.hidden_stride;
        delta.dcy_batch_stride = has_cells ? c_state.batch_stride : 0u;
        delta.dcy_hidden_stride = has_cells ? c_state.hidden_stride : 0u;
        delta.cx_batch_stride = has_cells ? c_state.batch_stride : 0u;
        delta.cx_hidden_stride = has_cells ? c_state.hidden_stride : 0u;
        delta.hx_batch_stride = h_state.batch_stride;
        delta.hx_hidden_stride = h_state.hidden_stride;
        status = rnn_cells_bwd_launch(kernels, kernel_delta, &delta,
                                      (uint64_t)B * H, (CUstream)stream);
        if (status != CUDNN_STATUS_SUCCESS)
          goto done;

        nvk_cudnn_rnn_cells_backward_recurrent_f32_params recurrent = {0};
        recurrent.layer_weights = layer_weights;
        recurrent.gate_delta = gate_delta;
        recurrent.dh_carry = (uint64_t)(uintptr_t)dh_carry;
        recurrent.lengths = (uint64_t)(uintptr_t)lengths;
        recurrent.time = time;
        recurrent.max_sequence_length = T;
        recurrent.batch_size = B;
        recurrent.input_size = feature;
        recurrent.hidden_size = H;
        recurrent.mode = mode;
        recurrent.direction = dir;
        recurrent.reserved0 = 0;
        status = rnn_cells_bwd_launch(kernels, kernel_recurrent,
                                      &recurrent, (uint64_t)B * H,
                                      (CUstream)stream);
        if (status != CUDNN_STATUS_SUCCESS)
          goto done;

        nvk_cudnn_rnn_cells_backward_input_f32_params input = {0};
        input.layer_weights = layer_weights;
        input.gate_delta = gate_delta;
        input.target = (uint64_t)(uintptr_t)target_bytes;
        input.lengths = (uint64_t)(uintptr_t)lengths;
        input.time = time;
        input.max_sequence_length = T;
        input.batch_size = B;
        input.hidden_size = H;
        input.mode = mode;
        input.feature_size = feature;
        input.direction = dir;
        input.reserved0 = 0;
        status = rnn_cells_bwd_launch(kernels, kernel_input, &input,
                                      (uint64_t)B * feature,
                                      (CUstream)stream);
        if (status != CUDNN_STATUS_SUCCESS)
          goto done;
      }
      nvk_cudnn_rnn_cells_backward_finish_f32_params finish = {0};
      finish.dh_carry = (uint64_t)(uintptr_t)dh_carry;
      finish.dc_carry = (uint64_t)(uintptr_t)dc_carry;
      finish.dhx = dhx_pointer_value;
      finish.dcx = dcx_pointer_value;
      finish.dhy = dhy_pointer_value;
      finish.dcy = dcy_pointer_value;
      finish.lengths = (uint64_t)(uintptr_t)lengths;
      finish.batch_size = B;
      finish.hidden_size = H;
      finish.mode = mode;
      finish.max_sequence_length = T;
      finish.dhx_batch_stride = h_state.batch_stride;
      finish.dhx_hidden_stride = h_state.hidden_stride;
      finish.dcx_batch_stride = has_cells ? c_state.batch_stride : 0u;
      finish.dcx_hidden_stride = has_cells ? c_state.hidden_stride : 0u;
      finish.dhy_batch_stride = h_state.batch_stride;
      finish.dhy_hidden_stride = h_state.hidden_stride;
      finish.dcy_batch_stride = has_cells ? c_state.batch_stride : 0u;
      finish.dcy_hidden_stride = has_cells ? c_state.hidden_stride : 0u;
      status = rnn_cells_bwd_launch(kernels, kernel_finish, &finish,
                                    (uint64_t)B * H, (CUstream)stream);
      if (status != CUDNN_STATUS_SUCCESS)
        goto done;
    }
    if (layer > 0)
      dy_layer = (const void *)target_bytes;
  }
  if (packed) {
    nvk_cudnn_rnn_cells_pack_f32_params pack_params = {0};
    pack_params.src = (uint64_t)(uintptr_t)dx_stage;
    pack_params.dst = (uint64_t)(uintptr_t)dx_pointer;
    pack_params.lengths = (uint64_t)(uintptr_t)lengths;
    pack_params.offsets = (uint64_t)(uintptr_t)packed_offsets;
    pack_params.max_sequence_length = T;
    pack_params.batch_size = B;
    pack_params.vector_size = I;
    status = rnn_cells_bwd_launch(kernels, kernel_pack, &pack_params,
                                  (uint64_t)T * B * I, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = CUDNN_STATUS_SUCCESS;
done:
  return status;
}

static cudnnStatus_t rnn_bwd_cells_weights(
    cudnnHandle_t handle, const rnn_bwd_descriptor_info *rnn,
    cudnnWgradMode_t add_grad, const int32_t device_sequence_lengths[],
    const rnn_bwd_data_info *x, const rnn_bwd_data_info *y,
    const void *x_pointer, cudnnTensorDescriptor_t h_desc,
    const void *hx_pointer, const void *y_pointer, size_t weight_space_size,
    void *dweight_space, size_t work_space_size, void *work_space,
    size_t reserve_space_size, void *reserve_space) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  rnn_bwd_state_info h_state;
  rnn_cells_bwd_module_cache *kernels = NULL;
  size_t required_weight_bytes = 0;
  size_t required_reserve_bytes = 0;
  size_t required_workspace_bytes = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  cudaStream_t stream = NULL;
  memset(&h_state, 0, sizeof(h_state));

  if (!rnn || !x || !y)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (!rnn_bwd_cells_mode_supported(rnn->cell_mode))
    return CUDNN_STATUS_NOT_SUPPORTED;
  const uint32_t mode = (uint32_t)rnn->cell_mode;
  const uint32_t dirs = rnn_bwd_direction_count(rnn->direction_mode);
  const uint32_t layers = (uint32_t)rnn->num_layers;
  const uint32_t pseudo_layers = layers * dirs;
  const uint32_t gate_count = nvk_cudnn_rnn_cells_gate_count(mode);
  const size_t data_element_size = rnn_bwd_element_size(rnn->data_type);
  const bool add = add_grad == CUDNN_WGRAD_MODE_ADD;
  const bool packed = x->layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED;

  status = rnn_bwd_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!h_desc) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  status = rnn_bwd_read_state_info(h_desc, x->batch_size, rnn->hidden_size,
                                   (int)pseudo_layers, rnn->data_type,
                                   &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_sizes(rnn, x, &required_weight_bytes,
                         &required_reserve_bytes, &required_workspace_bytes,
                         &input_elements, &output_elements, &state_elements);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_weight_bytes ||
      reserve_space_size < required_reserve_bytes ||
      (packed && work_space_size < required_workspace_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!x_pointer || !y_pointer || !dweight_space || !reserve_space ||
      (packed && !work_space)) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  size_t input_bytes = (size_t)input_elements * data_element_size;
  size_t output_bytes = (size_t)output_elements * data_element_size;
  if (packed) {
    /* The packed buffers hold only sum(lengths) rows instead of T * B. */
    uint64_t rows = 0;
    for (int batch = 0; batch < x->batch_size; ++batch)
      rows += (uint64_t)x->sequence_lengths[batch];
    const uint64_t packed_input =
        rows * (uint64_t)rnn->input_size * data_element_size;
    const uint64_t packed_output = rows * (uint64_t)rnn->hidden_size *
                                   (uint64_t)dirs * data_element_size;
    if (packed_input > SIZE_MAX || packed_output > SIZE_MAX) {
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    input_bytes = (size_t)packed_input;
    output_bytes = (size_t)packed_output;
  }
  status = rnn_bwd_validate_device_pointer(x_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(dweight_space,
                                           required_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(reserve_space,
                                           required_reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_bwd_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  const size_t lengths_bytes = (size_t)x->batch_size * sizeof(int32_t);
  if (device_sequence_lengths) {
    if (((uintptr_t)device_sequence_lengths & (sizeof(int32_t) - 1u)) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths, lengths_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (work_space) {
    const size_t check_size =
        work_space_size < required_workspace_bytes ? work_space_size
                                                   : required_workspace_bytes;
    if (check_size) {
      status = rnn_bwd_validate_device_pointer(work_space, check_size);
      if (status != CUDNN_STATUS_SUCCESS)
        goto done;
    }
  } else if (work_space_size) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (rnn_bwd_overlap(dweight_space, required_weight_bytes, x_pointer,
                      input_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, y_pointer,
                      output_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, hx_pointer,
                      h_state.span_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, work_space,
                      work_space_size)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = rnn_cells_bwd_ensure_kernels(&kernels);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const bool use_f16 = rnn->data_type == CUDNN_DATA_HALF;
  if (use_f16 && !kernels->f16_ready) {
    status = CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
    goto done;
  }
  CUfunction kernel_wgrad_ih =
      use_f16 ? kernels->wgrad_ih_f16 : kernels->wgrad_ih;
  CUfunction kernel_wgrad_hh =
      use_f16 ? kernels->wgrad_hh_f16 : kernels->wgrad_hh;
  CUfunction kernel_wgrad_bias =
      use_f16 ? kernels->wgrad_bias_f16 : kernels->wgrad_bias;
  if (packed &&
      !(use_f16 ? kernels->packed_f16_ready : kernels->packed_ready)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
    goto done;
  }
  CUfunction kernel_unpack = use_f16 ? kernels->unpack_f16 : kernels->unpack;
  const uint32_t T = (uint32_t)x->max_sequence_length;
  const uint32_t B = (uint32_t)x->batch_size;
  const uint32_t I = (uint32_t)rnn->input_size;
  const uint32_t H = (uint32_t)rnn->hidden_size;
  const uint64_t per_pseudo = (uint64_t)T * B * H;
  nvk_cudnn_rnn_cells_training_reserve_v1 rl;
  if (nvk_cudnn_rnn_cells_training_reserve_layout(T, B, I, H, layers, dirs,
                                                  mode, &rl) != 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  uint8_t *const rsv = (uint8_t *)reserve_space;
  uint8_t *const dweight_bytes = (uint8_t *)dweight_space;
  const int32_t *const lengths =
      (const int32_t *)(rsv + rl.lengths_offset);
  const uint64_t hidden_values_base =
      (uint64_t)(uintptr_t)rsv + rl.hidden_values_offset;
  const uint64_t gate_deltas_base =
      (uint64_t)(uintptr_t)rsv + rl.gate_deltas_offset;

  uint8_t *x_stage = NULL;
  if (packed) {
    nvk_cudnn_rnn_cells_workspace_v1 ws_layout;
    if (nvk_cudnn_rnn_cells_workspace_layout(T, B, H, layers, dirs, mode,
                                             &ws_layout) != 0) {
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    uint64_t x_stage_offset = 0, y_stage_offset = 0, offsets_offset = 0;
    uint64_t stage_total = 0;
    if (nvk_cudnn_rnn_cells_packed_workspace_layout(
            T, B, I, H, dirs, (uint32_t)data_element_size, &x_stage_offset,
            &y_stage_offset, &offsets_offset, &stage_total) != 0) {
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    uint8_t *const work_bytes = (uint8_t *)work_space;
    const uint64_t stage_base = ws_layout.total_bytes;
    x_stage = work_bytes + stage_base + x_stage_offset;
    int32_t *const packed_offsets =
        (int32_t *)(work_bytes + stage_base + offsets_offset);
    int32_t *host_offsets = (int32_t *)malloc((size_t)T * sizeof(int32_t));
    if (!host_offsets) {
      status = CUDNN_STATUS_ALLOC_FAILED;
      goto done;
    }
    uint64_t running = 0;
    for (uint32_t time_step = 0; time_step < T; ++time_step) {
      if (running > (uint64_t)INT32_MAX) {
        free(host_offsets);
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto done;
      }
      host_offsets[time_step] = (int32_t)running;
      uint32_t active = 0;
      for (uint32_t batch = 0; batch < B; ++batch) {
        if (x->sequence_lengths[batch] > (int32_t)time_step)
          ++active;
      }
      running += active;
    }
    if (running > (uint64_t)INT32_MAX) {
      free(host_offsets);
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    CUresult result = cuMemcpyHtoD_v2((CUdeviceptr)packed_offsets,
                                      host_offsets,
                                      (size_t)T * sizeof(int32_t));
    free(host_offsets);
    if (result != CUDA_SUCCESS) {
      status = rnn_bwd_map_driver_error(result);
      goto done;
    }
    nvk_cudnn_rnn_cells_pack_f32_params unpack_params = {0};
    unpack_params.src = (uint64_t)(uintptr_t)x_pointer;
    unpack_params.dst = (uint64_t)(uintptr_t)x_stage;
    unpack_params.lengths = (uint64_t)(uintptr_t)lengths;
    unpack_params.offsets = (uint64_t)(uintptr_t)packed_offsets;
    unpack_params.max_sequence_length = T;
    unpack_params.batch_size = B;
    unpack_params.vector_size = I;
    status = rnn_cells_bwd_launch(kernels, kernel_unpack, &unpack_params,
                                  (uint64_t)T * B * I, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  for (uint32_t pseudo = 0; pseudo < pseudo_layers; ++pseudo) {
    const uint32_t layer = pseudo / dirs;
    const uint32_t dir = pseudo % dirs;
    const uint32_t feature = layer == 0 ? I : H * dirs;
    uint64_t layer_weight_offset = 0;
    if (nvk_cudnn_rnn_cells_layer_weight_offset(
            mode, I, H, layers, dirs, pseudo, &layer_weight_offset) != 0) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    const uint64_t layer_dweight =
        (uint64_t)((uintptr_t)dweight_bytes +
                   (uintptr_t)(layer_weight_offset * data_element_size));
    const uint64_t dgate_base =
        gate_deltas_base +
        (uint64_t)pseudo * (2u * gate_count) * per_pseudo * sizeof(float);
    const uint64_t hidden_base =
        hidden_values_base + (uint64_t)pseudo * per_pseudo * sizeof(float);
    uint64_t prev_hidden0 = 0;
    uint64_t prev_hidden1 = 0;
    if (layer > 0) {
      const uint32_t prev_base = (layer - 1) * dirs;
      prev_hidden0 =
          hidden_values_base +
          (uint64_t)(prev_base + 0u) * per_pseudo * sizeof(float);
      if (dirs > 1u)
        prev_hidden1 =
            hidden_values_base +
            (uint64_t)(prev_base + 1u) * per_pseudo * sizeof(float);
    }
    nvk_cudnn_rnn_cells_wgrad_ih_f32_params wgrad_ih = {0};
    wgrad_ih.layer_dweight = layer_dweight;
    wgrad_ih.dgate_base = dgate_base;
    wgrad_ih.x =
        layer == 0
            ? (uint64_t)(uintptr_t)(packed ? (const void *)x_stage : x_pointer)
            : 0;
    wgrad_ih.prev_hidden0 = prev_hidden0;
    wgrad_ih.prev_hidden1 = prev_hidden1;
    wgrad_ih.lengths = (uint64_t)(uintptr_t)lengths;
    wgrad_ih.max_sequence_length = T;
    wgrad_ih.batch_size = B;
    wgrad_ih.input_size = feature;
    wgrad_ih.hidden_size = H;
    wgrad_ih.mode = mode;
    wgrad_ih.feature_size = feature;
    wgrad_ih.gate_count = gate_count;
    wgrad_ih.use_prev = layer == 0 ? 0u : 1u;
    wgrad_ih.num_directions = dirs;
    wgrad_ih.add_grad = add ? 1u : 0u;
    wgrad_ih.reserved0 = 0;
    wgrad_ih.reserved1 = 0;
    status = rnn_cells_bwd_launch(
        kernels, kernel_wgrad_ih, &wgrad_ih,
        (uint64_t)gate_count * H * feature, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    const uint64_t hx_value =
        hx_pointer
            ? (uint64_t)((uintptr_t)hx_pointer +
                         (uint64_t)pseudo * h_state.layer_stride *
                             (uint64_t)data_element_size)
            : 0;
    nvk_cudnn_rnn_cells_wgrad_hh_f32_params wgrad_hh = {0};
    wgrad_hh.layer_dweight = layer_dweight;
    wgrad_hh.dgate_base = dgate_base;
    wgrad_hh.hidden_base = hidden_base;
    wgrad_hh.hx = hx_value;
    wgrad_hh.lengths = (uint64_t)(uintptr_t)lengths;
    wgrad_hh.max_sequence_length = T;
    wgrad_hh.batch_size = B;
    wgrad_hh.input_size = feature;
    wgrad_hh.hidden_size = H;
    wgrad_hh.mode = mode;
    wgrad_hh.direction = dir;
    wgrad_hh.gate_count = gate_count;
    wgrad_hh.add_grad = add ? 1u : 0u;
    wgrad_hh.hx_batch_stride = h_state.batch_stride;
    wgrad_hh.hx_hidden_stride = h_state.hidden_stride;
    wgrad_hh.reserved0 = 0;
    wgrad_hh.reserved1 = 0;
    status = rnn_cells_bwd_launch(
        kernels, kernel_wgrad_hh, &wgrad_hh,
        (uint64_t)gate_count * H * H, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    nvk_cudnn_rnn_cells_wgrad_bias_f32_params wgrad_bias = {0};
    wgrad_bias.layer_dweight = layer_dweight;
    wgrad_bias.dgate_base = dgate_base;
    wgrad_bias.lengths = (uint64_t)(uintptr_t)lengths;
    wgrad_bias.max_sequence_length = T;
    wgrad_bias.batch_size = B;
    wgrad_bias.input_size = feature;
    wgrad_bias.hidden_size = H;
    wgrad_bias.mode = mode;
    wgrad_bias.gate_count = gate_count;
    wgrad_bias.add_grad = add ? 1u : 0u;
    wgrad_bias.reserved0 = 0;
    status = rnn_cells_bwd_launch(
        kernels, kernel_wgrad_bias, &wgrad_bias,
        (uint64_t)2u * gate_count * H, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = CUDNN_STATUS_SUCCESS;
done:
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnRNNBackwardData_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    const int32_t device_sequence_lengths[], cudnnRNNDataDescriptor_t y_desc,
    const void *y_pointer, const void *dy_pointer,
    cudnnRNNDataDescriptor_t x_desc, void *dx_pointer,
    cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    const void *dhy_pointer, void *dhx_pointer,
    cudnnTensorDescriptor_t c_desc, const void *cx_pointer,
    const void *dcy_pointer, void *dcx_pointer, size_t weight_space_size,
    const void *weight_space, size_t work_space_size, void *work_space,
    size_t reserve_space_size, void *reserve_space) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  rnn_bwd_descriptor_info rnn;
  rnn_bwd_data_info x;
  rnn_bwd_data_info y;
  rnn_bwd_state_info h_state;
  rnn_bwd_state_info c_state;
  rnn_bwd_module_cache *kernels = NULL;
  size_t required_weight_bytes = 0;
  size_t required_reserve_bytes = 0;
  size_t required_workspace_bytes = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  cudaStream_t stream = NULL;
  bool x_ready = false;
  bool y_ready = false;
  memset(&x, 0, sizeof(x));
  memset(&y, 0, sizeof(y));

  status = rnn_bwd_validate_common(
      handle, rnn_desc, device_sequence_lengths, x_desc, y_desc, &rnn, &x, &y,
      &stream, &x_ready, &y_ready);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rnn_bwd_uses_cells(&rnn, x.layout)) {
    status = rnn_bwd_cells_data(
        handle, &rnn, device_sequence_lengths, &x, &y, y_pointer, dy_pointer,
        dx_pointer, h_desc, hx_pointer, dhy_pointer, dhx_pointer, c_desc,
        cx_pointer, dcy_pointer, dcx_pointer, weight_space_size, weight_space,
        work_space_size, work_space, reserve_space_size, reserve_space);
    goto done;
  }
  if (rnn.cell_mode == CUDNN_RNN_TANH) {
    status = nvk_cudnn_rnn_tanh_backward_data_v8(
        handle, rnn_desc, device_sequence_lengths, y_desc, y_pointer,
        dy_pointer, x_desc, dx_pointer, h_desc, hx_pointer, dhy_pointer,
        dhx_pointer, c_desc, cx_pointer, dcy_pointer, dcx_pointer,
        weight_space_size, weight_space, work_space_size, work_space,
        reserve_space_size, reserve_space);
    goto done;
  }
  status = rnn_bwd_read_state_info(h_desc, x.batch_size, rnn.hidden_size, 1,
                                  CUDNN_DATA_FLOAT, &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_read_state_info(c_desc, x.batch_size, rnn.hidden_size, 1,
                                  CUDNN_DATA_FLOAT, &c_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_sizes(&rnn, &x, &required_weight_bytes,
                         &required_reserve_bytes, &required_workspace_bytes,
                         &input_elements, &output_elements, &state_elements);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_weight_bytes ||
      reserve_space_size < required_reserve_bytes ||
      work_space_size < required_workspace_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!y_pointer || !dx_pointer || !weight_space || !work_space ||
      !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  const size_t input_bytes = (size_t)input_elements * sizeof(float);
  const size_t output_bytes = (size_t)output_elements * sizeof(float);
  status = rnn_bwd_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (dy_pointer) {
    status = rnn_bwd_validate_device_pointer(dy_pointer, output_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = rnn_bwd_validate_device_pointer(dx_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(weight_space,
                                            required_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(work_space,
                                            required_workspace_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(reserve_space,
                                            required_reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_bwd_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhy_pointer) {
    status = rnn_bwd_validate_device_pointer(dhy_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhx_pointer) {
    status = rnn_bwd_validate_device_pointer(dhx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (cx_pointer) {
    status = rnn_bwd_validate_device_pointer(cx_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dcy_pointer) {
    status = rnn_bwd_validate_device_pointer(dcy_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dcx_pointer) {
    status = rnn_bwd_validate_device_pointer(dcx_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (device_sequence_lengths) {
    if (((uintptr_t)device_sequence_lengths &
         (sizeof(int32_t) - 1u)) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths,
        (size_t)x.batch_size * sizeof(int32_t));
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  if (rnn_bwd_overlap(dx_pointer, input_bytes, dy_pointer, output_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, y_pointer, output_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, work_space,
                      required_workspace_bytes) ||
      rnn_bwd_overlap(dx_pointer, input_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(work_space, required_workspace_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(work_space, required_workspace_bytes, weight_space,
                      required_weight_bytes) ||
      rnn_bwd_overlap(reserve_space, required_reserve_bytes, weight_space,
                      required_weight_bytes) ||
      rnn_bwd_overlap(dhx_pointer, h_state.span_bytes, dcx_pointer,
                      c_state.span_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = rnn_bwd_ensure_kernels(&kernels);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  const uint64_t batch_hidden = state_elements;
  nvk_cudnn_rnn_lstm_training_workspace_v1 workspace_layout;
  if (nvk_cudnn_rnn_lstm_training_workspace_layout(
          (uint32_t)x.batch_size, (uint32_t)rnn.hidden_size,
          &workspace_layout) != 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  float *const dh0 = (float *)((uint8_t *)work_space +
                               workspace_layout.dh_initial_offset);
  float *const dh1 = (float *)((uint8_t *)work_space +
                               workspace_layout.dh_previous_offset);
  float *const dc0 = (float *)((uint8_t *)work_space +
                               workspace_layout.dc_initial_offset);
  float *const dc1 = (float *)((uint8_t *)work_space +
                               workspace_layout.dc_previous_offset);
  nvk_cudnn_rnn_lstm_backward_init_f32_params init = {
      (uint64_t)(uintptr_t)dhy_pointer,
      (uint64_t)(uintptr_t)dcy_pointer,
      (uint64_t)(uintptr_t)dh0,
      (uint64_t)(uintptr_t)dc0,
      (uint32_t)x.batch_size,
      (uint32_t)rnn.hidden_size,
      h_state.batch_stride,
      h_state.hidden_stride,
      c_state.batch_stride,
      c_state.hidden_stride};
  status = rnn_bwd_launch(kernels, kernels->init, &init, batch_hidden,
                          (CUstream)stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  float *dh_carry = dh0;
  float *dh_previous = dh1;
  float *dc_carry = dc0;
  float *dc_previous = dc1;
  for (int32_t reverse = x.max_sequence_length; reverse > 0; --reverse) {
    const uint32_t time = (uint32_t)(reverse - 1);
    nvk_cudnn_rnn_lstm_backward_gate_f32_params gate = {
        (uint64_t)(uintptr_t)reserve_space,
        (uint64_t)(uintptr_t)dy_pointer,
        (uint64_t)(uintptr_t)dh_carry,
        (uint64_t)(uintptr_t)dc_carry,
        (uint64_t)(uintptr_t)dc_previous,
        (uint64_t)(uintptr_t)cx_pointer,
        (uint64_t)(uintptr_t)device_sequence_lengths,
        time,
        (uint32_t)x.max_sequence_length,
        (uint32_t)x.batch_size,
        (uint32_t)rnn.input_size,
        (uint32_t)rnn.hidden_size,
        0,
        c_state.batch_stride,
        c_state.hidden_stride};
    status = rnn_bwd_launch(kernels, kernels->gate, &gate, batch_hidden,
                            (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    nvk_cudnn_rnn_lstm_backward_recurrent_f32_params recurrent = {
        (uint64_t)(uintptr_t)reserve_space,
        (uint64_t)(uintptr_t)weight_space,
        (uint64_t)(uintptr_t)dh_carry,
        (uint64_t)(uintptr_t)dh_previous,
        (uint64_t)(uintptr_t)device_sequence_lengths,
        time,
        (uint32_t)x.max_sequence_length,
        (uint32_t)x.batch_size,
        (uint32_t)rnn.input_size,
        (uint32_t)rnn.hidden_size};
    status = rnn_bwd_launch(kernels, kernels->recurrent, &recurrent,
                            batch_hidden, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;

    nvk_cudnn_rnn_lstm_backward_input_f32_params input = {
        (uint64_t)(uintptr_t)reserve_space,
        (uint64_t)(uintptr_t)weight_space,
        (uint64_t)(uintptr_t)dx_pointer,
        (uint64_t)(uintptr_t)device_sequence_lengths,
        time,
        (uint32_t)x.max_sequence_length,
        (uint32_t)x.batch_size,
        (uint32_t)rnn.input_size,
        (uint32_t)rnn.hidden_size};
    status = rnn_bwd_launch(kernels, kernels->input, &input,
                            (uint64_t)x.batch_size *
                                (uint32_t)rnn.input_size,
                            (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    float *swap = dh_carry;
    dh_carry = dh_previous;
    dh_previous = swap;
    swap = dc_carry;
    dc_carry = dc_previous;
    dc_previous = swap;
  }

  nvk_cudnn_rnn_lstm_backward_finish_f32_params finish = {
      (uint64_t)(uintptr_t)reserve_space,
      (uint64_t)(uintptr_t)dh_carry,
      (uint64_t)(uintptr_t)dc_carry,
      (uint64_t)(uintptr_t)dhx_pointer,
      (uint64_t)(uintptr_t)dcx_pointer,
      (uint32_t)x.batch_size,
      (uint32_t)rnn.hidden_size,
      h_state.batch_stride,
      h_state.hidden_stride,
      c_state.batch_stride,
      c_state.hidden_stride,
      0};
  status = rnn_bwd_launch(kernels, kernels->finish, &finish, batch_hidden,
                          (CUstream)stream);

done:
  if (x_ready)
    rnn_bwd_free_data_info(&x);
  if (y_ready)
    rnn_bwd_free_data_info(&y);
  return rnn_bwd_record(status, "cudnnRNNBackwardData_v8");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnRNNBackwardWeights_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    cudnnWgradMode_t add_grad, const int32_t device_sequence_lengths[],
    cudnnRNNDataDescriptor_t x_desc, const void *x_pointer,
    cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    cudnnRNNDataDescriptor_t y_desc, const void *y_pointer,
    size_t weight_space_size, void *dweight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  rnn_bwd_descriptor_info rnn;
  rnn_bwd_data_info x;
  rnn_bwd_data_info y;
  rnn_bwd_state_info h_state;
  rnn_bwd_module_cache *kernels = NULL;
  size_t required_weight_bytes = 0;
  size_t required_reserve_bytes = 0;
  size_t required_workspace_bytes = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  cudaStream_t stream = NULL;
  bool x_ready = false;
  bool y_ready = false;
  memset(&x, 0, sizeof(x));
  memset(&y, 0, sizeof(y));

  if (add_grad != CUDNN_WGRAD_MODE_ADD && add_grad != CUDNN_WGRAD_MODE_SET) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = rnn_bwd_validate_common(
      handle, rnn_desc, device_sequence_lengths, x_desc, y_desc, &rnn, &x, &y,
      &stream, &x_ready, &y_ready);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rnn_bwd_uses_cells(&rnn, x.layout)) {
    status = rnn_bwd_cells_weights(
        handle, &rnn, add_grad, device_sequence_lengths, &x, &y, x_pointer,
        h_desc, hx_pointer, y_pointer, weight_space_size, dweight_space,
        work_space_size, work_space, reserve_space_size, reserve_space);
    goto done;
  }
  if (rnn.cell_mode == CUDNN_RNN_TANH) {
    status = nvk_cudnn_rnn_tanh_backward_weights_v8(
        handle, rnn_desc, add_grad, device_sequence_lengths, x_desc,
        x_pointer, h_desc, hx_pointer, y_desc, y_pointer,
        weight_space_size, dweight_space, work_space_size, work_space,
        reserve_space_size, reserve_space);
    goto done;
  }
  status = rnn_bwd_read_state_info(h_desc, x.batch_size, rnn.hidden_size, 1,
                                  CUDNN_DATA_FLOAT, &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_sizes(&rnn, &x, &required_weight_bytes,
                         &required_reserve_bytes, &required_workspace_bytes,
                         &input_elements, &output_elements, &state_elements);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_weight_bytes ||
      reserve_space_size < required_reserve_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!x_pointer || !y_pointer || !dweight_space || !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  const size_t input_bytes = (size_t)input_elements * sizeof(float);
  const size_t output_bytes = (size_t)output_elements * sizeof(float);
  status = rnn_bwd_validate_device_pointer(x_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(dweight_space,
                                            required_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_bwd_validate_device_pointer(reserve_space,
                                            required_reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_bwd_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (device_sequence_lengths) {
    if (((uintptr_t)device_sequence_lengths &
         (sizeof(int32_t) - 1u)) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths,
        (size_t)x.batch_size * sizeof(int32_t));
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (work_space) {
    status = rnn_bwd_validate_device_pointer(
        work_space, work_space_size < required_workspace_bytes
                        ? work_space_size
                        : required_workspace_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  } else if (work_space_size) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (rnn_bwd_overlap(dweight_space, required_weight_bytes, x_pointer,
                      input_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, y_pointer,
                      output_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, hx_pointer,
                      h_state.span_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, reserve_space,
                      required_reserve_bytes) ||
      rnn_bwd_overlap(dweight_space, required_weight_bytes, work_space,
                      work_space_size)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = rnn_bwd_ensure_kernels(&kernels);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const uint64_t weight_elements = required_weight_bytes / sizeof(float);
  nvk_cudnn_rnn_lstm_backward_wgrad_f32_params params = {
      (uint64_t)(uintptr_t)reserve_space,
      (uint64_t)(uintptr_t)x_pointer,
      (uint64_t)(uintptr_t)y_pointer,
      (uint64_t)(uintptr_t)hx_pointer,
      (uint64_t)(uintptr_t)device_sequence_lengths,
      (uint64_t)(uintptr_t)dweight_space,
      (uint32_t)x.max_sequence_length,
      (uint32_t)x.batch_size,
      (uint32_t)rnn.input_size,
      (uint32_t)rnn.hidden_size,
      h_state.batch_stride,
      h_state.hidden_stride,
      weight_elements,
      (uint32_t)add_grad,
      0};
  status = rnn_bwd_launch(kernels, kernels->wgrad, &params, weight_elements,
                          (CUstream)stream);

done:
  if (x_ready)
    rnn_bwd_free_data_info(&x);
  if (y_ready)
    rnn_bwd_free_data_info(&y);
  return rnn_bwd_record(status, "cudnnRNNBackwardWeights_v8");
}
