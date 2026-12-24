#define _DARWIN_C_SOURCE 1
#include "cubin_elf.h"

#include "cublaslt_internal.h"
#include "cublaslt_overlap.h"
#include "kernels/cublaslt/gemm_abi.h"

#include <dlfcn.h>

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* NVK_CUBLASLT_ROUTE_TABLE=1: 按 (route,m,n,k,batch,a_type,c_type,epi) 聚合调用次数，
 * 进程退出时按次数降序打印。拿真实形状分布，不靠猜。 */
struct nvk_route_entry {
  unsigned m, n, k, batch, a_type, c_type, epi;
  int tiled;
  unsigned long calls;
};
static struct nvk_route_entry g_route_table[256];
static unsigned g_route_used;

static int
route_table_on(void)
{
  static int value = -1;
  if (value < 0) {
    const char *text = getenv("NVK_CUBLASLT_ROUTE_TABLE");
    value = text && text[0] && strcmp(text, "0") != 0;
  }
  return value;
}

static void
route_table_add(int tiled, unsigned m, unsigned n, unsigned k, unsigned batch,
                unsigned a_type, unsigned c_type, unsigned epi)
{
  for (unsigned i = 0; i < g_route_used; ++i) {
    struct nvk_route_entry *e = &g_route_table[i];
    if (e->tiled == tiled && e->m == m && e->n == n && e->k == k &&
        e->batch == batch && e->a_type == a_type && e->c_type == c_type &&
        e->epi == epi) {
      e->calls++;
      return;
    }
  }
  if (g_route_used >= sizeof(g_route_table) / sizeof(g_route_table[0]))
    return;
  struct nvk_route_entry *e = &g_route_table[g_route_used++];
  e->tiled = tiled;
  e->m = m; e->n = n; e->k = k; e->batch = batch;
  e->a_type = a_type; e->c_type = c_type; e->epi = epi;
  e->calls = 1;
}

__attribute__((destructor)) static void
route_table_dump(void)
{
  if (!route_table_on() || g_route_used == 0)
    return;
  for (unsigned i = 1; i < g_route_used; ++i) {
    struct nvk_route_entry key = g_route_table[i];
    unsigned j = i;
    while (j > 0 && g_route_table[j - 1].calls < key.calls) {
      g_route_table[j] = g_route_table[j - 1];
      --j;
    }
    g_route_table[j] = key;
  }
  unsigned long total = 0;
  for (unsigned i = 0; i < g_route_used; ++i)
    total += g_route_table[i].calls;
  fprintf(stderr, "[routetable] %lu calls, %u shapes\n", total, g_route_used);
  for (unsigned i = 0; i < g_route_used; ++i) {
    const struct nvk_route_entry *e = &g_route_table[i];
    fprintf(stderr, "[routetable] %6lu x %-7s m=%u n=%u k=%u batch=%u a=%u c=%u epi=%u\n",
            e->calls, e->tiled ? "TILED" : "GENERIC", e->m, e->n, e->k,
            e->batch, e->a_type, e->c_type, e->epi);
  }
}

#define CUBLASLT_GEMM_CUBIN_ENV "NVK_CUBLASLT_GEMM_CUBIN"
#define CUBLASLT_GEMM_KERNEL_NAME "nvk_cublaslt_gemm"
/* Optional shared-memory tiled entry from the same cubin (128x128 tile,
 * 8-deep k, 8x8 accumulators per thread, 256 threads). */
#define CUBLASLT_GEMM_TILED_KERNEL_NAME "nvk_cublaslt_gemm_tiled"
#define CUBLASLT_GEMM_TILED_TILE_M 128u
#define CUBLASLT_GEMM_TILED_TILE_N 128u
#define CUBLASLT_GEMM_TILED_BLOCK 256u
#define CUBLASLT_GEMM_HMMA_KERNEL_NAME "nvk_cublaslt_gemm_hmma"
/* 与 kernels/cublaslt/gemm_hmma.cu 的 hmma_tile_body_wide 一致：256 行 × 128 列、
 * 8x4 warp = 1024 线程。此前 host 按 128x128/512 发射，相邻 128 行块互相覆盖，
 * 表现为「每隔一个 128 列块全错」，fp16 linear 因此整体失真。 */
#define CUBLASLT_GEMM_HMMA_TILE_M 128u
#define CUBLASLT_GEMM_HMMA_TILE_N 128u
#define CUBLASLT_GEMM_HMMA_BLOCK 512u
#define CUBLASLT_GEMM_CUBIN_FILE "gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
#define CUBLASLT_GEMM_HMMA64_KERNEL_NAME "nvk_cublaslt_gemm_hmma64"
/* The 128x64 entry ships as its own image: two entries with different static
 * shared sizes in one module make the driver bind shared for one of them and
 * the other overruns as soon as four CTAs are resident. */
#define CUBLASLT_GEMM64_CUBIN_FILE "gemm64.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
#define CUBLASLT_GEMM_HMMA64_TILE_N 64u
#define CUBLASLT_GEMM_HMMA64_BLOCK 256u
/* Wide tile only pays off once grid.y still covers the SMs.
 * 2070S Max-Q f16 narrow-N sweep: 128x64 beats 128x128 at n=64/128
 * (1024x64x512: 0.249 ms vs 0.375 ms), n=512 ties, so keep threshold 1024. */
#define CUBLASLT_GEMM_HMMA_WIDE_MIN_N 1024u
/* Third tier: 256x128 tile, 1024 threads, ships as its own image
 * (30 KiB static shared). Only pays off once n is large enough that
 * grid.y keeps every SM fed; measured on 1536x96120x384 (+9% TF). */
#define CUBLASLT_GEMM_BIG_CUBIN_FILE "gemm_big.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
#define CUBLASLT_GEMM_HMMA_BIG_KERNEL_NAME "nvk_cublaslt_gemm_hmma"
#define CUBLASLT_GEMM_HMMA_BIG_TILE_M 256u
#define CUBLASLT_GEMM_HMMA_BIG_TILE_N 128u
#define CUBLASLT_GEMM_HMMA_BIG_BLOCK 1024u
#define CUBLASLT_GEMM_HMMA_BIG_MIN_N 4096u
#define CUBLASLT_GEMM_BLOCK_SIZE 128u
#define CUBLASLT_ALGORITHM_MAGIC UINT64_C(0x4e564b4c544d4d31)
#define CUBLASLT_ALGORITHM_ID UINT64_C(1)

struct LtGemmPlan {
  nvk_cublaslt_matmul_snapshot snapshot;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t batch_count;
  uint32_t a_type;
  uint32_t b_type;
  uint32_t c_type;
  uint32_t d_type;
  uint32_t bias_type;
  uint64_t a_row_stride;
  uint64_t a_col_stride;
  uint64_t a_batch_stride;
  uint64_t b_row_stride;
  uint64_t b_col_stride;
  uint64_t b_batch_stride;
  uint64_t c_row_stride;
  uint64_t c_col_stride;
  uint64_t c_batch_stride;
  uint64_t d_row_stride;
  uint64_t d_col_stride;
  uint64_t d_batch_stride;
  uint64_t bias_batch_stride;
  uint64_t a_matrix_span;
  uint64_t b_matrix_span;
  uint64_t c_matrix_span;
  uint64_t d_matrix_span;
  size_t a_bytes;
  size_t b_bytes;
  size_t c_bytes;
  size_t d_bytes;
  size_t bias_bytes;
  size_t a_element_size;
  size_t b_element_size;
  size_t c_element_size;
  size_t d_element_size;
  size_t bias_element_size;
  uint64_t output_elements;
  uint32_t grid_x;
  float alpha;
  float beta;
  bool read_inputs;
  bool read_c;
  bool read_bias;
};

static bool
checked_add_u64(uint64_t a, uint64_t b, uint64_t *result)
{
  if (!result || b > UINT64_MAX - a)
    return false;
  *result = a + b;
  return true;
}

static bool
checked_mul_u64(uint64_t a, uint64_t b, uint64_t *result)
{
  if (!result || (a != 0 && b > UINT64_MAX / a))
    return false;
  *result = a * b;
  return true;
}

static bool
checked_bytes(uint64_t elements, size_t element_size, size_t *bytes_out)
{
  uint64_t bytes;
  if (!bytes_out || !checked_mul_u64(elements, (uint64_t)element_size, &bytes))
    return false;
#if SIZE_MAX < UINT64_MAX
  if (bytes > SIZE_MAX)
    return false;
#endif
  *bytes_out = (size_t)bytes;
  return true;
}

static cublasStatus_t
map_driver_error(CUresult result)
{
  switch (result) {
  case CUDA_SUCCESS:
    return CUBLAS_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUBLAS_STATUS_ALLOC_FAILED;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CUBLAS_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_NOT_SUPPORTED:
    return CUBLAS_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_INVALID_IMAGE:
  case CUDA_ERROR_INVALID_PTX:
    return CUBLAS_STATUS_ARCH_MISMATCH;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_INVALID_DEVICE:
  case CUDA_ERROR_FILE_NOT_FOUND:
  case CUDA_ERROR_NOT_FOUND:
    return CUBLAS_STATUS_INVALID_VALUE;
  default:
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

static bool
type_info(cudaDataType type, uint32_t *kernel_type, size_t *element_size)
{
  if (!kernel_type || !element_size)
    return false;
  switch (type) {
  case CUDA_R_32F:
    *kernel_type = NVK_CUBLASLT_TYPE_F32;
    *element_size = sizeof(float);
    return true;
  case CUDA_R_16F:
    *kernel_type = NVK_CUBLASLT_TYPE_F16;
    *element_size = sizeof(uint16_t);
    return true;
  case CUDA_R_16BF:
    *kernel_type = NVK_CUBLASLT_TYPE_BF16;
    *element_size = sizeof(uint16_t);
    return true;
  default:
    return false;
  }
}

static bool
convert_dimension(uint64_t value, uint32_t *converted)
{
  if (!converted || value > UINT32_MAX)
    return false;
  *converted = (uint32_t)value;
  return true;
}

static bool
logical_strides(const nvk_cublaslt_matrix_snapshot *layout,
                bool transpose,
                bool allow_zero_ld,
                uint64_t *row_stride,
                uint64_t *column_stride)
{
  uint64_t row;
  uint64_t column;
  if (!layout || !row_stride || !column_stride || layout->ld < 0)
    return false;

  if (layout->order == CUBLASLT_ORDER_COL) {
    if (layout->ld == 0) {
      if (!allow_zero_ld)
        return false;
      row = 1;
      column = 0;
    } else {
      if ((uint64_t)layout->ld < layout->rows)
        return false;
      row = 1;
      column = (uint64_t)layout->ld;
    }
  } else if (layout->order == CUBLASLT_ORDER_ROW) {
    if (layout->ld == 0) {
      if (!allow_zero_ld)
        return false;
      row = 0;
      column = 1;
    } else {
      if ((uint64_t)layout->ld < layout->cols)
        return false;
      row = (uint64_t)layout->ld;
      column = 1;
    }
  } else {
    return false;
  }

  if (transpose) {
    uint64_t temporary = row;
    row = column;
    column = temporary;
  }
  *row_stride = row;
  *column_stride = column;
  return true;
}

static bool
matrix_span_elements(uint64_t rows,
                     uint64_t columns,
                     uint64_t row_stride,
                     uint64_t column_stride,
                     uint64_t *span_out)
{
  uint64_t row_offset;
  uint64_t column_offset;
  uint64_t last;
  if (!span_out || rows == 0 || columns == 0 ||
      !checked_mul_u64(rows - 1, row_stride, &row_offset) ||
      !checked_mul_u64(columns - 1, column_stride, &column_offset) ||
      !checked_add_u64(row_offset, column_offset, &last) ||
      !checked_add_u64(last, 1, span_out))
    return false;
  return true;
}

static bool
batched_span_bytes(uint64_t matrix_span,
                   uint32_t batch_count,
                   uint64_t batch_stride,
                   size_t element_size,
                   size_t *bytes_out)
{
  uint64_t batch_offset = 0;
  uint64_t elements;
  if (!bytes_out || matrix_span == 0 || batch_count == 0 ||
      (batch_count > 1 &&
       !checked_mul_u64((uint64_t)(batch_count - 1), batch_stride,
                        &batch_offset)) ||
      !checked_add_u64(batch_offset, matrix_span, &elements) ||
      !checked_bytes(elements, element_size, bytes_out))
    return false;
  return true;
}

static bool
output_batches_overlap(const struct LtGemmPlan *plan)
{
  uint64_t inner;
  uint64_t outer;
  uint64_t leading_dimension;

  if (!plan || plan->batch_count <= 1)
    return false;
  const nvk_cublaslt_matrix_snapshot *d = &plan->snapshot.d;
  inner = d->order == CUBLASLT_ORDER_COL ? plan->m : plan->n;
  outer = d->order == CUBLASLT_ORDER_COL ? plan->n : plan->m;
  leading_dimension = (uint64_t)d->ld;
  return nvk_cublaslt_output_batches_overlap_geometry(
      inner, outer, leading_dimension, plan->d_batch_stride,
      plan->batch_count);
}

static bool
layout_batch_stride(const nvk_cublaslt_matrix_snapshot *layout,
                    uint32_t output_batch_count,
                    bool allow_single_broadcast,
                    uint64_t *batch_stride)
{
  if (!layout || !batch_stride || layout->batch_count <= 0 ||
      layout->batch_stride < 0)
    return false;
  if (allow_single_broadcast && layout->batch_count == 1) {
    *batch_stride = 0;
    return true;
  }
  if ((uint32_t)layout->batch_count != output_batch_count)
    return false;
  *batch_stride = (uint64_t)layout->batch_stride;
  return true;
}

static cublasStatus_t
build_plan(const nvk_cublaslt_matmul_snapshot *snapshot,
           struct LtGemmPlan *plan)
{
  bool transpose_a;
  bool transpose_b;
  uint64_t a_m;
  uint64_t a_k;
  uint64_t b_k;
  uint64_t b_n;
  uint64_t output_elements;
  uint64_t output_blocks;
  uint64_t bias_elements = 0;
  uint32_t grid_x;
  int grid_limit = 0;
  CUdevice device = 0;
  CUresult driver_result;

  if (!snapshot || !plan)
    return CUBLAS_STATUS_INVALID_VALUE;
  memset(plan, 0, sizeof(*plan));
  plan->snapshot = *snapshot;

  /* No kernel applies A/B scale pointers yet: never compute without them. */
  if (snapshot->has_scale_pointers)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (snapshot->compute_type != CUBLAS_COMPUTE_32F ||
      snapshot->scale_type != CUDA_R_32F ||
      snapshot->pointer_mode != CUBLASLT_POINTER_MODE_HOST)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (snapshot->epilogue != CUBLASLT_EPILOGUE_DEFAULT &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_RELU &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_BIAS &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_RELU_BIAS &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_GELU &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_GELU_BIAS)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if ((snapshot->transa != CUBLAS_OP_N &&
       snapshot->transa != CUBLAS_OP_T &&
       snapshot->transa != CUBLAS_OP_C) ||
      (snapshot->transb != CUBLAS_OP_N &&
       snapshot->transb != CUBLAS_OP_T &&
       snapshot->transb != CUBLAS_OP_C))
    return CUBLAS_STATUS_INVALID_VALUE;

  if ((snapshot->transa == CUBLAS_OP_C ||
       snapshot->transb == CUBLAS_OP_C) &&
      (snapshot->a.order != snapshot->b.order ||
       snapshot->a.order != snapshot->c.order ||
       snapshot->a.order != snapshot->d.order))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (!type_info(snapshot->a.type, &plan->a_type, &plan->a_element_size) ||
      !type_info(snapshot->b.type, &plan->b_type, &plan->b_element_size) ||
      !type_info(snapshot->c.type, &plan->c_type, &plan->c_element_size) ||
      !type_info(snapshot->d.type, &plan->d_type, &plan->d_element_size))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  /* cuBLASLt's regular ROW/COL type table requires A and B to share a type,
   * C and D to share a type, and permits C/D to be either the input type or
   * FP32. FP32 inputs only have the FP32 output tuple. */
  if (snapshot->a.type != snapshot->b.type ||
      snapshot->c.type != snapshot->d.type)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if ((snapshot->a.type == CUDA_R_32F &&
       snapshot->d.type != CUDA_R_32F) ||
      (snapshot->a.type != CUDA_R_32F &&
       snapshot->d.type != snapshot->a.type &&
       snapshot->d.type != CUDA_R_32F))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (snapshot->a.rows == 0 || snapshot->a.cols == 0 ||
      snapshot->b.rows == 0 || snapshot->b.cols == 0 ||
      snapshot->c.rows == 0 || snapshot->c.cols == 0 ||
      snapshot->d.rows == 0 || snapshot->d.cols == 0 ||
      snapshot->d.batch_count <= 0 ||
      snapshot->c.batch_count != snapshot->d.batch_count ||
      snapshot->c.order != snapshot->d.order ||
      snapshot->c.rows != snapshot->d.rows ||
      snapshot->c.cols != snapshot->d.cols)
    return CUBLAS_STATUS_INVALID_VALUE;

  transpose_a = snapshot->transa != CUBLAS_OP_N;
  transpose_b = snapshot->transb != CUBLAS_OP_N;
  a_m = transpose_a ? snapshot->a.cols : snapshot->a.rows;
  a_k = transpose_a ? snapshot->a.rows : snapshot->a.cols;
  b_k = transpose_b ? snapshot->b.cols : snapshot->b.rows;
  b_n = transpose_b ? snapshot->b.rows : snapshot->b.cols;
  if (a_k != b_k || snapshot->d.rows != a_m || snapshot->d.cols != b_n ||
      !convert_dimension(a_m, &plan->m) ||
      !convert_dimension(b_n, &plan->n) ||
      !convert_dimension(a_k, &plan->k))
    return CUBLAS_STATUS_INVALID_VALUE;
  plan->batch_count = (uint32_t)snapshot->d.batch_count;
  plan->read_bias = snapshot->epilogue == CUBLASLT_EPILOGUE_BIAS ||
                    snapshot->epilogue == CUBLASLT_EPILOGUE_RELU_BIAS ||
                    snapshot->epilogue == CUBLASLT_EPILOGUE_GELU_BIAS;
  if (plan->read_bias) {
    cudaDataType bias_data_type = snapshot->bias_data_type == -1
                                      ? snapshot->d.type
                                      : (cudaDataType)snapshot->bias_data_type;
    uint64_t bias_batch_prefix;
    if (!snapshot->bias_pointer)
      return CUBLAS_STATUS_INVALID_VALUE;
    if (!type_info(bias_data_type, &plan->bias_type,
                   &plan->bias_element_size))
      return CUBLAS_STATUS_NOT_SUPPORTED;
    plan->bias_batch_stride = (uint64_t)snapshot->bias_batch_stride;
    if (!checked_mul_u64((uint64_t)(plan->batch_count - 1u),
                         plan->bias_batch_stride, &bias_batch_prefix) ||
        !checked_add_u64(bias_batch_prefix, plan->m, &bias_elements) ||
        !checked_bytes(bias_elements, plan->bias_element_size,
                       &plan->bias_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
  }

  plan->read_inputs = plan->k != 0;
  plan->output_elements = (uint64_t)plan->m * plan->n;
  if (!checked_mul_u64(plan->output_elements, plan->batch_count,
                       &output_elements))
    return CUBLAS_STATUS_INVALID_VALUE;
  plan->output_elements = output_elements;

  if (!logical_strides(&snapshot->a, transpose_a, false,
                       &plan->a_row_stride, &plan->a_col_stride) ||
      !logical_strides(&snapshot->b, transpose_b, false,
                       &plan->b_row_stride, &plan->b_col_stride) ||
      !logical_strides(&snapshot->c, false, true,
                       &plan->c_row_stride, &plan->c_col_stride) ||
      !logical_strides(&snapshot->d, false, false,
                       &plan->d_row_stride, &plan->d_col_stride))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (!layout_batch_stride(&snapshot->a, plan->batch_count, true,
                           &plan->a_batch_stride) ||
      !layout_batch_stride(&snapshot->b, plan->batch_count, true,
                           &plan->b_batch_stride) ||
      !layout_batch_stride(&snapshot->c, plan->batch_count, false,
                           &plan->c_batch_stride) ||
      !layout_batch_stride(&snapshot->d, plan->batch_count, false,
                           &plan->d_batch_stride))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->batch_count > 1 && plan->d_batch_stride == 0)
    return CUBLAS_STATUS_INVALID_VALUE;

  if (!matrix_span_elements(plan->m, plan->k, plan->a_row_stride,
                            plan->a_col_stride, &plan->a_matrix_span) ||
      !matrix_span_elements(plan->k, plan->n, plan->b_row_stride,
                            plan->b_col_stride, &plan->b_matrix_span) ||
      !matrix_span_elements(plan->m, plan->n, plan->c_row_stride,
                            plan->c_col_stride, &plan->c_matrix_span) ||
      !matrix_span_elements(plan->m, plan->n, plan->d_row_stride,
                            plan->d_col_stride, &plan->d_matrix_span))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (!batched_span_bytes(plan->a_matrix_span, plan->batch_count,
                          plan->a_batch_stride, plan->a_element_size,
                          &plan->a_bytes) ||
      !batched_span_bytes(plan->b_matrix_span, plan->batch_count,
                          plan->b_batch_stride, plan->b_element_size,
                          &plan->b_bytes) ||
      !batched_span_bytes(plan->c_matrix_span, plan->batch_count,
                          plan->c_batch_stride, plan->c_element_size,
                          &plan->c_bytes) ||
      !batched_span_bytes(plan->d_matrix_span, plan->batch_count,
                          plan->d_batch_stride, plan->d_element_size,
                          &plan->d_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;

  /* Check active row/column spans, allowing batches interleaved through
   * padding when their actual output elements remain disjoint. */
  if (output_batches_overlap(plan))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->output_elements == 0)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  output_blocks = plan->output_elements / CUBLASLT_GEMM_BLOCK_SIZE +
                  (plan->output_elements % CUBLASLT_GEMM_BLOCK_SIZE != 0);
  if (output_blocks > UINT32_MAX)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  grid_x = (uint32_t)output_blocks;
  driver_result = cuCtxGetDevice(&device);
  if (driver_result != CUDA_SUCCESS)
    return map_driver_error(driver_result);
  driver_result = cuDeviceGetAttribute(&grid_limit,
                                      CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                      device);
  if (driver_result != CUDA_SUCCESS)
    return map_driver_error(driver_result);
  if (grid_limit <= 0 || grid_x > (uint32_t)grid_limit)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  plan->grid_x = grid_x;
  return CUBLAS_STATUS_SUCCESS;
}

static bool
device_range_contains(CUdeviceptr pointer, size_t bytes)
{
  CUdeviceptr allocation_base = 0;
  size_t allocation_size = 0;
  CUresult result;
  uint64_t offset;

  if (!pointer || bytes == 0)
    return false;
  result = cuMemGetAddressRange_v2(&allocation_base, &allocation_size, pointer);
  if (result != CUDA_SUCCESS || pointer < allocation_base)
    return false;
  offset = pointer - allocation_base;
#if SIZE_MAX < UINT64_MAX
  if (offset > SIZE_MAX)
    return false;
#endif
  return (size_t)offset <= allocation_size &&
         bytes <= allocation_size - (size_t)offset;
}

static bool
aligned_pointer(const void *pointer, size_t element_size)
{
  return pointer && element_size != 0 &&
         ((uintptr_t)pointer % element_size) == 0;
}

static bool
ranges_overlap(CUdeviceptr a, size_t a_bytes, CUdeviceptr b, size_t b_bytes)
{
  uint64_t a_end;
  uint64_t b_end;
  if (a_bytes == 0 || b_bytes == 0 || !a || !b)
    return false;
  if (!checked_add_u64(a, (uint64_t)a_bytes, &a_end) ||
      !checked_add_u64(b, (uint64_t)b_bytes, &b_end))
    return true;
  return a < b_end && b < a_end;
}

static cublasStatus_t
validate_workspace(void *workspace, size_t workspace_size)
{
  if (workspace_size == 0)
    return CUBLAS_STATUS_SUCCESS;
  if (!workspace || !aligned_pointer(workspace, 256u) ||
      !device_range_contains((CUdeviceptr)(uintptr_t)workspace,
                             workspace_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_addresses(const struct LtGemmPlan *plan,
                   const void *a_pointer,
                   const void *b_pointer,
                   const void *c_pointer,
                   const void *bias_pointer,
                   void *d_pointer,
                   bool in_place)
{
  CUdeviceptr a = (CUdeviceptr)(uintptr_t)a_pointer;
  CUdeviceptr b = (CUdeviceptr)(uintptr_t)b_pointer;
  CUdeviceptr c = (CUdeviceptr)(uintptr_t)c_pointer;
  CUdeviceptr bias = (CUdeviceptr)(uintptr_t)bias_pointer;
  CUdeviceptr d = (CUdeviceptr)(uintptr_t)d_pointer;

  if (!plan || !d_pointer ||
      !aligned_pointer(d_pointer, plan->d_element_size) ||
      !device_range_contains(d, plan->d_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->read_inputs) {
    if (!a_pointer || !b_pointer ||
        !aligned_pointer(a_pointer, plan->a_element_size) ||
        !aligned_pointer(b_pointer, plan->b_element_size) ||
        !device_range_contains(a, plan->a_bytes) ||
        !device_range_contains(b, plan->b_bytes) ||
        ranges_overlap(a, plan->a_bytes, d, plan->d_bytes) ||
        ranges_overlap(b, plan->b_bytes, d, plan->d_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
  }

  if (c_pointer && !in_place &&
      ranges_overlap(c, plan->c_bytes, d, plan->d_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->read_c) {
    if (!c_pointer ||
        !aligned_pointer(c_pointer, plan->c_element_size) ||
        !device_range_contains(c, plan->c_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
    if (in_place) {
      if (c != d || plan->c_bytes != plan->d_bytes)
        return CUBLAS_STATUS_INVALID_VALUE;
    }
  } else if (in_place && plan->c_bytes != plan->d_bytes) {
    /* In-place layout identity remains required even when beta is zero. */
    return CUBLAS_STATUS_INVALID_VALUE;
  }

  if (plan->read_bias &&
      (!bias_pointer ||
       !aligned_pointer(bias_pointer, plan->bias_element_size) ||
       !device_range_contains(bias, plan->bias_bytes) ||
       ranges_overlap(bias, plan->bias_bytes, d, plan->d_bytes)))
    return CUBLAS_STATUS_INVALID_VALUE;

  return CUBLAS_STATUS_SUCCESS;
}

static bool
find_kernel_path(const char *file_name, char *path, size_t capacity)
{
  const char *override = getenv(CUBLASLT_GEMM_CUBIN_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cublasLtMatmul, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const directories[] = {
      "../kernels/cublaslt/",
      "../cuda/kernels/cublaslt/",
      "kernels/cublaslt/",
      "../share/nvk-cuda/kernels/cublaslt/"};
  for (size_t index = 0; index < sizeof(directories) / sizeof(directories[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s%s", library_path,
                          directories[index], file_name);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void unlock_mutex_cleanup(pthread_mutex_t **mutex)
{
  if (mutex && *mutex)
    (void)pthread_mutex_unlock(*mutex);
}

static void release_handle_lease_cleanup(struct cublasLtContext **state)
{
  if (state && *state) {
    nvk_cublaslt_release_handle(*state);
    *state = NULL;
  }
}

static cublasStatus_t
ensure_kernel(struct cublasLtContext *state, CUfunction *function_out)
{
  char path[PATH_MAX];
  CUmodule module = NULL;
  CUfunction function = NULL;
  CUresult result;

  if (!state || !function_out)
    return CUBLAS_STATUS_INVALID_VALUE;
  pthread_mutex_t *kernel_mutex __attribute__((cleanup(unlock_mutex_cleanup))) =
      NULL;
  if (pthread_mutex_lock(&state->kernel_mutex) != 0)
    return CUBLAS_STATUS_INTERNAL_ERROR;
  kernel_mutex = &state->kernel_mutex;
  if (state->matmul_module && state->matmul_function) {
    *function_out = state->matmul_function;
    return CUBLAS_STATUS_SUCCESS;
  }
  if (state->matmul_module || state->matmul_function ||
      state->matmul_module64 || state->matmul_module_big) {
    if (state->matmul_module_big) {
      result = cuModuleUnload(state->matmul_module_big);
      if (result != CUDA_SUCCESS)
        return map_driver_error(result);
      state->matmul_module_big = NULL;
    }
    if (state->matmul_module64) {
      result = cuModuleUnload(state->matmul_module64);
      if (result != CUDA_SUCCESS)
        return map_driver_error(result);
      state->matmul_module64 = NULL;
      state->matmul_module_big = NULL;
    }
    if (state->matmul_module) {
      result = cuModuleUnload(state->matmul_module);
      if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    }
    state->matmul_module = NULL;
    state->matmul_function = NULL;
    state->matmul_function_tiled = NULL;
    state->matmul_function_hmma = NULL;
    state->matmul_function_hmma64 = NULL;
    state->matmul_function_hmma_big = NULL;
  }
  if (!find_kernel_path(CUBLASLT_GEMM_CUBIN_FILE, path, sizeof(path)))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  result = cuModuleLoad(&module, path);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  result = cuModuleGetFunction(&function, module, CUBLASLT_GEMM_KERNEL_NAME);
  if (result != CUDA_SUCCESS) {
    CUresult unload_result = cuModuleUnload(module);
    if (unload_result != CUDA_SUCCESS) {
      state->matmul_module = module;
      state->matmul_function = NULL;
      return map_driver_error(unload_result);
    }
    return map_driver_error(result);
  }
  state->matmul_module = module;
  state->matmul_function = function;
  {
    const char *until = getenv("NVK_CUBLASLT_UNTILED");
    const char *nohmma = getenv("NVK_CUBLASLT_NOHMMA");
    CUfunction tiled = NULL;
    state->matmul_function_tiled = NULL;
    state->matmul_function_hmma = NULL;
    state->matmul_function_hmma64 = NULL;
    state->matmul_function_hmma_big = NULL;
    if (!(until && until[0] && strcmp(until, "0") != 0) &&
        cuModuleGetFunction(&tiled, module,
                            CUBLASLT_GEMM_TILED_KERNEL_NAME) == CUDA_SUCCESS)
      state->matmul_function_tiled = tiled;
    if (!(nohmma && nohmma[0] && strcmp(nohmma, "0") != 0)) {
      CUfunction hmma = NULL;
      if (cuModuleGetFunction(&hmma, module,
                              CUBLASLT_GEMM_HMMA_KERNEL_NAME) == CUDA_SUCCESS)
        state->matmul_function_hmma = hmma;
      /* The 128x64 tile lives in its own image; a missing file just keeps the
       * wide tile for every shape. */
      char path64[PATH_MAX];
      CUmodule module64 = NULL;
      CUfunction hmma64 = NULL;
      if (find_kernel_path(CUBLASLT_GEMM64_CUBIN_FILE, path64, sizeof(path64)) &&
          cuModuleLoad(&module64, path64) == CUDA_SUCCESS &&
          cuModuleGetFunction(&hmma64, module64,
                              CUBLASLT_GEMM_HMMA64_KERNEL_NAME) == CUDA_SUCCESS) {
        state->matmul_module64 = module64;
        state->matmul_function_hmma64 = hmma64;
      } else if (module64) {
        (void)cuModuleUnload(module64);
      }
      /* Third tier, own image; absent file just leaves the two-tier path. */
      {
        char path_big[PATH_MAX];
        CUmodule module_big = NULL;
        CUfunction hmma_big = NULL;
        if (find_kernel_path(CUBLASLT_GEMM_BIG_CUBIN_FILE, path_big,
                             sizeof(path_big)) &&
            cuModuleLoad(&module_big, path_big) == CUDA_SUCCESS &&
            cuModuleGetFunction(&hmma_big, module_big,
                                CUBLASLT_GEMM_HMMA_BIG_KERNEL_NAME) ==
                CUDA_SUCCESS) {
          state->matmul_module_big = module_big;
          state->matmul_function_hmma_big = hmma_big;
        } else if (module_big) {
          (void)cuModuleUnload(module_big);
        }
      }
    }
  }
  *function_out = function;
  return CUBLAS_STATUS_SUCCESS;
}

static bool
algorithm_is_supported(const cublasLtMatmulAlgo_t *algorithm)
{
  if (!algorithm || algorithm->data[0] != CUBLASLT_ALGORITHM_MAGIC ||
      algorithm->data[1] != CUBLASLT_ALGORITHM_ID)
    return false;
  for (size_t index = 2; index < 8; ++index)
    if (algorithm->data[index] != 0)
      return false;
  return true;
}

static void
initialize_algorithm(cublasLtMatmulAlgo_t *algorithm)
{
  memset(algorithm, 0, sizeof(*algorithm));
  algorithm->data[0] = CUBLASLT_ALGORITHM_MAGIC;
  algorithm->data[1] = CUBLASLT_ALGORITHM_ID;
}

static cublasStatus_t
validate_alignment_preference(const nvk_cublaslt_matmul_snapshot *snapshot,
                              const struct LtGemmPlan *plan)
{
  if (snapshot->min_alignment_a_bytes < plan->a_element_size ||
      snapshot->min_alignment_b_bytes < plan->b_element_size ||
      snapshot->min_alignment_c_bytes < plan->c_element_size ||
      snapshot->min_alignment_d_bytes < plan->d_element_size)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
prepare_snapshot(cublasLtHandle_t handle,
                 cublasLtMatmulDesc_t operation,
                 cublasLtMatrixLayout_t a,
                 cublasLtMatrixLayout_t b,
                 cublasLtMatrixLayout_t c,
                 cublasLtMatrixLayout_t d,
                 cublasLtMatmulPreference_t preference,
                 nvk_cublaslt_matmul_snapshot *snapshot,
                 struct LtGemmPlan *plan,
                 struct cublasLtContext **state_lease)
{
  if (!state_lease)
    return CUBLAS_STATUS_INVALID_VALUE;
  *state_lease = NULL;
  if (!c)
    c = d;
  cublasStatus_t status = nvk_cublaslt_snapshot_matmul(
      handle, operation, a, b, c, d, preference, snapshot, state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = build_plan(snapshot, plan);
  if (status != CUBLAS_STATUS_SUCCESS) {
    nvk_cublaslt_release_handle(*state_lease);
    *state_lease = NULL;
  }
  return status;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle,
                               cublasLtMatmulDesc_t operationDesc,
                               cublasLtMatrixLayout_t Adesc,
                               cublasLtMatrixLayout_t Bdesc,
                               cublasLtMatrixLayout_t Cdesc,
                               cublasLtMatrixLayout_t Ddesc,
                               cublasLtMatmulPreference_t preference,
                               int requestedAlgoCount,
                               cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
                               int *returnAlgoCount)
{
  nvk_cublaslt_matmul_snapshot snapshot;
  struct LtGemmPlan plan;
  struct cublasLtContext *state_lease
      __attribute__((cleanup(release_handle_lease_cleanup))) = NULL;
  cublasStatus_t status;
  CUdevice device = 0;
  int multiprocessor_count = 0;

  if (returnAlgoCount)
    *returnAlgoCount = 0;
  if (requestedAlgoCount <= 0 || !heuristicResultsArray || !returnAlgoCount)
    return CUBLAS_STATUS_INVALID_VALUE;

  status = prepare_snapshot(lightHandle, operationDesc, Adesc, Bdesc, Cdesc,
                            Ddesc, preference, &snapshot, &plan,
                            &state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = validate_alignment_preference(&snapshot, &plan);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  CUresult driver_result = cuCtxGetDevice(&device);
  if (driver_result != CUDA_SUCCESS)
    return map_driver_error(driver_result);
  driver_result = cuDeviceGetAttribute(&multiprocessor_count,
                                      CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                      device);
  if (driver_result != CUDA_SUCCESS)
    return map_driver_error(driver_result);
  if (multiprocessor_count <= 0)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  float waves_count = (float)plan.grid_x / (float)multiprocessor_count;
  if (snapshot.max_waves_count > 0.0f &&
      waves_count > snapshot.max_waves_count)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  memset(&heuristicResultsArray[0], 0,
         sizeof(heuristicResultsArray[0]));
  initialize_algorithm(&heuristicResultsArray[0].algo);
  heuristicResultsArray[0].workspaceSize = 0;
  heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
  heuristicResultsArray[0].wavesCount = waves_count;
  *returnAlgoCount = 1;
  return CUBLAS_STATUS_SUCCESS;
}

/* NVK exposes one fixed algorithm (magic + id, no per-launch tuning). The
 * config attributes have canonical values so callers that round-trip a
 * heuristic algorithm through AlgoInit/SetAttribute/GetAttribute (PyTorch's
 * cuBLASLt tunable path) see a consistent, immutable configuration. */
static bool
algo_config_is_canonical(cublasLtMatmulAlgoConfigAttributes_t attribute,
                         const void *buf, size_t sizeInBytes)
{
  switch (attribute) {
  case CUBLASLT_ALGO_CONFIG_TILE_ID:
  case CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME:
  case CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING:
  case CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION:
  case CUBLASLT_ALGO_CONFIG_STAGES_ID:
  case CUBLASLT_ALGO_CONFIG_CLUSTER_SCHEDULING_POLICY: {
    uint32_t value = 0;
    if (sizeInBytes != sizeof(value))
      return false;
    memcpy(&value, buf, sizeof(value));
    return value == 0;
  }
  case CUBLASLT_ALGO_CONFIG_SPLITK_NUM: {
    int32_t value = 0;
    if (sizeInBytes != sizeof(value))
      return false;
    memcpy(&value, buf, sizeof(value));
    return value == 1;
  }
  case CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID:
  case CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID: {
    uint16_t value = 0;
    if (sizeInBytes != sizeof(value))
      return false;
    memcpy(&value, buf, sizeof(value));
    return value == 0;
  }
  default:
    return false;
  }
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoConfigSetAttribute(
    cublasLtMatmulAlgo_t *algo,
    cublasLtMatmulAlgoConfigAttributes_t attribute,
    const void *buf,
    size_t sizeInBytes)
{
  if (!algo || !buf)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (!algorithm_is_supported(algo))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (attribute == CUBLASLT_ALGO_CONFIG_ID)
    return CUBLAS_STATUS_INVALID_VALUE; /* read-only per cuBLASLt */
  /* Accept only the canonical fixed-algorithm configuration; callers such as
   * tela's try_pin_config treat a non-success here as "keep the original
   * candidate". */
  return algo_config_is_canonical(attribute, buf, sizeInBytes)
             ? CUBLAS_STATUS_SUCCESS
             : CUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoConfigGetAttribute(
    const cublasLtMatmulAlgo_t *algo,
    cublasLtMatmulAlgoConfigAttributes_t attribute,
    void *buf,
    size_t sizeInBytes,
    size_t *sizeWritten)
{
  if (!algo || !buf || !sizeWritten)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (!algorithm_is_supported(algo))
    return CUBLAS_STATUS_INVALID_VALUE;

  switch (attribute) {
  case CUBLASLT_ALGO_CONFIG_ID: {
    int32_t value = (int32_t)CUBLASLT_ALGORITHM_ID;
    if (sizeInBytes < sizeof(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(buf, &value, sizeof(value));
    *sizeWritten = sizeof(value);
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_ALGO_CONFIG_TILE_ID:
  case CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME:
  case CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING:
  case CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION:
  case CUBLASLT_ALGO_CONFIG_STAGES_ID:
  case CUBLASLT_ALGO_CONFIG_CLUSTER_SCHEDULING_POLICY: {
    uint32_t value = 0;
    if (sizeInBytes < sizeof(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(buf, &value, sizeof(value));
    *sizeWritten = sizeof(value);
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_ALGO_CONFIG_SPLITK_NUM: {
    int32_t value = 1;
    if (sizeInBytes < sizeof(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(buf, &value, sizeof(value));
    *sizeWritten = sizeof(value);
    return CUBLAS_STATUS_SUCCESS;
  }
  case CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID:
  case CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID: {
    uint16_t value = 0;
    if (sizeInBytes < sizeof(value))
      return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(buf, &value, sizeof(value));
    *sizeWritten = sizeof(value);
    return CUBLAS_STATUS_SUCCESS;
  }
  default:
    return CUBLAS_STATUS_INVALID_VALUE;
  }
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoInit(cublasLtHandle_t lightHandle,
                       cublasComputeType_t computeType,
                       cudaDataType_t scaleType,
                       cudaDataType_t Atype,
                       cudaDataType_t Btype,
                       cudaDataType_t Ctype,
                       cudaDataType_t Dtype,
                       int algoId,
                       cublasLtMatmulAlgo_t *algo)
{
  (void)computeType;
  (void)scaleType;
  (void)Atype;
  (void)Btype;
  (void)Ctype;
  (void)Dtype;
  if (!lightHandle || !algo)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (algoId != (int)CUBLASLT_ALGORITHM_ID)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  initialize_algorithm(algo);
  return CUBLAS_STATUS_SUCCESS;
}

size_t CUBLASWINAPI
cublasLtGetVersion(void)
{
  return (size_t)CUBLAS_VERSION;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoCheck(cublasLtHandle_t lightHandle,
                        cublasLtMatmulDesc_t operationDesc,
                        cublasLtMatrixLayout_t Adesc,
                        cublasLtMatrixLayout_t Bdesc,
                        cublasLtMatrixLayout_t Cdesc,
                        cublasLtMatrixLayout_t Ddesc,
                        const cublasLtMatmulAlgo_t *algo,
                        cublasLtMatmulHeuristicResult_t *result)
{
  nvk_cublaslt_matmul_snapshot snapshot;
  struct LtGemmPlan plan;
  struct cublasLtContext *state_lease
      __attribute__((cleanup(release_handle_lease_cleanup))) = NULL;
  cublasStatus_t status;

  if (!algo || !result)
    return CUBLAS_STATUS_INVALID_VALUE;
  memset(result, 0, sizeof(*result));
  if (!algorithm_is_supported(algo)) {
    /* Check completed: this algorithm is not one this library can run. */
    result->state = CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_SUCCESS;
  }
  /* Mirror cublasLtMatmul's own validation: handle, descriptors, layouts and
   * the shape must all be one the planner accepts. */
  status = prepare_snapshot(lightHandle, operationDesc, Adesc, Bdesc, Cdesc,
                            Ddesc, NULL, &snapshot, &plan, &state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  result->algo = *algo;
  result->workspaceSize = 0;
  result->state = CUBLAS_STATUS_SUCCESS;
  result->wavesCount = 0.0f;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmul(cublasLtHandle_t lightHandle,
               cublasLtMatmulDesc_t computeDesc,
               const void *alpha,
               const void *A,
               cublasLtMatrixLayout_t Adesc,
               const void *B,
               cublasLtMatrixLayout_t Bdesc,
               const void *beta,
               const void *C,
               cublasLtMatrixLayout_t Cdesc,
               void *D,
               cublasLtMatrixLayout_t Ddesc,
               const cublasLtMatmulAlgo_t *algo,
               void *workspace,
               size_t workspaceSizeInBytes,
               cudaStream_t stream)
{
  nvk_cublaslt_matmul_snapshot snapshot;
  struct LtGemmPlan plan;
  struct cublasLtContext *state_lease
      __attribute__((cleanup(release_handle_lease_cleanup))) = NULL;
  nvk_cublaslt_gemm_params parameters;
  void *kernel_parameters[1];
  CUfunction function = NULL;
  CUdeviceptr a_pointer = (CUdeviceptr)(uintptr_t)A;
  CUdeviceptr b_pointer = (CUdeviceptr)(uintptr_t)B;
  CUdeviceptr c_pointer = (CUdeviceptr)(uintptr_t)C;
  CUdeviceptr d_pointer = (CUdeviceptr)(uintptr_t)D;
  cublasLtMatrixLayout_t effective_Cdesc = Cdesc ? Cdesc : Ddesc;
  cublasStatus_t status;
  CUresult driver_result;
  unsigned int stream_flags = 0;
  float alpha_value;
  float beta_value;

  if (!alpha || !beta || !algorithm_is_supported(algo))
    return CUBLAS_STATUS_INVALID_VALUE;

  status = prepare_snapshot(lightHandle, computeDesc, Adesc, Bdesc, Cdesc,
                            Ddesc, NULL, &snapshot, &plan, &state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  if (stream) {
    driver_result = cuStreamGetFlags((CUstream)stream, &stream_flags);
    if (driver_result != CUDA_SUCCESS)
      return map_driver_error(driver_result);
    CUcontext stream_context = NULL;
    driver_result = cuStreamGetCtx((CUstream)stream, &stream_context);
    if (driver_result != CUDA_SUCCESS)
      return map_driver_error(driver_result);
    if (stream_context != snapshot.context)
      return CUBLAS_STATUS_INVALID_VALUE;
  }

  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  plan.alpha = alpha_value;
  plan.beta = beta_value;
  plan.read_inputs = plan.k != 0 && alpha_value != 0.0f;
  plan.read_c = beta_value != 0.0f;

  if (c_pointer == d_pointer && effective_Cdesc != Ddesc)
    return CUBLAS_STATUS_INVALID_VALUE;
  bool in_place = c_pointer == d_pointer;
  status = validate_addresses(&plan, A, B, C, snapshot.bias_pointer, D,
                              in_place);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = validate_workspace(workspace, workspaceSizeInBytes);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  status = ensure_kernel(state_lease, &function);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  memset(&parameters, 0, sizeof(parameters));
  parameters.a = (uint64_t)a_pointer;
  parameters.b = (uint64_t)b_pointer;
  parameters.c = (uint64_t)c_pointer;
  parameters.d = (uint64_t)d_pointer;
  parameters.m = plan.m;
  parameters.n = plan.n;
  parameters.k = plan.k;
  parameters.batch_count = plan.batch_count;
  parameters.a_type = plan.a_type;
  parameters.b_type = plan.b_type;
  parameters.c_type = plan.c_type;
  parameters.d_type = plan.d_type;
  parameters.a_row_stride = plan.a_row_stride;
  parameters.a_col_stride = plan.a_col_stride;
  parameters.a_batch_stride = plan.a_batch_stride;
  parameters.b_row_stride = plan.b_row_stride;
  parameters.b_col_stride = plan.b_col_stride;
  parameters.b_batch_stride = plan.b_batch_stride;
  parameters.c_row_stride = plan.c_row_stride;
  parameters.c_col_stride = plan.c_col_stride;
  parameters.c_batch_stride = plan.c_batch_stride;
  parameters.d_row_stride = plan.d_row_stride;
  parameters.d_col_stride = plan.d_col_stride;
  parameters.d_batch_stride = plan.d_batch_stride;
  parameters.alpha = alpha_value;
  parameters.beta = beta_value;
  parameters.bias = (uint64_t)(uintptr_t)snapshot.bias_pointer;
  parameters.bias_batch_stride = plan.bias_batch_stride;
  parameters.bias_type = plan.bias_type;
  parameters.epilogue = (uint32_t)snapshot.epilogue;
  kernel_parameters[0] = &parameters;

  {
    /* Tiled path: only for epilogues the generator implements (no GELU /
     * aux variants) and for products big enough that a 128x128 tile pays off. */
    const uint32_t tiled_epilogue = (uint32_t)snapshot.epilogue;
    const bool tiled_epilogue_ok =
        tiled_epilogue == CUBLASLT_EPILOGUE_DEFAULT ||
        tiled_epilogue == CUBLASLT_EPILOGUE_RELU ||
        tiled_epilogue == CUBLASLT_EPILOGUE_BIAS ||
        tiled_epilogue == CUBLASLT_EPILOGUE_RELU_BIAS;
    const bool tiled_types_ok = true;
    const bool tiled_shape =
        (uint64_t)plan.m * (uint64_t)plan.n * (uint64_t)plan.k >= 262144u;
    /* Tensor-core path: f16 in, contiguous k on both operands (that is the
     * layout the app's calls hand us), anything f16 C/D, same epilogue set. */
    const bool hmma_types =
        plan.a_type == NVK_GEMM_TYPE_F16 && plan.b_type == NVK_GEMM_TYPE_F16 &&
        (plan.c_type == NVK_GEMM_TYPE_F16 || plan.c_type == NVK_GEMM_TYPE_F32) &&
        (plan.d_type == NVK_GEMM_TYPE_F16 || plan.d_type == NVK_GEMM_TYPE_F32);
    const bool hmma_strides =
        plan.a_col_stride == 1u && plan.a_row_stride != 0u &&
        plan.b_row_stride == 1u && plan.b_col_stride != 0u &&
        (plan.a_row_stride & 7u) == 0u && (plan.b_col_stride & 7u) == 0u &&
        plan.k >= 8u;
    const bool hmma = state_lease->matmul_function_hmma && tiled_epilogue_ok &&
                      hmma_types && hmma_strides && plan.batch_count <= 65535 &&
                      tiled_shape;
    const bool tiled = state_lease->matmul_function_tiled && tiled_epilogue_ok &&
                       tiled_types_ok && plan.batch_count <= 65535 && tiled_shape;
    if (route_table_on())
      route_table_add(tiled, plan.m, plan.n, plan.k, plan.batch_count,
                      plan.a_type, plan.c_type, tiled_epilogue);
    if (hmma) {
      {
        static int hmma_trace = -1;
        if (hmma_trace < 0) {
          const char *e = getenv("NVK_CUBLASLT_HMMA_TRACE");
          hmma_trace = (e && e[0] && strcmp(e, "0") != 0) ? 1 : 0;
        }
        if (hmma_trace)
          fprintf(stderr,
                  "[hmma] m=%llu n=%llu k=%llu batch=%llu as=%llu bs=%llu "
                  "ab=%llu bb=%llu c=%llu d=%llu epi=%llu alpha=%g beta=%g\n",
                  (unsigned long long)plan.m, (unsigned long long)plan.n,
                  (unsigned long long)plan.k,
                  (unsigned long long)plan.batch_count,
                  (unsigned long long)plan.a_row_stride,
                  (unsigned long long)plan.b_col_stride,
                  (unsigned long long)plan.a_type, (unsigned long long)plan.b_type,
                  (unsigned long long)plan.c_type, (unsigned long long)plan.d_type,
                  (unsigned long long)snapshot.epilogue, (double)alpha_value,
                  (double)beta_value);
      }
      const bool wide = state_lease->matmul_function_hmma64 == NULL ||
                        plan.n >= CUBLASLT_GEMM_HMMA_WIDE_MIN_N;
      /* Third tier only for shapes whose grid still fills the SMs: the
       * 256-row tile needs m>=256 and n>=4096 to beat the 128x128 one.
       * It also rounds m up to a multiple of 256, so fall back to the
       * 128-row tile whenever that padding wastes more rows than the
       * 128-row tile's own rounding (m=384: 512 vs 384; m=1152: 1280 vs
       * 1152). */
      const uint64_t big_padded_m =
          ((plan.m + CUBLASLT_GEMM_HMMA_BIG_TILE_M - 1u) /
           CUBLASLT_GEMM_HMMA_BIG_TILE_M) *
          CUBLASLT_GEMM_HMMA_BIG_TILE_M;
      const uint64_t wide_padded_m =
          ((plan.m + CUBLASLT_GEMM_HMMA_TILE_M - 1u) /
           CUBLASLT_GEMM_HMMA_TILE_M) *
          CUBLASLT_GEMM_HMMA_TILE_M;
      const bool big = state_lease->matmul_function_hmma_big != NULL &&
                       plan.n >= CUBLASLT_GEMM_HMMA_BIG_MIN_N &&
                       plan.m >= CUBLASLT_GEMM_HMMA_BIG_TILE_M &&
                       big_padded_m <= wide_padded_m;
      const uint64_t tile_m = big ? CUBLASLT_GEMM_HMMA_BIG_TILE_M
                                  : CUBLASLT_GEMM_HMMA_TILE_M;
      const uint64_t tile_n =
          big ? CUBLASLT_GEMM_HMMA_BIG_TILE_N
              : (wide ? CUBLASLT_GEMM_HMMA_TILE_N
                      : CUBLASLT_GEMM_HMMA64_TILE_N);
      driver_result = cuLaunchKernel(
          big ? state_lease->matmul_function_hmma_big
              : (wide ? state_lease->matmul_function_hmma
                      : state_lease->matmul_function_hmma64),
          (plan.m + tile_m - 1u) / tile_m,
          (plan.n + tile_n - 1u) / tile_n,
          plan.batch_count,
          big ? CUBLASLT_GEMM_HMMA_BIG_BLOCK
              : (wide ? CUBLASLT_GEMM_HMMA_BLOCK : CUBLASLT_GEMM_HMMA64_BLOCK),
          1, 1, 0, (CUstream)stream, kernel_parameters, NULL);
      return map_driver_error(driver_result);
    }
    if (tiled) {
      driver_result = cuLaunchKernel(
          state_lease->matmul_function_tiled,
          (plan.m + CUBLASLT_GEMM_TILED_TILE_M - 1u) / CUBLASLT_GEMM_TILED_TILE_M,
          (plan.n + CUBLASLT_GEMM_TILED_TILE_N - 1u) / CUBLASLT_GEMM_TILED_TILE_N,
          plan.batch_count, CUBLASLT_GEMM_TILED_BLOCK, 1, 1, 0,
          (CUstream)stream, kernel_parameters, NULL);
      return map_driver_error(driver_result);
    }
  }

  driver_result = cuLaunchKernel(function, plan.grid_x, 1, 1,
                                 CUBLASLT_GEMM_BLOCK_SIZE, 1, 1, 0,
                                 (CUstream)stream, kernel_parameters, NULL);
  return map_driver_error(driver_result);
}
