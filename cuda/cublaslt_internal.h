#ifndef NVK_CUBLASLT_INTERNAL_H
#define NVK_CUBLASLT_INTERNAL_H

#include "cuda_subset.h"
#include "include/cublasLt.h"

#include <stdbool.h>
#include <pthread.h>
#include <stdint.h>

#define NVK_CUBLASLT_HANDLE_MAGIC UINT64_C(0x4e564b4355424c54)

/* Implemented by the classic cuBLAS library (libcublas_nvk). Returns 0 when
 * candidate is a live classic cublasHandle_t and stores the CUcontext bound to
 * it; returns non-zero otherwise. Used to adopt a classic handle that the
 * caller cast to cublasLtHandle_t. */
int nvk_cublas_context_of_handle(void *candidate, CUcontext *context_out);

/* NVK_CUBLASLT_STATS=1 diagnostics: handle churn and cubin load counters. */
extern unsigned long nvk_cublaslt_stat_create, nvk_cublaslt_stat_adopt,
    nvk_cublaslt_stat_destroy, nvk_cublaslt_stat_module_load,
    nvk_cublaslt_stat_module_hit;
void nvk_cublaslt_stat_tick(unsigned long *counter);

/* Private state for the opaque public Lt handle. The GEMM module is lazy so
 * metadata-only users do not load a kernel, and Lt-only users do not load the
 * classic cuBLAS GEMM cubin. */
struct cublasLtContext {
  uint64_t magic;
  /* The value the caller holds as a cublasLtHandle_t: this allocation for a
   * handle from cublasLtCreate, or the classic cublasHandle_t a caller cast
   * (see adopt_classic_handle). Registry lookups key on this, not on the
   * allocation's own address, or adopted handles never match and every matmul
   * builds a fresh state - and reloads the GEMM cubin with it. */
  void *object;
  CUcontext context;
  CUmodule matmul_module;
  /* Separate image for the 128x64 tensor-core tile: static shared sizes differ
   * and one module cannot carry both (see gen_hmma_reg.py). */
  CUmodule matmul_module64;
  CUfunction matmul_function;
  /* Optional shared-memory tiled entry from the same cubin; absent from older
   * kernel images and disablable with NVK_CUBLASLT_UNTILED=1. */
  CUfunction matmul_function_tiled;
  CUfunction matmul_function_hmma;
  /* 128x64 variant of the same entry, used when n is too small for the wide
   * tile to fill the grid. Same cubin, different launch shape. */
  CUfunction matmul_function_hmma64;
  /* 256x128 / 1024-thread image from gemm_big.cubin; third tier, only for
   * the n>=4096 shapes where grid.y still covers all SMs. */
  CUmodule matmul_module_big;
  CUfunction matmul_function_hmma_big;
  pthread_mutex_t kernel_mutex;
  size_t active_calls;
  bool destroying;
  /* True when this entry was adopted for a classic cublasHandle_t that the
   * caller cast to cublasLtHandle_t (cuBLAS documents that a cuBLAS handle
   * encapsulates a cuBLASLt handle). The classic library owns the pointer, so
   * Lt may only drop its own bookkeeping for it. */
  bool alias;
  struct cublasLtContext *next;
};

typedef struct nvk_cublaslt_matrix_snapshot {
  cudaDataType type;
  uint64_t rows;
  uint64_t cols;
  int64_t ld;
  cublasLtOrder_t order;
  int32_t batch_count;
  int64_t batch_stride;
} nvk_cublaslt_matrix_snapshot;

typedef struct nvk_cublaslt_matmul_snapshot {
  cublasLtHandle_t handle;
  CUcontext context;
  cublasComputeType_t compute_type;
  cudaDataType scale_type;
  cublasLtPointerMode_t pointer_mode;
  cublasOperation_t transa;
  cublasOperation_t transb;
  cublasLtEpilogue_t epilogue;
  const void *bias_pointer;
  int64_t bias_batch_stride;
  int32_t bias_data_type;
  int has_scale_pointers;
  nvk_cublaslt_matrix_snapshot a;
  nvk_cublaslt_matrix_snapshot b;
  nvk_cublaslt_matrix_snapshot c;
  nvk_cublaslt_matrix_snapshot d;
  uint64_t max_workspace_bytes;
  float max_waves_count;
  uint32_t min_alignment_a_bytes;
  uint32_t min_alignment_b_bytes;
  uint32_t min_alignment_c_bytes;
  uint32_t min_alignment_d_bytes;
} nvk_cublaslt_matmul_snapshot;

typedef struct nvk_cublaslt_registry_scope {
  bool locked;
} nvk_cublaslt_registry_scope;

int nvk_cublaslt_registry_lock(void);
void nvk_cublaslt_registry_unlock(void);

static inline void nvk_cublaslt_registry_scope_cleanup(
    nvk_cublaslt_registry_scope *scope) {
  if (scope && scope->locked)
    nvk_cublaslt_registry_unlock();
}

#define NVK_CUBLASLT_REGISTRY_SCOPE()                                      \
  nvk_cublaslt_registry_scope nvk_cublaslt_registry_scope_                 \
      __attribute__((cleanup(nvk_cublaslt_registry_scope_cleanup))) = {0}; \
  if (nvk_cublaslt_registry_lock() != 0)                                   \
    return CUBLAS_STATUS_INTERNAL_ERROR;                                   \
  nvk_cublaslt_registry_scope_.locked = true

int nvk_cublaslt_registry_wait_idle(struct cublasLtContext *state);
cublasStatus_t nvk_cublaslt_require_initialized(void);
void nvk_cublaslt_release_handle(struct cublasLtContext *state);

/* Validate a public Lt handle without dereferencing an untrusted pointer.
 * Caller holds the registry lock and provides the current CUDA context.
 */
cublasStatus_t nvk_cublaslt_validate_handle(
    cublasLtHandle_t candidate, CUcontext current_context,
    struct cublasLtContext **state);

/* Validate all public objects and copy metadata to caller-owned storage. A
 * NULL preference requests NVIDIA's default preference values. */
cublasStatus_t nvk_cublaslt_snapshot_matmul(
    cublasLtHandle_t handle, cublasLtMatmulDesc_t operation,
    cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
    cublasLtMatrixLayout_t c, cublasLtMatrixLayout_t d,
    cublasLtMatmulPreference_t preference,
    nvk_cublaslt_matmul_snapshot *snapshot,
    struct cublasLtContext **state_lease);

#endif
