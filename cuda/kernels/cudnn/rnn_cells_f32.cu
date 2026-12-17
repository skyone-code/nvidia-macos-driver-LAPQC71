/* RNN cell kernels: FP32 and FP16 external-element flavours in one cubin.
 *
 * FP16 uses FP32 math with half-precision external tensors (x/y/weights/
 * states/gradients) while internal scratch stays FP32; see rnn_cells_impl.cuh.
 */
#include "rnn_cells_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

#define NVK_CELLS_FN(name) nvk_cudnn_rnn_cells_##name##_f32_v1
#include "rnn_cells_impl.cuh"
#undef NVK_CELLS_FN

#define NVK_CELLS_FN(name) nvk_cudnn_rnn_cells_##name##_f16_v1
#define NVK_CELLS_IMPL_F16 1
#include "rnn_cells_impl.cuh"
#undef NVK_CELLS_IMPL_F16
#undef NVK_CELLS_FN
