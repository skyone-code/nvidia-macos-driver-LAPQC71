#ifndef NVK_CUDNN_RNN_CELLS_F32_ABI_H
#define NVK_CUDNN_RNN_CELLS_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Generic FP32 cuDNN RNN cell kernels: RELU / TANH / LSTM / GRU over
 * multi-layer and bidirectional configurations.
 *
 * Weight space for one pseudo-layer (one layer, one direction) with
 * G gates, hidden size H and input feature size F is laid out as
 *   W_ih[G][H][F] | W_hh[G][H][H] | b_ih[G][H] | b_hh[G][H]
 * in FP32.  Layer 0 uses F = input_size; later layers use
 * F = hidden_size * num_directions.  Pseudo-layers are ordered
 * (layer, direction), direction 0 forward and direction 1 reverse.
 */

#define NVK_CUDNN_RNN_CELLS_F32_BLOCK_SIZE 128u

#define NVK_CUDNN_RNN_CELLS_MODE_RELU 0u
#define NVK_CUDNN_RNN_CELLS_MODE_TANH 1u
#define NVK_CUDNN_RNN_CELLS_MODE_LSTM 2u
#define NVK_CUDNN_RNN_CELLS_MODE_GRU 3u

#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_INIT \
  "nvk_cudnn_rnn_cells_init_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_STEP \
  "nvk_cudnn_rnn_cells_step_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_LENGTHS \
  "nvk_cudnn_rnn_cells_lengths_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_DELTA \
  "nvk_cudnn_rnn_cells_backward_delta_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_RECURRENT \
  "nvk_cudnn_rnn_cells_backward_recurrent_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_INPUT \
  "nvk_cudnn_rnn_cells_backward_input_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_BACKWARD_FINISH \
  "nvk_cudnn_rnn_cells_backward_finish_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_WGRAD_IH \
  "nvk_cudnn_rnn_cells_wgrad_ih_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_WGRAD_HH \
  "nvk_cudnn_rnn_cells_wgrad_hh_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_WGRAD_BIAS \
  "nvk_cudnn_rnn_cells_wgrad_bias_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_UNPACK \
  "nvk_cudnn_rnn_cells_unpack_f32_v1"
#define NVK_CUDNN_RNN_CELLS_F32_KERNEL_PACK \
  "nvk_cudnn_rnn_cells_pack_f32_v1"

/* FP16 external-element flavour: identical parameter ABI, half tensors. */
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_INIT \
  "nvk_cudnn_rnn_cells_init_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_STEP \
  "nvk_cudnn_rnn_cells_step_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_LENGTHS \
  "nvk_cudnn_rnn_cells_lengths_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_DELTA \
  "nvk_cudnn_rnn_cells_backward_delta_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_RECURRENT \
  "nvk_cudnn_rnn_cells_backward_recurrent_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_INPUT \
  "nvk_cudnn_rnn_cells_backward_input_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_BACKWARD_FINISH \
  "nvk_cudnn_rnn_cells_backward_finish_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_WGRAD_IH \
  "nvk_cudnn_rnn_cells_wgrad_ih_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_WGRAD_HH \
  "nvk_cudnn_rnn_cells_wgrad_hh_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_WGRAD_BIAS \
  "nvk_cudnn_rnn_cells_wgrad_bias_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_UNPACK \
  "nvk_cudnn_rnn_cells_unpack_f16_v1"
#define NVK_CUDNN_RNN_CELLS_F16_KERNEL_PACK \
  "nvk_cudnn_rnn_cells_pack_f16_v1"

#define NVK_CUDNN_RNN_CELLS_TRAINING_RESERVE_MAGIC UINT32_C(0x4e564343)
#define NVK_CUDNN_RNN_CELLS_TRAINING_RESERVE_VERSION 1u
#define NVK_CUDNN_RNN_CELLS_TRAINING_RESERVE_HEADER_BYTES 96u

typedef struct nvk_cudnn_rnn_cells_init_f32_params {
  uint64_t hx;
  uint64_t cx;
  uint64_t hy;
  uint64_t cy;
  uint64_t cell_scratch;
  uint32_t batch_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint32_t cx_batch_stride;
  uint32_t cx_hidden_stride;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
  uint32_t cy_batch_stride;
  uint32_t cy_hidden_stride;
} nvk_cudnn_rnn_cells_init_f32_params;

typedef struct nvk_cudnn_rnn_cells_step_f32_params {
  uint64_t x;
  uint64_t y;
  uint64_t layer_weights;
  uint64_t hx;
  uint64_t cx;
  uint64_t hy;
  uint64_t cy;
  uint64_t cell_scratch;
  uint64_t hidden_values;
  uint64_t gate_values;
  uint64_t cell_values;
  uint64_t lengths;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t direction;
  uint32_t output_size;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint32_t cx_batch_stride;
  uint32_t cx_hidden_stride;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
  uint32_t cy_batch_stride;
  uint32_t cy_hidden_stride;
  float padding_fill;
  uint32_t reserved0;
} nvk_cudnn_rnn_cells_step_f32_params;

typedef struct nvk_cudnn_rnn_cells_lengths_f32_params {
  uint64_t src;
  uint64_t dst;
  uint32_t batch_size;
  uint32_t max_sequence_length;
  uint32_t reserved0;
  uint32_t reserved1;
} nvk_cudnn_rnn_cells_lengths_f32_params;

/* SEQ_MAJOR_PACKED <-> internal SEQ_MAJOR_UNPACKED staging.
 * unpack: src = packed rows, dst = T*B*vector padded layout (invalid rows 0).
 * pack:   src = T*B*vector layout, dst = packed rows (invalid rows skipped).
 * offsets[t] holds the packed row index of timestep t (T int32 entries). */
typedef struct nvk_cudnn_rnn_cells_pack_f32_params {
  uint64_t src;
  uint64_t dst;
  uint64_t lengths;
  uint64_t offsets;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t vector_size;
  uint32_t reserved0;
} nvk_cudnn_rnn_cells_pack_f32_params;

typedef struct nvk_cudnn_rnn_cells_backward_delta_f32_params {
  uint64_t dy;
  uint64_t dhy;
  uint64_t dcy;
  uint64_t cx;
  uint64_t hx;
  uint64_t dh_carry;
  uint64_t dc_carry;
  uint64_t gate_delta;
  uint64_t hidden_base;
  uint64_t gate_base;
  uint64_t cell_base;
  uint64_t lengths;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t direction;
  uint32_t num_directions;
  uint32_t dhy_batch_stride;
  uint32_t dhy_hidden_stride;
  uint32_t dcy_batch_stride;
  uint32_t dcy_hidden_stride;
  uint32_t cx_batch_stride;
  uint32_t cx_hidden_stride;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
} nvk_cudnn_rnn_cells_backward_delta_f32_params;

typedef struct nvk_cudnn_rnn_cells_backward_recurrent_f32_params {
  uint64_t layer_weights;
  uint64_t gate_delta;
  uint64_t dh_carry;
  uint64_t lengths;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t direction;
  uint32_t reserved0;
} nvk_cudnn_rnn_cells_backward_recurrent_f32_params;

typedef struct nvk_cudnn_rnn_cells_backward_input_f32_params {
  uint64_t layer_weights;
  uint64_t gate_delta;
  uint64_t target;
  uint64_t lengths;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t feature_size;
  uint32_t direction;
  uint32_t reserved0;
} nvk_cudnn_rnn_cells_backward_input_f32_params;

typedef struct nvk_cudnn_rnn_cells_backward_finish_f32_params {
  uint64_t dh_carry;
  uint64_t dc_carry;
  uint64_t dhx;
  uint64_t dcx;
  uint64_t dhy;
  uint64_t dcy;
  uint64_t lengths;
  uint32_t batch_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t max_sequence_length;
  uint32_t dhx_batch_stride;
  uint32_t dhx_hidden_stride;
  uint32_t dcx_batch_stride;
  uint32_t dcx_hidden_stride;
  uint32_t dhy_batch_stride;
  uint32_t dhy_hidden_stride;
  uint32_t dcy_batch_stride;
  uint32_t dcy_hidden_stride;
} nvk_cudnn_rnn_cells_backward_finish_f32_params;

typedef struct nvk_cudnn_rnn_cells_wgrad_ih_f32_params {
  uint64_t layer_dweight;
  uint64_t dgate_base;
  uint64_t x;
  uint64_t prev_hidden0;
  uint64_t prev_hidden1;
  uint64_t lengths;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t feature_size;
  uint32_t gate_count;
  uint32_t use_prev;
  uint32_t num_directions;
  uint32_t add_grad;
  uint32_t reserved0;
  uint32_t reserved1;
} nvk_cudnn_rnn_cells_wgrad_ih_f32_params;

typedef struct nvk_cudnn_rnn_cells_wgrad_hh_f32_params {
  uint64_t layer_dweight;
  uint64_t dgate_base;
  uint64_t hidden_base;
  uint64_t hx;
  uint64_t lengths;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t direction;
  uint32_t gate_count;
  uint32_t add_grad;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint32_t reserved0;
  uint32_t reserved1;
} nvk_cudnn_rnn_cells_wgrad_hh_f32_params;

typedef struct nvk_cudnn_rnn_cells_wgrad_bias_f32_params {
  uint64_t layer_dweight;
  uint64_t dgate_base;
  uint64_t lengths;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t mode;
  uint32_t gate_count;
  uint32_t add_grad;
  uint32_t reserved0;
} nvk_cudnn_rnn_cells_wgrad_bias_f32_params;

typedef struct nvk_cudnn_rnn_cells_training_reserve_v1 {
  uint32_t magic;
  uint32_t version;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t num_layers;
  uint32_t num_directions;
  uint32_t mode;
  uint32_t gate_count;
  uint32_t gate_value_slots;
  uint32_t reserved0;
  uint64_t lengths_offset;
  uint64_t hidden_values_offset;
  uint64_t gate_values_offset;
  uint64_t cell_values_offset;
  uint64_t gate_deltas_offset;
  uint64_t total_bytes;
} nvk_cudnn_rnn_cells_training_reserve_v1;

typedef struct nvk_cudnn_rnn_cells_workspace_v1 {
  uint64_t buffers_offset;
  uint64_t lengths_offset;
  uint64_t cell_scratch_offset;
  uint64_t dh_carry_offset;
  uint64_t dc_carry_offset;
  uint64_t gate_delta_offset;
  uint64_t total_bytes;
  uint32_t buffer_count;
  uint32_t reserved0;
} nvk_cudnn_rnn_cells_workspace_v1;

static inline uint32_t nvk_cudnn_rnn_cells_gate_count(uint32_t mode) {
  if (mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM)
    return 4u;
  if (mode == NVK_CUDNN_RNN_CELLS_MODE_GRU)
    return 3u;
  return 1u;
}

static inline uint32_t nvk_cudnn_rnn_cells_gate_value_slots(uint32_t mode) {
  if (mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM ||
      mode == NVK_CUDNN_RNN_CELLS_MODE_GRU)
    return 4u;
  return 0u;
}

static inline int nvk_cudnn_rnn_cells_counts_ok(uint32_t mode, uint32_t I,
                                                uint32_t H, uint32_t L,
                                                uint32_t D) {
  return (mode <= NVK_CUDNN_RNN_CELLS_MODE_GRU) && I > 0 && H > 0 && L > 0 &&
         (D == 1u || D == 2u);
}

static inline int nvk_cudnn_rnn_cells_layer_weight_elements(
    uint32_t mode, uint32_t I, uint32_t H, uint32_t L, uint32_t D,
    uint32_t layer, uint64_t *elements_out) {
  if (!elements_out || !nvk_cudnn_rnn_cells_counts_ok(mode, I, H, L, D) ||
      layer >= L)
    return -1;
  const uint64_t g = nvk_cudnn_rnn_cells_gate_count(mode);
  const uint64_t h = H;
  const uint64_t f = layer == 0 ? (uint64_t)I : (uint64_t)H * D;
  if (g > UINT64_MAX / h || g * h > UINT64_MAX / f)
    return -1;
  const uint64_t ih = g * h * f;
  if (h > UINT64_MAX / h || g * h > UINT64_MAX / h)
    return -1;
  const uint64_t hh = g * h * h;
  if (g > UINT64_MAX / h || g * h > UINT64_MAX / 4u)
    return -1;
  const uint64_t bias = 2u * g * h;
  if (ih > UINT64_MAX - hh || ih + hh > UINT64_MAX - bias)
    return -1;
  *elements_out = ih + hh + bias;
  return 0;
}

static inline int nvk_cudnn_rnn_cells_weight_space_elements(
    uint32_t mode, uint32_t I, uint32_t H, uint32_t L, uint32_t D,
    uint64_t *elements_out) {
  if (!elements_out || !nvk_cudnn_rnn_cells_counts_ok(mode, I, H, L, D))
    return -1;
  uint64_t total = 0;
  for (uint32_t layer = 0; layer < L; ++layer) {
    uint64_t layer_elements = 0;
    if (nvk_cudnn_rnn_cells_layer_weight_elements(mode, I, H, L, D, layer,
                                                  &layer_elements) != 0 ||
        layer_elements > UINT64_MAX / D)
      return -1;
    const uint64_t pseudo_layer_elements = layer_elements * D;
    if (pseudo_layer_elements > UINT64_MAX - total)
      return -1;
    total += pseudo_layer_elements;
  }
  *elements_out = total;
  return 0;
}

static inline int nvk_cudnn_rnn_cells_layer_weight_offset(
    uint32_t mode, uint32_t I, uint32_t H, uint32_t L, uint32_t D,
    uint32_t pseudo_layer, uint64_t *offset_out) {
  if (!offset_out || !nvk_cudnn_rnn_cells_counts_ok(mode, I, H, L, D) ||
      pseudo_layer >= L * D)
    return -1;
  const uint32_t layer = pseudo_layer / D;
  uint64_t offset = 0;
  for (uint32_t index = 0; index < layer; ++index) {
    uint64_t layer_elements = 0;
    if (nvk_cudnn_rnn_cells_layer_weight_elements(mode, I, H, L, D, index,
                                                  &layer_elements) != 0 ||
        layer_elements > UINT64_MAX / D)
      return -1;
    const uint64_t pseudo_layer_elements = layer_elements * D;
    if (pseudo_layer_elements > UINT64_MAX - offset)
      return -1;
    offset += pseudo_layer_elements;
  }
  uint64_t layer_elements = 0;
  if (nvk_cudnn_rnn_cells_layer_weight_elements(mode, I, H, L, D, layer,
                                                &layer_elements) != 0)
    return -1;
  const uint32_t direction = pseudo_layer % D;
  if ((uint64_t)direction * layer_elements > UINT64_MAX - offset)
    return -1;
  *offset_out = offset + (uint64_t)direction * layer_elements;
  return 0;
}

static inline uint64_t nvk_cudnn_rnn_cells_align_up(uint64_t value,
                                                    uint64_t alignment) {
  return (value + alignment - 1u) & ~(alignment - 1u);
}

static inline int nvk_cudnn_rnn_cells_training_reserve_layout(
    uint32_t T, uint32_t B, uint32_t I, uint32_t H, uint32_t L, uint32_t D,
    uint32_t mode, nvk_cudnn_rnn_cells_training_reserve_v1 *layout) {
  if (!layout || !nvk_cudnn_rnn_cells_counts_ok(mode, I, H, L, D) || T == 0 ||
      B == 0)
    return -1;
  const uint64_t p = (uint64_t)L * D;
  const uint64_t t = T, b = B, h = H;
  if (t > UINT64_MAX / b || t * b > UINT64_MAX / p ||
      t * b * p > UINT64_MAX / h)
    return -1;
  const uint64_t state_elements = p * t * b * h;
  if (state_elements > UINT64_MAX / sizeof(float))
    return -1;
  const uint64_t state_bytes = state_elements * sizeof(float);
  const uint32_t gate_count = nvk_cudnn_rnn_cells_gate_count(mode);
  const uint32_t slots = nvk_cudnn_rnn_cells_gate_value_slots(mode);
  if ((uint64_t)slots * state_bytes > UINT64_MAX / 2u)
    return -1;
  const uint64_t gate_values_bytes = (uint64_t)slots * state_bytes;
  const uint64_t gate_deltas_bytes =
      (uint64_t)(2u * gate_count) * state_bytes;
  const uint64_t cell_bytes =
      mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM ? state_bytes : 0u;
  uint64_t offset = NVK_CUDNN_RNN_CELLS_TRAINING_RESERVE_HEADER_BYTES;
  const uint64_t lengths_offset = offset;
  const uint64_t lengths_bytes = nvk_cudnn_rnn_cells_align_up(
      (uint64_t)B * sizeof(int32_t), 16u);
  if (lengths_bytes > UINT64_MAX - offset)
    return -1;
  offset += lengths_bytes;
  const uint64_t hidden_values_offset = offset;
  if (state_bytes > UINT64_MAX - offset)
    return -1;
  offset += state_bytes;
  const uint64_t gate_values_offset = offset;
  if (gate_values_bytes > UINT64_MAX - offset)
    return -1;
  offset += gate_values_bytes;
  const uint64_t cell_values_offset = offset;
  if (cell_bytes > UINT64_MAX - offset)
    return -1;
  offset += cell_bytes;
  const uint64_t gate_deltas_offset = offset;
  if (gate_deltas_bytes > UINT64_MAX - offset)
    return -1;
  offset += gate_deltas_bytes;
  const uint64_t total_bytes =
      nvk_cudnn_rnn_cells_align_up(offset, 16u);
  if (total_bytes > SIZE_MAX)
    return -1;
  layout->magic = NVK_CUDNN_RNN_CELLS_TRAINING_RESERVE_MAGIC;
  layout->version = NVK_CUDNN_RNN_CELLS_TRAINING_RESERVE_VERSION;
  layout->max_sequence_length = T;
  layout->batch_size = B;
  layout->input_size = I;
  layout->hidden_size = H;
  layout->num_layers = L;
  layout->num_directions = D;
  layout->mode = mode;
  layout->gate_count = gate_count;
  layout->gate_value_slots = slots;
  layout->reserved0 = 0;
  layout->lengths_offset = lengths_offset;
  layout->hidden_values_offset = hidden_values_offset;
  layout->gate_values_offset = gate_values_offset;
  layout->cell_values_offset = cell_values_offset;
  layout->gate_deltas_offset = gate_deltas_offset;
  layout->total_bytes = total_bytes;
  return 0;
}

static inline int nvk_cudnn_rnn_cells_workspace_layout(
    uint32_t T, uint32_t B, uint32_t H, uint32_t L, uint32_t D, uint32_t mode,
    nvk_cudnn_rnn_cells_workspace_v1 *layout) {
  if (!layout || H == 0 || L == 0 || (D != 1u && D != 2u) || T == 0 || B == 0 ||
      mode > NVK_CUDNN_RNN_CELLS_MODE_GRU)
    return -1;
  const uint64_t t = T, b = B, h = H, d = D;
  const uint32_t gate_count = nvk_cudnn_rnn_cells_gate_count(mode);
  if (t > UINT64_MAX / b || t * b > UINT64_MAX / h ||
      t * b * h > UINT64_MAX / d ||
      t * b * h > UINT64_MAX / (2u * gate_count))
    return -1;
  const uint64_t state_elements = t * b * h;
  const uint64_t buffer_elements = state_elements * d;
  const uint32_t buffer_count = L > 1u ? L : 0u;
  if (buffer_elements > UINT64_MAX / sizeof(float) ||
      (uint64_t)buffer_count * buffer_elements > UINT64_MAX / sizeof(float))
    return -1;
  const uint64_t state_bytes = b * h * sizeof(float);
  const uint64_t lengths_bytes =
      nvk_cudnn_rnn_cells_align_up((uint64_t)b * sizeof(int32_t), 16u);
  const uint64_t gate_delta_bytes =
      (uint64_t)(2u * gate_count) * state_elements * sizeof(float);
  uint64_t offset = 0;
  const uint64_t buffers_offset = offset;
  offset += (uint64_t)buffer_count * buffer_elements * sizeof(float);
  offset = nvk_cudnn_rnn_cells_align_up(offset, 16u);
  const uint64_t lengths_offset = offset;
  if (lengths_bytes > UINT64_MAX - offset)
    return -1;
  offset += lengths_bytes;
  const uint64_t cell_scratch_offset = offset;
  if (state_bytes > UINT64_MAX - offset)
    return -1;
  offset += state_bytes;
  const uint64_t dh_carry_offset = offset;
  if (state_bytes > UINT64_MAX - offset)
    return -1;
  offset += state_bytes;
  const uint64_t dc_carry_offset = offset;
  if (state_bytes > UINT64_MAX - offset)
    return -1;
  offset += state_bytes;
  const uint64_t gate_delta_offset = offset;
  if (gate_delta_bytes > UINT64_MAX - offset)
    return -1;
  offset += gate_delta_bytes;
  const uint64_t total_bytes = nvk_cudnn_rnn_cells_align_up(offset, 16u);
  if (total_bytes > SIZE_MAX)
    return -1;
  layout->buffers_offset = buffers_offset;
  layout->lengths_offset = lengths_offset;
  layout->cell_scratch_offset = cell_scratch_offset;
  layout->dh_carry_offset = dh_carry_offset;
  layout->dc_carry_offset = dc_carry_offset;
  layout->gate_delta_offset = gate_delta_offset;
  layout->total_bytes = total_bytes;
  layout->buffer_count = buffer_count;
  layout->reserved0 = 0;
  return 0;
}

/* Extra workspace appended after the regular cells workspace for packed
 * sequence staging: [x stage | y stage | timestep offsets].  Offsets are
 * relative to the staging base (the 16-byte aligned cells workspace size). */
static inline int nvk_cudnn_rnn_cells_packed_workspace_layout(
    uint32_t T, uint32_t B, uint32_t I, uint32_t H, uint32_t D,
    uint32_t element_size, uint64_t *x_stage_offset, uint64_t *y_stage_offset,
    uint64_t *offsets_offset, uint64_t *total_bytes) {
  if ((D != 1u && D != 2u) || T == 0 || B == 0 || I == 0 || H == 0 ||
      (element_size != 2u && element_size != 4u))
    return -1;
  const uint64_t t = T, b = B, i = I, h = H, d = D, es = element_size;
  if (t > UINT64_MAX / b)
    return -1;
  const uint64_t tb = t * b;
  if (tb > UINT64_MAX / i || tb > UINT64_MAX / h)
    return -1;
  const uint64_t tbi = tb * i;
  const uint64_t tbh = tb * h;
  if (tbi > UINT64_MAX / es || tbh > UINT64_MAX / d)
    return -1;
  const uint64_t tbhd = tbh * d;
  if (tbhd > UINT64_MAX / es)
    return -1;
  const uint64_t x_raw = tbi * es;
  const uint64_t y_raw = tbhd * es;
  if (x_raw > UINT64_MAX - 16u || y_raw > UINT64_MAX - 16u)
    return -1;
  const uint64_t x_bytes = nvk_cudnn_rnn_cells_align_up(x_raw, 16u);
  const uint64_t y_bytes = nvk_cudnn_rnn_cells_align_up(y_raw, 16u);
  if (t > UINT64_MAX / sizeof(int32_t))
    return -1;
  const uint64_t offsets_raw = t * (uint64_t)sizeof(int32_t);
  if (offsets_raw > UINT64_MAX - 16u)
    return -1;
  const uint64_t offsets_bytes =
      nvk_cudnn_rnn_cells_align_up(offsets_raw, 16u);
  if (x_bytes > UINT64_MAX - y_bytes ||
      x_bytes + y_bytes > UINT64_MAX - offsets_bytes)
    return -1;
  const uint64_t total = x_bytes + y_bytes + offsets_bytes;
  if (total > SIZE_MAX)
    return -1;
  if (x_stage_offset)
    *x_stage_offset = 0;
  if (y_stage_offset)
    *y_stage_offset = x_bytes;
  if (offsets_offset)
    *offsets_offset = x_bytes + y_bytes;
  if (total_bytes)
    *total_bytes = total;
  return 0;
}

#if defined(__cplusplus)
#define NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(type, expected) \
  static_assert(sizeof(type) == (expected), #type " ABI size")
#else
#define NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(type, expected) \
  _Static_assert(sizeof(type) == (expected), #type " ABI size")
#endif

NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_init_f32_params, 88);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_step_f32_params, 168);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_lengths_f32_params, 32);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_pack_f32_params, 48);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(
    nvk_cudnn_rnn_cells_backward_delta_f32_params, 160);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(
    nvk_cudnn_rnn_cells_backward_recurrent_f32_params, 64);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(
    nvk_cudnn_rnn_cells_backward_input_f32_params, 64);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(
    nvk_cudnn_rnn_cells_backward_finish_f32_params, 104);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_wgrad_ih_f32_params, 96);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_wgrad_hh_f32_params, 88);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_wgrad_bias_f32_params, 56);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(
    nvk_cudnn_rnn_cells_training_reserve_v1, 96);
NVK_CUDNN_RNN_CELLS_ASSERT_SIZE(nvk_cudnn_rnn_cells_workspace_v1, 64);

#undef NVK_CUDNN_RNN_CELLS_ASSERT_SIZE

#endif
