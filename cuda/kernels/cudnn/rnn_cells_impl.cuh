/* Generic cuDNN RNN cell kernels, instantiated for external element types.
 *
 * The including translation unit defines NVK_CELLS_FN(name) to paste the
 * kernel suffix (f32_v1 / f16_v1) and NVK_CELLS_IMPL_F16 for the half
 * flavour.  External tensors (x/y/weights/states/gradients) use the
 * instantiated element type; every internal scratch buffer (gate values,
 * cell values, hidden values, gate deltas, carries) stays FP32 in both
 * flavours, so the reserve/workspace layouts are shared. */

NVK_DEVICE_INLINE uint32_t NVK_CELLS_FN(gate_count)(uint32_t mode) {
  if (mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM)
    return 4u;
  if (mode == NVK_CUDNN_RNN_CELLS_MODE_GRU)
    return 3u;
  return 1u;
}

NVK_DEVICE_INLINE float NVK_CELLS_FN(sigmoid)(float x) {
  if (x >= 0.0f) {
    const float e = nvk_gemm_exp(-x);
    return 1.0f / (1.0f + e);
  }
  const float e = nvk_gemm_exp(x);
  return e / (1.0f + e);
}

NVK_DEVICE_INLINE float NVK_CELLS_FN(tanh)(float x) {
  if (x > 10.0f)
    return 1.0f;
  if (x < -10.0f)
    return -1.0f;
  const float absolute_x = x < 0.0f ? -x : x;
  const float e = nvk_gemm_exp(-2.0f * absolute_x);
  const float magnitude = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -magnitude : magnitude;
}

/* External element load/store: index is in elements from base. */
#if defined(NVK_CELLS_IMPL_F16)
NVK_DEVICE_INLINE float NVK_CELLS_FN(ld)(uint64_t base, uint64_t index) {
  return nvk_gemm_load_f16(base, index);
}

NVK_DEVICE_INLINE void NVK_CELLS_FN(st)(uint64_t base, uint64_t index,
                                       float value) {
  ((uint16_t *)(uintptr_t)base)[index] = nvk_gemm_float_to_f16(value);
}
#else
NVK_DEVICE_INLINE float NVK_CELLS_FN(ld)(uint64_t base, uint64_t index) {
  return ((const float *)(uintptr_t)base)[index];
}

NVK_DEVICE_INLINE void NVK_CELLS_FN(st)(uint64_t base, uint64_t index,
                                       float value) {
  ((float *)(uintptr_t)base)[index] = value;
}
#endif

NVK_DEVICE_INLINE int32_t NVK_CELLS_FN(load_length)(
    uint64_t lengths_address, uint32_t max_sequence_length, uint32_t batch) {
  if (!lengths_address)
    return (int32_t)max_sequence_length;
  const uint64_t address =
      lengths_address + (uint64_t)batch * sizeof(int32_t);
  int32_t length;
  // A conditional generic load can put its fallback value in local memory.
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(length) : "l"(address));
  return length;
}

NVK_DEVICE_INLINE float NVK_CELLS_FN(input_gate)(
    uint64_t weights, uint64_t row, uint64_t bias, uint64_t x,
    uint64_t x_base, uint32_t input_size) {
  float value = NVK_CELLS_FN(ld)(weights, bias);
  for (uint32_t element = 0; element < input_size; ++element)
    value += NVK_CELLS_FN(ld)(x, x_base + element) *
             NVK_CELLS_FN(ld)(weights, row + element);
  return value;
}

NVK_DEVICE_INLINE float NVK_CELLS_FN(hidden_gate)(
    uint64_t weights, uint32_t hidden_size, uint64_t row, uint64_t bias,
    uint64_t previous_output_base, bool first_step, uint64_t y,
    uint64_t hx, uint64_t hx_batch_offset, uint32_t hx_hidden_stride) {
  float value = NVK_CELLS_FN(ld)(weights, bias);
  for (uint32_t element = 0; element < hidden_size; ++element) {
    const float hidden_value =
        first_step
            ? (hx ? NVK_CELLS_FN(ld)(hx, hx_batch_offset +
                                             (uint64_t)element *
                                                 hx_hidden_stride)
                  : 0.0f)
            : NVK_CELLS_FN(ld)(y, previous_output_base + element);
    value += hidden_value * NVK_CELLS_FN(ld)(weights, row + element);
  }
  return value;
}

extern "C" __global__ void NVK_CELLS_FN(init)(
    const nvk_cudnn_rnn_cells_init_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  if (index >= p.batch_size * p.hidden_size)
    return;
  const uint32_t batch = index / p.hidden_size;
  const uint32_t hidden = index % p.hidden_size;
  const float hidden_value =
      p.hx ? NVK_CELLS_FN(ld)(p.hx, (uint64_t)batch * p.hx_batch_stride +
                                       (uint64_t)hidden * p.hx_hidden_stride)
           : 0.0f;
  const float cell_value =
      p.cx ? NVK_CELLS_FN(ld)(p.cx, (uint64_t)batch * p.cx_batch_stride +
                                       (uint64_t)hidden * p.cx_hidden_stride)
           : 0.0f;
  if (p.hy)
    NVK_CELLS_FN(st)(p.hy, (uint64_t)batch * p.hy_batch_stride +
                               (uint64_t)hidden * p.hy_hidden_stride,
                     hidden_value);
  if (p.cy)
    NVK_CELLS_FN(st)(p.cy, (uint64_t)batch * p.cy_batch_stride +
                               (uint64_t)hidden * p.cy_hidden_stride,
                     cell_value);
  if (p.cell_scratch && p.mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM)
    ((float *)(uintptr_t)p.cell_scratch)[index] = cell_value;
}

extern "C" __global__ void NVK_CELLS_FN(lengths)(
    const nvk_cudnn_rnn_cells_lengths_f32_params p) {
  const uint32_t batch = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  if (batch >= p.batch_size)
    return;
  int32_t length = (int32_t)p.max_sequence_length;
  if (p.src) {
    const uint64_t address = p.src + (uint64_t)batch * sizeof(int32_t);
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(length) : "l"(address));
  }
  ((int32_t *)(uintptr_t)p.dst)[batch] = length;
}

extern "C" __global__ void NVK_CELLS_FN(step)(
    const nvk_cudnn_rnn_cells_step_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t batch_size = p.batch_size;
  const uint32_t hidden_size = p.hidden_size;
  if (index >= batch_size * hidden_size)
    return;
  const uint32_t batch = index / hidden_size;
  const uint32_t hidden = index % hidden_size;
  const uint32_t time = p.time;
  const uint32_t direction = p.direction;
  const uint32_t output_size = p.output_size;
  const int32_t length = NVK_CELLS_FN(load_length)(
      p.lengths, p.max_sequence_length, batch);
  const uint64_t output_index =
      ((uint64_t)time * batch_size + batch) * output_size +
      direction * hidden_size + hidden;
  if ((int32_t)time >= length || length <= 0) {
    NVK_CELLS_FN(st)(p.y, output_index, p.padding_fill);
    if (p.hidden_values)
      ((float *)(uintptr_t)p.hidden_values)[
          ((uint64_t)time * batch_size + batch) * hidden_size + hidden] =
          p.padding_fill;
    if (p.gate_values) {
      for (uint32_t slot = 0; slot < 4u; ++slot)
        ((float *)(uintptr_t)p.gate_values)[
            (((uint64_t)time * batch_size + batch) * 4u + slot) *
                hidden_size +
            hidden] = 0.0f;
    }
    return;
  }

  const bool first_step = direction == 0u
                              ? time == 0u
                              : (int32_t)time == length - 1;
  const int64_t previous_time =
      direction == 0u ? (int64_t)time - 1 : (int64_t)time + 1;
  const uint64_t previous_output_base =
      first_step ? 0
                 : ((uint64_t)previous_time * batch_size + batch) *
                           output_size +
                       direction * hidden_size;

  const uint64_t weights = p.layer_weights;
  const uint32_t input_size = p.input_size;
  const uint32_t mode = p.mode;
  const uint64_t input_base =
      ((uint64_t)time * batch_size + batch) * input_size;
  const uint64_t hx_batch_offset =
      p.hx ? (uint64_t)batch * p.hx_batch_stride : 0;
  const uint32_t hx_hidden_stride = p.hx_hidden_stride;

  float hidden_value = 0.0f;
  float cell_value = 0.0f;
  const uint64_t state_index =
      ((uint64_t)time * batch_size + batch) * hidden_size + hidden;

  if (mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM) {
    const uint64_t whh_base = 4ull * hidden_size * input_size;
    const uint64_t bih_base = whh_base + 4ull * hidden_size * hidden_size;
    const uint64_t bhh_base = bih_base + 4ull * hidden_size;
    const uint64_t input_row = (uint64_t)hidden * input_size;
    const uint64_t hidden_row = (uint64_t)hidden * hidden_size;
    float pre0 = NVK_CELLS_FN(input_gate)(
                     weights, input_row, bih_base + hidden, p.x, input_base,
                     input_size) +
                 NVK_CELLS_FN(hidden_gate)(
                     weights, hidden_size, whh_base + hidden_row,
                     bhh_base + hidden, previous_output_base, first_step, p.y,
                     p.hx, hx_batch_offset, hx_hidden_stride);
    float pre1 = NVK_CELLS_FN(input_gate)(
                     weights, (uint64_t)hidden_size * input_size + input_row,
                     bih_base + hidden_size + hidden, p.x, input_base,
                     input_size) +
                 NVK_CELLS_FN(hidden_gate)(
                     weights, hidden_size,
                     whh_base + (uint64_t)hidden_size * hidden_size +
                         hidden_row,
                     bhh_base + hidden_size + hidden, previous_output_base,
                     first_step, p.y, p.hx, hx_batch_offset,
                     hx_hidden_stride);
    float pre2 = NVK_CELLS_FN(input_gate)(
                     weights,
                     (uint64_t)2u * hidden_size * input_size + input_row,
                     bih_base + 2u * hidden_size + hidden, p.x, input_base,
                     input_size) +
                 NVK_CELLS_FN(hidden_gate)(
                     weights, hidden_size,
                     whh_base + (uint64_t)2u * hidden_size * hidden_size +
                         hidden_row,
                     bhh_base + 2u * hidden_size + hidden,
                     previous_output_base, first_step, p.y, p.hx,
                     hx_batch_offset, hx_hidden_stride);
    float pre3 = NVK_CELLS_FN(input_gate)(
                     weights,
                     (uint64_t)3u * hidden_size * input_size + input_row,
                     bih_base + 3u * hidden_size + hidden, p.x, input_base,
                     input_size) +
                 NVK_CELLS_FN(hidden_gate)(
                     weights, hidden_size,
                     whh_base + (uint64_t)3u * hidden_size * hidden_size +
                         hidden_row,
                     bhh_base + 3u * hidden_size + hidden,
                     previous_output_base, first_step, p.y, p.hx,
                     hx_batch_offset, hx_hidden_stride);
    const float input_gate = NVK_CELLS_FN(sigmoid)(pre0);
    const float forget_gate = NVK_CELLS_FN(sigmoid)(pre1);
    const float candidate = NVK_CELLS_FN(tanh)(pre2);
    const float output_gate = NVK_CELLS_FN(sigmoid)(pre3);
    const float previous_cell =
        ((const float *)(uintptr_t)p.cell_scratch)[index];
    cell_value = forget_gate * previous_cell + input_gate * candidate;
    hidden_value = output_gate * NVK_CELLS_FN(tanh)(cell_value);
    ((float *)(uintptr_t)p.cell_scratch)[index] = cell_value;
    if (p.cell_values)
      ((float *)(uintptr_t)p.cell_values)[state_index] = cell_value;
    if (p.gate_values) {
      float *gates = (float *)(uintptr_t)p.gate_values;
      const uint64_t gate_base =
          (((uint64_t)time * batch_size + batch) * 4u) * hidden_size + hidden;
      gates[gate_base] = input_gate;
      gates[gate_base + hidden_size] = forget_gate;
      gates[gate_base + 2u * hidden_size] = candidate;
      gates[gate_base + 3u * hidden_size] = output_gate;
    }
  } else if (mode == NVK_CUDNN_RNN_CELLS_MODE_GRU) {
    const uint64_t whh_base = 3ull * hidden_size * input_size;
    const uint64_t bih_base = whh_base + 3ull * hidden_size * hidden_size;
    const uint64_t bhh_base = bih_base + 3ull * hidden_size;
    const uint64_t input_row = (uint64_t)hidden * input_size;
    const uint64_t hidden_row = (uint64_t)hidden * hidden_size;
    const float a0 = NVK_CELLS_FN(input_gate)(
        weights, input_row, bih_base + hidden, p.x, input_base, input_size);
    const float u0 = NVK_CELLS_FN(hidden_gate)(
        weights, hidden_size, whh_base + hidden_row, bhh_base + hidden,
        previous_output_base, first_step, p.y, p.hx, hx_batch_offset,
        hx_hidden_stride);
    const float a1 = NVK_CELLS_FN(input_gate)(
        weights, (uint64_t)hidden_size * input_size + input_row,
        bih_base + hidden_size + hidden, p.x, input_base, input_size);
    const float u1 = NVK_CELLS_FN(hidden_gate)(
        weights, hidden_size,
        whh_base + (uint64_t)hidden_size * hidden_size + hidden_row,
        bhh_base + hidden_size + hidden, previous_output_base, first_step,
        p.y, p.hx, hx_batch_offset, hx_hidden_stride);
    const float a2 = NVK_CELLS_FN(input_gate)(
        weights, (uint64_t)2u * hidden_size * input_size + input_row,
        bih_base + 2u * hidden_size + hidden, p.x, input_base, input_size);
    const float u2 = NVK_CELLS_FN(hidden_gate)(
        weights, hidden_size,
        whh_base + (uint64_t)2u * hidden_size * hidden_size + hidden_row,
        bhh_base + 2u * hidden_size + hidden, previous_output_base,
        first_step, p.y, p.hx, hx_batch_offset, hx_hidden_stride);
    const float reset_gate = NVK_CELLS_FN(sigmoid)(a0 + u0);
    const float update_gate = NVK_CELLS_FN(sigmoid)(a1 + u1);
    const float candidate = NVK_CELLS_FN(tanh)(a2 + reset_gate * u2);
    const float previous_hidden =
        first_step
            ? (p.hx ? NVK_CELLS_FN(ld)(p.hx, hx_batch_offset +
                                                (uint64_t)hidden *
                                                    hx_hidden_stride)
                    : 0.0f)
            : NVK_CELLS_FN(ld)(p.y, previous_output_base + hidden);
    hidden_value = (1.0f - update_gate) * candidate +
                   update_gate * previous_hidden;
    if (p.gate_values) {
      float *gates = (float *)(uintptr_t)p.gate_values;
      const uint64_t gate_base =
          (((uint64_t)time * batch_size + batch) * 4u) * hidden_size + hidden;
      gates[gate_base] = reset_gate;
      gates[gate_base + hidden_size] = update_gate;
      gates[gate_base + 2u * hidden_size] = candidate;
      gates[gate_base + 3u * hidden_size] = u2;
    }
  } else {
    const uint64_t whh_base = (uint64_t)hidden_size * input_size;
    const uint64_t bih_base = whh_base + (uint64_t)hidden_size * hidden_size;
    const uint64_t bhh_base = bih_base + hidden_size;
    const uint64_t input_row = (uint64_t)hidden * input_size;
    const uint64_t hidden_row = (uint64_t)hidden * hidden_size;
    const float pre = NVK_CELLS_FN(input_gate)(
                          weights, input_row, bih_base + hidden, p.x,
                          input_base, input_size) +
                      NVK_CELLS_FN(hidden_gate)(
                          weights, hidden_size, whh_base + hidden_row,
                          bhh_base + hidden, previous_output_base, first_step,
                          p.y, p.hx, hx_batch_offset, hx_hidden_stride);
    hidden_value = mode == NVK_CUDNN_RNN_CELLS_MODE_TANH
                       ? NVK_CELLS_FN(tanh)(pre)
                       : (pre > 0.0f ? pre : 0.0f);
  }

  NVK_CELLS_FN(st)(p.y, output_index, hidden_value);
  if (p.hidden_values)
    ((float *)(uintptr_t)p.hidden_values)[state_index] = hidden_value;
  const bool final_step = direction == 0u ? (int32_t)time + 1 == length
                                          : time == 0u;
  if (final_step) {
    if (p.hy)
      NVK_CELLS_FN(st)(p.hy, (uint64_t)batch * p.hy_batch_stride +
                                 (uint64_t)hidden * p.hy_hidden_stride,
                       hidden_value);
    if (p.cy && mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM)
      NVK_CELLS_FN(st)(p.cy, (uint64_t)batch * p.cy_batch_stride +
                                 (uint64_t)hidden * p.cy_hidden_stride,
                       cell_value);
  }
}

extern "C" __global__ void NVK_CELLS_FN(backward_delta)(
    const nvk_cudnn_rnn_cells_backward_delta_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t batch_size = p.batch_size;
  const uint32_t hidden_size = p.hidden_size;
  if (index >= batch_size * hidden_size)
    return;
  const uint32_t batch = index / hidden_size;
  const uint32_t hidden = index % hidden_size;
  const uint32_t time = p.time;
  const uint32_t direction = p.direction;
  const uint32_t num_directions = p.num_directions;
  const int32_t length = NVK_CELLS_FN(load_length)(
      p.lengths, p.max_sequence_length, batch);
  if ((int32_t)time >= length || length <= 0)
    return;

  const uint32_t mode = p.mode;
  const uint32_t gate_count = NVK_CELLS_FN(gate_count)(mode);
  const uint64_t state_index =
      ((uint64_t)time * batch_size + batch) * hidden_size + hidden;
  const bool final_step = direction == 0u ? (int32_t)time + 1 == length
                                          : time == 0u;
  const bool first_step = direction == 0u
                              ? time == 0u
                              : (int32_t)time + 1 == length;
  float total_dh = ((const float *)(uintptr_t)p.dh_carry)[index];
  if (p.dy) {
    total_dh += NVK_CELLS_FN(ld)(
        p.dy, ((uint64_t)time * batch_size + batch) *
                  (uint64_t)num_directions * hidden_size +
              direction * hidden_size + hidden);
  }
  if (final_step && p.dhy)
    total_dh += NVK_CELLS_FN(ld)(p.dhy, (uint64_t)batch * p.dhy_batch_stride +
                                            (uint64_t)hidden *
                                                p.dhy_hidden_stride);
  float *gate_delta = (float *)(uintptr_t)p.gate_delta;
  const uint64_t gate_delta_stride = (uint64_t)(2u * gate_count) * hidden_size;
  const uint64_t gate_delta_base =
      ((uint64_t)time * batch_size + batch) * gate_delta_stride;
  float *delta_base = gate_delta + gate_delta_base;
  const uint64_t ih_set_offset = 0;
  const uint64_t hh_set_offset = (uint64_t)gate_count * hidden_size;
  float direct_term = 0.0f;

  if (mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM) {
    const float *gates =
        (const float *)(uintptr_t)p.gate_base +
        (((uint64_t)time * batch_size + batch) * 4u) * hidden_size + hidden;
    const float input_gate = gates[0];
    const float forget_gate = gates[hidden_size];
    const float candidate = gates[2u * hidden_size];
    const float output_gate = gates[3u * hidden_size];
    const float cell_value =
        ((const float *)(uintptr_t)p.cell_base)[state_index];
    float previous_cell;
    if (first_step)
      previous_cell =
          p.cx ? NVK_CELLS_FN(ld)(p.cx, (uint64_t)batch * p.cx_batch_stride +
                                            (uint64_t)hidden *
                                                p.cx_hidden_stride)
               : 0.0f;
    else {
      const int64_t previous_time =
          direction == 0u ? (int64_t)time - 1 : (int64_t)time + 1;
      previous_cell =
          ((const float *)(uintptr_t)p.cell_base)[
              ((uint64_t)previous_time * batch_size + batch) * hidden_size +
              hidden];
    }
    const float tanh_cell = NVK_CELLS_FN(tanh)(cell_value);
    float dc_total = total_dh * output_gate * (1.0f - tanh_cell * tanh_cell);
    dc_total += ((float *)(uintptr_t)p.dc_carry)[index];
    if (final_step && p.dcy)
      dc_total += NVK_CELLS_FN(ld)(p.dcy, (uint64_t)batch * p.dcy_batch_stride +
                                              (uint64_t)hidden *
                                                  p.dcy_hidden_stride);
    const float d_output =
        total_dh * tanh_cell * output_gate * (1.0f - output_gate);
    const float d_forget = dc_total * previous_cell * forget_gate *
                           (1.0f - forget_gate);
    const float d_input =
        dc_total * candidate * input_gate * (1.0f - input_gate);
    const float d_candidate =
        dc_total * input_gate * (1.0f - candidate * candidate);
    ((float *)(uintptr_t)p.dc_carry)[index] = dc_total * forget_gate;
    delta_base[ih_set_offset + hidden] = d_input;
    delta_base[ih_set_offset + hidden_size + hidden] = d_forget;
    delta_base[ih_set_offset + 2u * hidden_size + hidden] = d_candidate;
    delta_base[ih_set_offset + 3u * hidden_size + hidden] = d_output;
    delta_base[hh_set_offset + hidden] = d_input;
    delta_base[hh_set_offset + hidden_size + hidden] = d_forget;
    delta_base[hh_set_offset + 2u * hidden_size + hidden] = d_candidate;
    delta_base[hh_set_offset + 3u * hidden_size + hidden] = d_output;
  } else if (mode == NVK_CUDNN_RNN_CELLS_MODE_GRU) {
    const float *gates =
        (const float *)(uintptr_t)p.gate_base +
        (((uint64_t)time * batch_size + batch) * 4u) * hidden_size + hidden;
    const float reset_gate = gates[0];
    const float update_gate = gates[hidden_size];
    const float candidate = gates[2u * hidden_size];
    const float recurrent_hn = gates[3u * hidden_size];
    float previous_hidden;
    if (first_step)
      previous_hidden =
          p.hx ? NVK_CELLS_FN(ld)(p.hx, (uint64_t)batch * p.hx_batch_stride +
                                              (uint64_t)hidden *
                                                  p.hx_hidden_stride)
               : 0.0f;
    else {
      const int64_t previous_time =
          direction == 0u ? (int64_t)time - 1 : (int64_t)time + 1;
      previous_hidden =
          ((const float *)(uintptr_t)p.hidden_base)[
              ((uint64_t)previous_time * batch_size + batch) * hidden_size +
              hidden];
    }
    const float dz_pre =
        total_dh * (previous_hidden - candidate) * update_gate *
        (1.0f - update_gate);
    const float dn_pre = total_dh * (1.0f - update_gate) *
                         (1.0f - candidate * candidate);
    const float dr_pre = dn_pre * recurrent_hn * reset_gate *
                         (1.0f - reset_gate);
    delta_base[ih_set_offset + hidden] = dr_pre;
    delta_base[ih_set_offset + hidden_size + hidden] = dz_pre;
    delta_base[ih_set_offset + 2u * hidden_size + hidden] = dn_pre;
    delta_base[hh_set_offset + hidden] = dr_pre;
    delta_base[hh_set_offset + hidden_size + hidden] = dz_pre;
    delta_base[hh_set_offset + 2u * hidden_size + hidden] =
        dn_pre * reset_gate;
    direct_term = total_dh * update_gate;
  } else {
    const float hidden_value =
        ((const float *)(uintptr_t)p.hidden_base)[state_index];
    const float derivative =
        mode == NVK_CUDNN_RNN_CELLS_MODE_TANH
            ? (1.0f - hidden_value * hidden_value)
            : (hidden_value > 0.0f ? 1.0f : 0.0f);
    const float d_pre = total_dh * derivative;
    delta_base[ih_set_offset + hidden] = d_pre;
    delta_base[hh_set_offset + hidden] = d_pre;
  }
  ((float *)(uintptr_t)p.dh_carry)[index] = direct_term;
}

extern "C" __global__ void NVK_CELLS_FN(backward_recurrent)(
    const nvk_cudnn_rnn_cells_backward_recurrent_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t batch_size = p.batch_size;
  const uint32_t hidden_size = p.hidden_size;
  if (index >= batch_size * hidden_size)
    return;
  const uint32_t batch = index / hidden_size;
  const uint32_t output_hidden = index % hidden_size;
  const int32_t length = NVK_CELLS_FN(load_length)(
      p.lengths, p.max_sequence_length, batch);
  if ((int32_t)p.time >= length || length <= 0)
    return;
  const uint32_t gate_count = NVK_CELLS_FN(gate_count)(p.mode);
  const uint64_t weights = p.layer_weights;
  const uint64_t whh_base =
      (uint64_t)gate_count * hidden_size * p.input_size;
  const float *delta = (const float *)(uintptr_t)p.gate_delta;
  const uint64_t delta_tb =
      ((uint64_t)p.time * batch_size + batch) *
      (uint64_t)(2u * gate_count) * hidden_size;
  const uint64_t hh_set = (uint64_t)gate_count * hidden_size;
  float sum = ((const float *)(uintptr_t)p.dh_carry)[index];
  for (uint32_t gate = 0; gate < gate_count; ++gate) {
    for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
      const float gradient =
          delta[delta_tb + hh_set + gate * hidden_size + hidden];
      sum += NVK_CELLS_FN(ld)(
                 weights, whh_base +
                              ((uint64_t)gate * hidden_size + hidden) *
                                  hidden_size +
                              output_hidden) *
             gradient;
    }
  }
  ((float *)(uintptr_t)p.dh_carry)[index] = sum;
}

extern "C" __global__ void NVK_CELLS_FN(backward_input)(
    const nvk_cudnn_rnn_cells_backward_input_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t batch_size = p.batch_size;
  const uint32_t feature_size = p.feature_size;
  if (index >= batch_size * feature_size)
    return;
  const uint32_t batch = index / feature_size;
  const uint32_t feature = index % feature_size;
  const int32_t length = NVK_CELLS_FN(load_length)(
      p.lengths, p.max_sequence_length, batch);
  if ((int32_t)p.time >= length || length <= 0)
    return;
  const uint32_t hidden_size = p.hidden_size;
  const uint32_t gate_count = NVK_CELLS_FN(gate_count)(p.mode);
  const uint64_t weights = p.layer_weights;
  const float *delta = (const float *)(uintptr_t)p.gate_delta;
  const uint64_t delta_tb =
      ((uint64_t)p.time * batch_size + batch) *
      (uint64_t)(2u * gate_count) * hidden_size;
  float sum = 0.0f;
  for (uint32_t gate = 0; gate < gate_count; ++gate) {
    for (uint32_t hidden = 0; hidden < hidden_size; ++hidden) {
      const float gradient =
          delta[delta_tb + gate * hidden_size + hidden];
      sum += NVK_CELLS_FN(ld)(
                 weights, ((uint64_t)gate * hidden_size + hidden) *
                              feature_size +
                          feature) *
             gradient;
    }
  }
  const uint64_t target_index =
      ((uint64_t)p.time * batch_size + batch) * feature_size + feature;
  NVK_CELLS_FN(st)(p.target, target_index,
                   NVK_CELLS_FN(ld)(p.target, target_index) + sum);
}

extern "C" __global__ void NVK_CELLS_FN(backward_finish)(
    const nvk_cudnn_rnn_cells_backward_finish_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t batch_size = p.batch_size;
  const uint32_t hidden_size = p.hidden_size;
  if (index >= batch_size * hidden_size)
    return;
  const uint32_t batch = index / hidden_size;
  const uint32_t hidden = index % hidden_size;
  const int32_t length = NVK_CELLS_FN(load_length)(
      p.lengths, p.max_sequence_length, batch);
  float dhx_value = 0.0f;
  float dcx_value = 0.0f;
  if (length > 0) {
    dhx_value = ((const float *)(uintptr_t)p.dh_carry)[index];
    if (p.mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM)
      dcx_value = ((const float *)(uintptr_t)p.dc_carry)[index];
  } else {
    if (p.dhy)
      dhx_value =
          NVK_CELLS_FN(ld)(p.dhy, (uint64_t)batch * p.dhy_batch_stride +
                                      (uint64_t)hidden * p.dhy_hidden_stride);
    if (p.mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM && p.dcy)
      dcx_value =
          NVK_CELLS_FN(ld)(p.dcy, (uint64_t)batch * p.dcy_batch_stride +
                                      (uint64_t)hidden * p.dcy_hidden_stride);
  }
  if (p.dhx)
    NVK_CELLS_FN(st)(p.dhx, (uint64_t)batch * p.dhx_batch_stride +
                                (uint64_t)hidden * p.dhx_hidden_stride,
                     dhx_value);
  if (p.dcx && p.mode == NVK_CUDNN_RNN_CELLS_MODE_LSTM)
    NVK_CELLS_FN(st)(p.dcx, (uint64_t)batch * p.dcx_batch_stride +
                                (uint64_t)hidden * p.dcx_hidden_stride,
                     dcx_value);
}

extern "C" __global__ void NVK_CELLS_FN(wgrad_ih)(
    const nvk_cudnn_rnn_cells_wgrad_ih_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t gate_count = p.gate_count;
  const uint32_t hidden_size = p.hidden_size;
  const uint32_t feature_size = p.feature_size;
  if (index >= gate_count * hidden_size * feature_size)
    return;
  const uint32_t feature = index % feature_size;
  const uint32_t row = index / feature_size;
  const uint32_t hidden = row % hidden_size;
  const uint32_t gate = row / hidden_size;
  const float *delta = (const float *)(uintptr_t)p.dgate_base;
  const uint64_t x = p.x;
  const float *prev0 = (const float *)(uintptr_t)p.prev_hidden0;
  const float *prev1 = (const float *)(uintptr_t)p.prev_hidden1;
  const uint64_t delta_stride =
      (uint64_t)(2u * gate_count) * hidden_size;
  const uint64_t delta_gate_offset = (uint64_t)gate * hidden_size + hidden;
  float sum = 0.0f;
  for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
    const int32_t length = NVK_CELLS_FN(load_length)(
        p.lengths, p.max_sequence_length, batch);
    for (uint32_t time = 0; time < (uint32_t)length; ++time) {
      float input_value;
      if (!p.use_prev) {
        input_value = NVK_CELLS_FN(ld)(
            x, ((uint64_t)time * p.batch_size + batch) * feature_size +
                   feature);
      } else if (feature < hidden_size) {
        input_value =
            prev0[((uint64_t)time * p.batch_size + batch) * hidden_size +
                  feature];
      } else {
        input_value =
            prev1[((uint64_t)time * p.batch_size + batch) * hidden_size +
                  (feature - hidden_size)];
      }
      const float gradient =
          delta[((uint64_t)time * p.batch_size + batch) * delta_stride +
                delta_gate_offset];
      sum += input_value * gradient;
    }
  }
  const uint64_t output_index =
      ((uint64_t)gate * hidden_size + hidden) * feature_size + feature;
  if (p.add_grad)
    sum += NVK_CELLS_FN(ld)(p.layer_dweight, output_index);
  NVK_CELLS_FN(st)(p.layer_dweight, output_index, sum);
}

extern "C" __global__ void NVK_CELLS_FN(wgrad_hh)(
    const nvk_cudnn_rnn_cells_wgrad_hh_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t gate_count = p.gate_count;
  const uint32_t hidden_size = p.hidden_size;
  if (index >= gate_count * hidden_size * hidden_size)
    return;
  const uint32_t previous_hidden = index % hidden_size;
  const uint32_t row = index / hidden_size;
  const uint32_t hidden = row % hidden_size;
  const uint32_t gate = row / hidden_size;
  const uint32_t input_size = p.input_size;
  const uint64_t whh_base =
      (uint64_t)gate_count * hidden_size * input_size;
  const float *delta = (const float *)(uintptr_t)p.dgate_base;
  const uint64_t delta_stride =
      (uint64_t)(2u * gate_count) * hidden_size;
  const uint64_t delta_offset =
      ((uint64_t)gate_count + gate) * hidden_size + hidden;
  const float *hidden_base = (const float *)(uintptr_t)p.hidden_base;
  const uint64_t hx = p.hx;
  float sum = 0.0f;
  for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
    const int32_t length = NVK_CELLS_FN(load_length)(
        p.lengths, p.max_sequence_length, batch);
    for (uint32_t time = 0; time < (uint32_t)length; ++time) {
      const bool first_step =
          p.direction == 0u ? time == 0u : (int32_t)time + 1 == length;
      float previous_value;
      if (first_step)
        previous_value =
            hx ? NVK_CELLS_FN(ld)(hx, (uint64_t)batch * p.hx_batch_stride +
                                          (uint64_t)previous_hidden *
                                              p.hx_hidden_stride)
               : 0.0f;
      else {
        const int64_t previous_time =
            p.direction == 0u ? (int64_t)time - 1 : (int64_t)time + 1;
        previous_value =
            hidden_base[((uint64_t)previous_time * p.batch_size + batch) *
                            hidden_size +
                        previous_hidden];
      }
      const float gradient =
          delta[((uint64_t)time * p.batch_size + batch) * delta_stride +
                delta_offset];
      sum += previous_value * gradient;
    }
  }
  const uint64_t output_index =
      whh_base + ((uint64_t)gate * hidden_size + hidden) * hidden_size +
      previous_hidden;
  if (p.add_grad)
    sum += NVK_CELLS_FN(ld)(p.layer_dweight, output_index);
  NVK_CELLS_FN(st)(p.layer_dweight, output_index, sum);
}

extern "C" __global__ void NVK_CELLS_FN(wgrad_bias)(
    const nvk_cudnn_rnn_cells_wgrad_bias_f32_params p) {
  const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                         (uint32_t)threadIdx.x;
  const uint32_t gate_count = p.gate_count;
  const uint32_t hidden_size = p.hidden_size;
  if (index >= 2u * gate_count * hidden_size)
    return;
  const bool recurrent = index >= gate_count * hidden_size;
  const uint32_t local_index =
      recurrent ? index - gate_count * hidden_size : index;
  const uint32_t gate = local_index / hidden_size;
  const uint32_t hidden = local_index % hidden_size;
  const float *delta = (const float *)(uintptr_t)p.dgate_base;
  const uint64_t delta_stride =
      (uint64_t)(2u * gate_count) * hidden_size;
  const uint64_t delta_offset =
      (recurrent ? (uint64_t)gate_count + gate : (uint64_t)gate) *
          hidden_size +
      hidden;
  float sum = 0.0f;
  for (uint32_t batch = 0; batch < p.batch_size; ++batch) {
    const int32_t length = NVK_CELLS_FN(load_length)(
        p.lengths, p.max_sequence_length, batch);
    for (uint32_t time = 0; time < (uint32_t)length; ++time) {
      sum += delta[((uint64_t)time * p.batch_size + batch) * delta_stride +
                   delta_offset];
    }
  }
  const uint64_t bias_base =
      (uint64_t)gate_count * hidden_size * p.input_size +
      (uint64_t)gate_count * hidden_size * hidden_size;
  const uint64_t output_index =
      bias_base +
      (recurrent ? (uint64_t)gate_count * hidden_size : 0u) +
      (uint64_t)gate * hidden_size + hidden;
  if (p.add_grad)
    sum += NVK_CELLS_FN(ld)(p.layer_dweight, output_index);
  NVK_CELLS_FN(st)(p.layer_dweight, output_index, sum);
}

/* SEQ_MAJOR_PACKED <-> internal SEQ_MAJOR_UNPACKED staging.
 * Invalid (padded) rows in the unpacked layout are zeroed so downstream
 * kernels never observe uninitialised input; packing skips them. */
extern "C" __global__ void NVK_CELLS_FN(unpack)(
    const nvk_cudnn_rnn_cells_pack_f32_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  const uint64_t vector_size = (uint64_t)p.vector_size;
  const uint64_t total =
      (uint64_t)p.max_sequence_length * (uint64_t)p.batch_size * vector_size;
  if (index >= total)
    return;
  const uint32_t vector = (uint32_t)(index % vector_size);
  const uint64_t row = index / vector_size;
  const uint32_t batch = (uint32_t)(row % p.batch_size);
  const uint32_t time = (uint32_t)(row / p.batch_size);
  const int32_t length = NVK_CELLS_FN(load_length)(
      p.lengths, p.max_sequence_length, batch);
  if (length <= 0 || (int32_t)time >= length) {
    NVK_CELLS_FN(st)(p.dst, index, 0.0f);
    return;
  }
  int32_t offset = 0;
  asm volatile("ld.global.s32 %0, [%1];"
               : "=r"(offset)
               : "l"(p.offsets + (uint64_t)time * sizeof(int32_t)));
  const uint64_t packed_index =
      (uint64_t)(uint32_t)offset * vector_size +
      (uint64_t)batch * vector_size + vector;
  NVK_CELLS_FN(st)(p.dst, index, NVK_CELLS_FN(ld)(p.src, packed_index));
}

extern "C" __global__ void NVK_CELLS_FN(pack)(
    const nvk_cudnn_rnn_cells_pack_f32_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  const uint64_t vector_size = (uint64_t)p.vector_size;
  const uint64_t total =
      (uint64_t)p.max_sequence_length * (uint64_t)p.batch_size * vector_size;
  if (index >= total)
    return;
  const uint32_t vector = (uint32_t)(index % vector_size);
  const uint64_t row = index / vector_size;
  const uint32_t batch = (uint32_t)(row % p.batch_size);
  const uint32_t time = (uint32_t)(row / p.batch_size);
  const int32_t length = NVK_CELLS_FN(load_length)(
      p.lengths, p.max_sequence_length, batch);
  if (length <= 0 || (int32_t)time >= length)
    return;
  int32_t offset = 0;
  asm volatile("ld.global.s32 %0, [%1];"
               : "=r"(offset)
               : "l"(p.offsets + (uint64_t)time * sizeof(int32_t)));
  const uint64_t packed_index =
      (uint64_t)(uint32_t)offset * vector_size +
      (uint64_t)batch * vector_size + vector;
  NVK_CELLS_FN(st)(p.dst, packed_index, NVK_CELLS_FN(ld)(p.src, index));
}
