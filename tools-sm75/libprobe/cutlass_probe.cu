// CUTLASS 探测：CUTLASS 3.4.1 的 SIMT GEMM 在本机 clang + sm_75 下能否编译
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/functional.h>

// ATen 的 MixedDtypesLinear 一类代码走的就是 device::Gemm 这个入口
using GemmF32Simt = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::RowMajor,
    float, cutlass::layout::RowMajor,
    float, cutlass::arch::OpClassSimt,
    cutlass::arch::Sm75>;

void host_gemm_launch(const float* A, const float* B, float* C,
                      int m, int n, int k, float alpha, float beta,
                      void* workspace, unsigned long long ws_bytes,
                      void* stream) {
    cutlass::gemm::GemmCoord problem(m, n, k);
    typename GemmF32Simt::Arguments args(
        problem,
        typename GemmF32Simt::TensorRefA{const_cast<float*>(A), k},
        typename GemmF32Simt::TensorRefB{const_cast<float*>(B), n},
        typename GemmF32Simt::TensorRefC{const_cast<float*>(C), n},
        typename GemmF32Simt::TensorRefD{C, n},
        typename GemmF32Simt::EpilogueOutputOp::Params(alpha, beta));
    GemmF32Simt op;
    (void)op.can_implement(args);
    (void)op.get_workspace_size(args);
    (void)workspace;
    (void)ws_bytes;
    (void)stream;
}

// 设备端实例化：Array / NumericArrayConverter / functional —— CUTLASS 的
// 模板底座真正落到 NVPTX 后端，证明设备代码可以生成（而不只是解析头文件）。
__global__ void cutlass_device_probe(const float* in, float* out, int n) {
    cutlass::Array<float, 4> src;
    cutlass::Array<cutlass::half_t, 4> half_arr;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        src[i] = in[threadIdx.x * 4 + i];
    }

    cutlass::NumericArrayConverter<cutlass::half_t, float, 4> f32_to_f16;
    half_arr = f32_to_f16(src);

    cutlass::Array<float, 4> back;
    cutlass::NumericArrayConverter<float, cutlass::half_t, 4> f16_to_f32;
    back = f16_to_f32(half_arr);

    cutlass::plus<float> add;
    float acc = 0.0f;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = add(acc, back[i]);
    }
    out[threadIdx.x] = acc * (float)n;
}
