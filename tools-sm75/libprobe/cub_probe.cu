// CUB 探测：验证 cub/cub.cuh 在本机 clang(nocudainc) + sm_75 下可编译
#include <cub/cub.cuh>

// 1) 设备端 block 级原语（会产生真实 kernel 入口）
__global__ void block_reduce_probe(const float* in, float* out, int n) {
    typedef cub::BlockReduce<float, 256> BlockReduceT;
    __shared__ typename BlockReduceT::TempStorage temp;
    float v = (threadIdx.x < (unsigned)n) ? in[threadIdx.x] : 0.0f;
    float s = BlockReduceT(temp).Sum(v);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

// 2) warp 级 / 排序 / run-length 原语
__global__ void warp_scan_probe(const float* in, float* out) {
    typedef cub::WarpScan<float> WarpScanT;
    __shared__ typename WarpScanT::TempStorage temp;
    float v = in[threadIdx.x % 32];
    WarpScanT(temp).InclusiveSum(v, v);
    out[threadIdx.x % 32] = v;
}

// 3) 主机侧 device-wide 算法：仅解析/实例化签名，不做 host codegen
void host_wide_algorithms(const float* d_in, float* d_out, int n) {
    void* tmp = nullptr;
    size_t bytes = 0;
    cub::DeviceReduce::Sum(tmp, bytes, d_in, d_out, n);
    cub::DeviceScan::InclusiveSum(tmp, bytes, d_in, d_out, n);
    cub::DeviceSelect::Unique(tmp, bytes, d_in, d_out, (int*)nullptr, n);
    cub::DeviceRadixSort::SortKeys(tmp, bytes, (int*)d_in, (int*)d_out, n);
}
