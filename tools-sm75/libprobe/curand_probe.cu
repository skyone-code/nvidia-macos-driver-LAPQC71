// cuRAND 探测：验证 curand_kernel.h（Philox/MRG/uniform/normal/poisson）在 sm_75 下可编译
#include <curand_kernel.h>

__global__ void curand_probe(unsigned long long seed, float* out) {
    curandStatePhilox4_32_10_t st;
    curand_init(seed, threadIdx.x, 0, &st);
    float4 u = curand_uniform4(&st);
    float2 nrm = curand_normal2(&st);
    unsigned int p = curand_poisson(&st, 3.0f);
    curandStateMRG32k3a_t mg;
    curand_init(seed, threadIdx.x, 0, &mg);
    float m = curand_uniform(&mg);
    out[threadIdx.x] = u.x * u.y + u.z * u.w + nrm.x + nrm.y + (float)p + m;
}
