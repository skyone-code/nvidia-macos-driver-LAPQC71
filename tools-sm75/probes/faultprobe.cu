/*
 * faultprobe -- deliberate GPU fault probe for the sm_75 NVK-CUDA stack.
 *
 * Reads from a runtime-supplied, never-mapped address so LLVM cannot fold
 * it away (a literal NULL read is UB and gets optimized out -- verified).
 * Expected behaviour: the kernel silently crashes (the NVRM kext has no
 * fault reporting), the completion wait times out (NVK_CUDA_WAIT_NS, s),
 * and the context is quarantined for the rest of the process.
 *
 * Build (from a shell with ai-sm75/env.sh sourced):
 *   $SDK/bin/compile-cu-object --cuda-gpu-arch=sm_75 -o faultprobe.o faultprobe.cu
 *   $CLANG -o faultprobe faultprobe.o -L<build-sm75> -lcudart -isysroot "$MACOS_SYSROOT"
 *
 * Triage alongside: sysctl debug.nvrm_isr_count debug.nvrm_isr_handled
 */
#include <stdio.h>
#include <time.h>
#include <cuda_runtime.h>

__global__ void faulting_kernel(float *out, uintptr_t bad_addr) {
    float *bad = (float *)bad_addr;
    out[threadIdx.x] = bad[0] + 1.0f;
}

static void run_one(uintptr_t bad, const char *label) {
    float *out; cudaMalloc(&out, 64); cudaMemset(out, 0, 64);
    printf("[%s] launching (bad=0x%llx) at %lld\n", label, (unsigned long long)bad, (long long)time(NULL));
    fflush(stdout);
    faulting_kernel<<<1, 32>>>(out, bad);
    cudaError_t e = cudaDeviceSynchronize();
    printf("[%s] sync at %lld: %d (%s)\n", label, (long long)time(NULL), (int)e, cudaGetErrorString(e));
    float h[2]; cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost);
    printf("[%s] out[0]=%f out[1]=%f\n", label, h[0], h[1]);
    cudaFree(out);
}

int main(void) {
    run_one(0x100000000000ull, "16TB");   /* outside every mapping */
    run_one(0x1000ull, "4KB");            /* low guard hole */
    run_one(0x0ull, "NULL");              /* classic null deref */
    return 0;
}
