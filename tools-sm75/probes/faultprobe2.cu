/*
 * faultprobe2 -- single-shot GPU write-fault probe.
 *
 * Stores to an address that is either:
 *   abs:0x<addr>      absolute VA
 *   rel:<offset>      cudaMalloc'd buffer + offset (inside the NVK VAS, unmapped)
 *
 * One fault per process: the CUDA-subset backend quarantines the context after
 * the first failed GPU wait, so later launches never execute.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

__global__ void wprobe(unsigned long long bad, float *out) {
    float *p = (float *)(unsigned long long)bad;
    *p = 1.0f;              /* store: write fault on an unmapped page */
    out[0] = 2.0f;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s abs:0xADDR | rel:OFFSET\n", argv[0]); return 2; }

    float *out = NULL;
    cudaError_t e = cudaMalloc((void **)&out, 64);
    if (e != cudaSuccess) { fprintf(stderr, "cudaMalloc: %s\n", cudaGetErrorString(e)); return 1; }
    cudaMemset(out, 0, 64);

    unsigned long long bad;
    if (!strncmp(argv[1], "abs:", 4)) {
        bad = strtoull(argv[1] + 4, NULL, 0);
    } else if (!strncmp(argv[1], "rel:", 4)) {
        bad = (unsigned long long)(uintptr_t)out + strtoull(argv[1] + 4, NULL, 0);
    } else {
        fprintf(stderr, "bad spec\n"); return 2;
    }

    printf("out=%p base=0x%llx bad=0x%llx\n",
           (void *)out, (unsigned long long)(uintptr_t)out, bad);
    fflush(stdout);

    wprobe<<<1, 1>>>(bad, out);
    e = cudaDeviceSynchronize();
    printf("sync: %d (%s)\n", (int)e, cudaGetErrorString(e));
    return 0;
}
