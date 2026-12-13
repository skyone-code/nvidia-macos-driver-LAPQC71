#include <cufft.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The cufftCreate + cufftMakePlan{1d,2d} route is what real callers use; the
 * convenience cufftPlan{1d,2d} constructors take a different path. These
 * checks cover the ready-plan entry points against a CPU DFT. */

enum { kN = 8, kBatch = 2, kX = 4, kY = 5, kGuard = 1 };

static const float kSentinel = -913.25f;

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            cudaGetErrorString(status), (int)status);
    return 0;
}

static int check_cufft(cufftResult status, const char *operation)
{
    if (status == CUFFT_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: cuFFT status %d\n", operation, (int)status);
    return 0;
}

static cufftComplex sample_value(int batch, int index)
{
    return (cufftComplex){(float)((batch + 2 * index) % 7 - 3),
                          (float)((2 * batch + 3 * index) % 9 - 4)};
}

/* Forward DFT of one packed transform of length length at stride 1, with the
 * unnormalized inverse convention cuFFT uses for CUFFT_FORWARD. */
static void reference_dft_1d(const cufftComplex *input, cufftComplex *output,
                             int length)
{
    const double tau = 6.283185307179586476925286766559;
    for (int k = 0; k < length; ++k) {
        double sum_real = 0.0;
        double sum_imaginary = 0.0;
        for (int n = 0; n < length; ++n) {
            const double angle = -tau * (double)k * n / (double)length;
            const cufftComplex value = input[n];
            const double cosine = cos(angle);
            const double sine = sin(angle);
            sum_real += (double)value.x * cosine - (double)value.y * sine;
            sum_imaginary += (double)value.x * sine + (double)value.y * cosine;
        }
        output[k] = (cufftComplex){(float)sum_real, (float)sum_imaginary};
    }
}

static void reference_dft_2d(const cufftComplex *input, cufftComplex *output)
{
    const double tau = 6.283185307179586476925286766559;
    for (int kx = 0; kx < kX; ++kx) {
        for (int ky = 0; ky < kY; ++ky) {
            double sum_real = 0.0;
            double sum_imaginary = 0.0;
            for (int x = 0; x < kX; ++x) {
                for (int y = 0; y < kY; ++y) {
                    const double phase =
                        (double)kx * x / kX + (double)ky * y / kY;
                    const double angle = -tau * phase;
                    const cufftComplex value = input[x * kY + y];
                    const double cosine = cos(angle);
                    const double sine = sin(angle);
                    sum_real +=
                        (double)value.x * cosine - (double)value.y * sine;
                    sum_imaginary +=
                        (double)value.x * sine + (double)value.y * cosine;
                }
            }
            output[kx * kY + ky] =
                (cufftComplex){(float)sum_real, (float)sum_imaginary};
        }
    }
}

static int compare_values(const cufftComplex *actual,
                          const cufftComplex *expected, size_t count,
                          const char *label)
{
    for (size_t index = 0; index < count; ++index) {
        if (fabsf(actual[index].x - expected[index].x) > 1.0e-4f ||
            fabsf(actual[index].y - expected[index].y) > 1.0e-4f) {
            fprintf(stderr, "%s mismatch at %zu: (%g,%g) expected (%g,%g)\n",
                    label, index, actual[index].x, actual[index].y,
                    expected[index].x, expected[index].y);
            return 0;
        }
    }
    return 1;
}

static int copy_guarded(const cufftComplex *host, cufftComplex **device,
                        size_t span, const char *label)
{
    char operation[96];
    snprintf(operation, sizeof(operation), "cudaMalloc %s", label);
    if (!check_cuda(cudaMalloc((void **)device, span * sizeof(cufftComplex)),
                    operation))
        return 0;
    snprintf(operation, sizeof(operation), "initialize %s", label);
    return check_cuda(cudaMemcpy(*device, host, span * sizeof(cufftComplex),
                                 cudaMemcpyHostToDevice),
                      operation);
}

static int run_ready_1d(void)
{
    const size_t count = (size_t)kN * kBatch;
    const size_t span = count + 2u * kGuard;
    /* A rank-1 plan needs two output-sized buffers; the rank-2 and rank-3
     * paths add a transpose buffer on top of that. */
    const size_t expected_size = 2u * count * sizeof(cufftComplex);
    cufftHandle plan = 0;
    cufftComplex *host_input = NULL, *host_output = NULL;
    cufftComplex *host_reference = NULL;
    cufftComplex *device_input = NULL, *device_output = NULL;
    size_t size = 0;
    int passed = 0;

    host_input = malloc(span * sizeof(*host_input));
    host_output = malloc(span * sizeof(*host_output));
    host_reference = malloc(count * sizeof(*host_reference));
    if (!host_input || !host_output || !host_reference)
        goto cleanup;
    for (size_t index = 0; index < span; ++index) {
        host_input[index] = (cufftComplex){kSentinel, kSentinel};
        host_output[index] = (cufftComplex){kSentinel, kSentinel};
    }
    for (int batch = 0; batch < kBatch; ++batch)
        for (int index = 0; index < kN; ++index)
            host_input[kGuard + (size_t)batch * kN + (size_t)index] =
                sample_value(batch, index);

    if (!copy_guarded(host_input, &device_input, span, "ready 1d input") ||
        !copy_guarded(host_output, &device_output, span, "ready 1d output") ||
        !check_cufft(cufftCreate(&plan), "cufftCreate ready 1d"))
        goto cleanup;

    if (!check_cufft(cufftGetSize1d(plan, kN, CUFFT_C2C, kBatch, &size),
                     "cufftGetSize1d") ||
        size != expected_size) {
        fprintf(stderr, "cufftGetSize1d returned %zu, expected %zu\n", size,
                expected_size);
        goto cleanup;
    }
    size = 0;
    if (!check_cufft(cufftMakePlan1d(plan, kN, CUFFT_C2C, kBatch, &size),
                     "cufftMakePlan1d") ||
        size != expected_size) {
        fprintf(stderr, "cufftMakePlan1d returned %zu, expected %zu\n", size,
                expected_size);
        goto cleanup;
    }
    size = 0;
    if (!check_cufft(cufftGetSize(plan, &size), "cufftGetSize after 1d plan") ||
        size != expected_size) {
        fprintf(stderr, "cufftGetSize reported %zu after cufftMakePlan1d\n",
                size);
        goto cleanup;
    }
    if (cufftGetSize1d(plan, 0, CUFFT_C2C, kBatch, &size) == CUFFT_SUCCESS) {
        fputs("cufftGetSize1d accepted a zero length\n", stderr);
        goto cleanup;
    }

    for (int batch = 0; batch < kBatch; ++batch)
        reference_dft_1d(host_input + kGuard + (size_t)batch * kN,
                         host_reference + (size_t)batch * kN, kN);
    if (!check_cufft(cufftExecC2C(plan, device_input + kGuard,
                                  device_output + kGuard, CUFFT_FORWARD),
                     "ready 1d forward") ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize ready 1d forward") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               span * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "copy ready 1d output") ||
        !compare_values(host_output + kGuard, host_reference, count,
                        "ready 1d forward"))
        goto cleanup;
    if (host_output[0].x != kSentinel || host_output[span - 1].x != kSentinel) {
        fputs("ready 1d forward changed an output guard\n", stderr);
        goto cleanup;
    }

    if (!check_cufft(cufftExecC2C(plan, device_output + kGuard,
                                  device_output + kGuard, CUFFT_INVERSE),
                     "ready 1d in-place inverse") ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize ready 1d inverse") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               span * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "copy ready 1d inverse"))
        goto cleanup;
    for (size_t index = 0; index < count; ++index) {
        const cufftComplex actual = host_output[kGuard + index];
        const cufftComplex original =
            sample_value((int)(index / kN), (int)(index % kN));
        if (fabsf(actual.x - original.x * (float)kN) > 1.0e-4f ||
            fabsf(actual.y - original.y * (float)kN) > 1.0e-4f) {
            fputs("ready 1d inverse normalization differs from cuFFT\n",
                  stderr);
            goto cleanup;
        }
    }
    puts("PASS cufftMakePlan1d/GetSize1d batched C2C against CPU DFT");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    free(host_input);
    free(host_output);
    free(host_reference);
    return passed;
}

static int run_ready_2d(void)
{
    const size_t count = (size_t)kX * kY;
    const size_t span = count + 2u * kGuard;
    const size_t expected_size = 3u * count * sizeof(cufftComplex);
    cufftHandle plan = 0;
    cufftComplex *host_input = NULL, *host_output = NULL;
    cufftComplex *host_reference = NULL;
    cufftComplex *device_input = NULL, *device_output = NULL;
    size_t size = 0;
    int passed = 0;

    host_input = malloc(span * sizeof(*host_input));
    host_output = malloc(span * sizeof(*host_output));
    host_reference = malloc(count * sizeof(*host_reference));
    if (!host_input || !host_output || !host_reference)
        goto cleanup;
    for (size_t index = 0; index < span; ++index) {
        host_input[index] = (cufftComplex){kSentinel, kSentinel};
        host_output[index] = (cufftComplex){kSentinel, kSentinel};
    }
    for (int index = 0; index < (int)count; ++index)
        host_input[kGuard + (size_t)index] = sample_value(0, index);

    if (!copy_guarded(host_input, &device_input, span, "ready 2d input") ||
        !copy_guarded(host_output, &device_output, span, "ready 2d output") ||
        !check_cufft(cufftCreate(&plan), "cufftCreate ready 2d"))
        goto cleanup;

    if (!check_cufft(cufftGetSize2d(plan, kX, kY, CUFFT_C2C, &size),
                     "cufftGetSize2d") ||
        size != expected_size) {
        fprintf(stderr, "cufftGetSize2d returned %zu, expected %zu\n", size,
                expected_size);
        goto cleanup;
    }
    size = 0;
    if (!check_cufft(cufftMakePlan2d(plan, kX, kY, CUFFT_C2C, &size),
                     "cufftMakePlan2d") ||
        size != expected_size) {
        fprintf(stderr, "cufftMakePlan2d returned %zu, expected %zu\n", size,
                expected_size);
        goto cleanup;
    }

    reference_dft_2d(host_input + kGuard, host_reference);
    if (!check_cufft(cufftExecC2C(plan, device_input + kGuard,
                                  device_output + kGuard, CUFFT_FORWARD),
                     "ready 2d forward") ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize ready 2d forward") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               span * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "copy ready 2d output") ||
        !compare_values(host_output + kGuard, host_reference, count,
                        "ready 2d forward"))
        goto cleanup;
    if (host_output[0].x != kSentinel || host_output[span - 1].x != kSentinel) {
        fputs("ready 2d forward changed an output guard\n", stderr);
        goto cleanup;
    }
    puts("PASS cufftMakePlan2d/GetSize2d C2C against CPU DFT");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    free(host_input);
    free(host_output);
    free(host_reference);
    return passed;
}

int main(void)
{
    if (!run_ready_1d() || !run_ready_2d())
        return 1;
    return 0;
}
