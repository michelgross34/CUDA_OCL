#include "kernel.h"
#include "gpu_utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

//----------------------------
static int check_gpu(GpuStatus status, const char* operation)
{
    if (status == GPU_SUCCESS)
        return 1;
    fprintf(stderr, "%s: %s (%d)\n", operation, gpu_error_string(status), (int)status);
    return 0;
}

#define GPU_CHECK(call) do { \
    if (!check_gpu((call), #call)) \
        goto cleanup; \
} while (0)

//----------------------------
int main(void)
{
    const size_t n = 100003; /* Not a multiple of the block size. */
#if COMPLEX_PRECISION == 32
    const double tolerance = 1e-6;
#else
    const double tolerance = 1e-12;
#endif

    ComplexCPUPtr a = {NULL}, b = {NULL}, c = {NULL};
    ComplexGPUPtr d_a = {NULL}, d_b = {NULL}, d_c = {NULL}, d_fft = {NULL};
    double max_error = 0.0;
    int valid = 1;
    int result = EXIT_FAILURE;
    size_t i;

    /* Allocate and initialize CPU arrays. */
    a.ptr = malloc(n * sizeof(Complex));
    b.ptr = malloc(n * sizeof(Complex));
    c.ptr = malloc(n * sizeof(Complex));
    if (!a.ptr || !b.ptr || !c.ptr)
    {
        fprintf(stderr, "CPU allocation failed\n");
        goto cleanup;
    }

    for (i = 0; i < n; ++i) {
        const Real x = (Real)i;
        a.ptr[i] = make_complex((Real)0.1 * x, (Real)-0.2 * x);
        b.ptr[i] = make_complex((Real)1 + (Real)0.3 * x,
                                (Real)2 + (Real)0.4 * x);
    }

    /* Allocate GPU arrays. */
    GPU_CHECK(gpu_initialize());
    GPU_CHECK(allocate_gpu(&d_a, n));
    GPU_CHECK(allocate_gpu(&d_b, n));
    GPU_CHECK(allocate_gpu(&d_c, n));
    GPU_CHECK(allocate_gpu(&d_fft, 1024));

    /* CPU -> GPU. */
    GPU_CHECK(copy_cpu_to_gpu(d_a, a, n));
    GPU_CHECK(copy_cpu_to_gpu(d_b, b, n));
    GPU_CHECK(copy_cpu_to_gpu(d_fft, a, 1024));

    /* Check both BLAS variants against an independent CPU reference. */
    for (int conjugate_b = 0; conjugate_b <= 1; ++conjugate_b) {
        Complex dot;
        double re = 0.0, im = 0.0, scale = 0.0;
        for (i = 0; i < n; ++i) {
            const double ar = a.ptr[i].x, ai = a.ptr[i].y;
            const double br = b.ptr[i].x;
            double bi;
            if (conjugate_b)
                bi = -(double)b.ptr[i].y;
            else
                bi = b.ptr[i].y;
            re += ar * br - ai * bi;
            im += ar * bi + ai * br;
            scale += (fabs(ar) + fabs(ai)) * (fabs(br) + fabs(bi));
        }
        GPU_CHECK(gpu_dot_complex(d_a, d_b, n, conjugate_b, &dot));
        const double error = fmax(fabs(dot.x - re), fabs(dot.y - im))
                           / fmax(1.0, scale);
        if (!isfinite(dot.x) || !isfinite(dot.y) || error > 8 * tolerance)
            valid = 0;
        const char* operation;
        if (conjugate_b)
            operation = "a * conj(b)";
        else
            operation = "a * b";
        printf("BLAS %s: (%g, %g), scaled error = %g\n",
               operation,
               (double)dot.x, (double)dot.y, error);
    }

    /* Launch the GPU kernel and synchronize. */
    GPU_CHECK(add_complex(d_a, d_b, d_c, n));
    GPU_CHECK(add_complex(d_a, d_b, d_c, n)); /* Exercise cached kernel reuse. */
    GPU_CHECK(gpu_synchronize());

    /* GPU -> CPU. */
    GPU_CHECK(copy_gpu_to_cpu(c, d_c, n));

    /* Independent CPU reference in the selected precision. */
    for (i = 0; i < n; ++i) {
        const Real re = a.ptr[i].x + b.ptr[i].x;
        const Real im = a.ptr[i].y + b.ptr[i].y;
        const double error = fmax(fabs((double)c.ptr[i].x - (double)re),
                                  fabs((double)c.ptr[i].y - (double)im));
        if (!isfinite(c.ptr[i].x) || !isfinite(c.ptr[i].y) ||
            error > tolerance)
            valid = 0;
        if (error > max_error)
            max_error = error;
        if (i < 5)
            printf("C[%zu] = (%g, %g)\n", i,
                   (double)c.ptr[i].x, (double)c.ptr[i].y);
    }

    printf("add_complex: max error = %g\n", max_error);
    max_error = 0.0;
    GPU_CHECK(substract_complex(d_a, d_b, d_c, n));
    GPU_CHECK(copy_gpu_to_cpu(c, d_c, n));
    for (i = 0; i < n; ++i) {
        const Real re = a.ptr[i].x - b.ptr[i].x;
        const Real im = a.ptr[i].y - b.ptr[i].y;
        const double error = fmax(fabs((double)c.ptr[i].x - (double)re),
                                  fabs((double)c.ptr[i].y - (double)im));
        if (!isfinite(c.ptr[i].x) || !isfinite(c.ptr[i].y) ||
            error > tolerance)
            valid = 0;
        if (error > max_error)
            max_error = error;
    }
    printf("substract_complex: max error = %g\n", max_error);
    max_error = 0.0;
    GPU_CHECK(scale_complex(d_c, (Real)-2, n));
    GPU_CHECK(copy_gpu_to_cpu(c, d_c, n));
    for (i = 0; i < n; ++i) {
        const Real re = (Real)-2 * (a.ptr[i].x - b.ptr[i].x);
        const Real im = (Real)-2 * (a.ptr[i].y - b.ptr[i].y);
        const double error = fmax(fabs((double)c.ptr[i].x - (double)re),
                                  fabs((double)c.ptr[i].y - (double)im));
        if (!isfinite(c.ptr[i].x) || !isfinite(c.ptr[i].y) ||
            error > tolerance)
            valid = 0;
        if (error > max_error)
            max_error = error;
    }
    printf("scale_complex: max error = %g\n", max_error);

    /* VkFFT round trip on the first power-of-two segment. */
    {
        const size_t fft_n = 1024;
        GPU_CHECK(gpu_fft(d_fft, fft_n, 0));
        GPU_CHECK(gpu_synchronize());
        GPU_CHECK(gpu_fft(d_fft, fft_n, 1));
        GPU_CHECK(gpu_synchronize());
        GPU_CHECK(copy_gpu_to_cpu(c, d_fft, fft_n));
        max_error = 0.0;
        for (i = 0; i < fft_n; ++i) {
            const Real re = a.ptr[i].x;
            const Real im = a.ptr[i].y;
            const double error = fmax(fabs((double)c.ptr[i].x - (double)re),
                                      fabs((double)c.ptr[i].y - (double)im));
            double fft_tolerance = tolerance * 100;
            if (COMPLEX_PRECISION == 32)
                fft_tolerance = 1e-3;
            if (!isfinite(c.ptr[i].x) || !isfinite(c.ptr[i].y) ||
            error > fft_tolerance)
                valid = 0;
            if (error > max_error)
                max_error = error;
        }
        printf("VkFFT forward/inverse round trip: max error = %g\n", max_error);
    }

    const char* result_text;
    if (valid)
        result_text = "PASS";
    else
        result_text = "FAIL";
    printf("Precision: FP%d (%zu bytes/complex)\n"
           "Elements: %zu\nMax error: %g\n%s\n",
           COMPLEX_PRECISION, sizeof(Complex), n, max_error,
           result_text);
    if (valid)
        result = EXIT_SUCCESS;
    else
        result = EXIT_FAILURE;

cleanup:
    /* Release partially allocated arrays on every exit path. */
    if (!check_gpu(free_gpu(&d_a), "free_gpu(d_a)"))
        result = EXIT_FAILURE;
    if (!check_gpu(free_gpu(&d_b), "free_gpu(d_b)"))
        result = EXIT_FAILURE;
    if (!check_gpu(free_gpu(&d_c), "free_gpu(d_c)"))
        result = EXIT_FAILURE;
    if (!check_gpu(free_gpu(&d_fft), "free_gpu(d_fft)"))
        result = EXIT_FAILURE;
    if (!check_gpu(gpu_shutdown(), "gpu_shutdown()"))
        result = EXIT_FAILURE;
    free(a.ptr);
    free(b.ptr);
    free(c.ptr);
    return result;
}
