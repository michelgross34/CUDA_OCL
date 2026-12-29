#pragma once

#include "kernel.h"

#ifdef __cplusplus
extern "C" {
#endif

CUDA_KERNELS_API GpuStatus blas_shutdown(void);
CUDA_KERNELS_API GpuStatus gpu_dot_complex(
    ComplexGPUPtr a, ComplexGPUPtr b, size_t n,
    int conjugate_b, Complex* result);

#ifdef __cplusplus
}
#endif
