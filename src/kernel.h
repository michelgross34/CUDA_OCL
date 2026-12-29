#pragma once

#include <stddef.h>
#include "complex_types.h"

#if defined(USE_OPENCL) || defined(CUDA_KERNELS_STATIC)
#define CUDA_KERNELS_API
#elif defined(CUDA_KERNELS_EXPORTS)
#define CUDA_KERNELS_API __declspec(dllexport)
#else
#define CUDA_KERNELS_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Typed C interface, identical for FP32 and FP64. */
CUDA_KERNELS_API GpuStatus add_complex(
    ComplexGPUPtr a, ComplexGPUPtr b, ComplexGPUPtr c, size_t n);
CUDA_KERNELS_API GpuStatus substract_complex(
    ComplexGPUPtr a, ComplexGPUPtr b, ComplexGPUPtr c, size_t n);
CUDA_KERNELS_API GpuStatus scale_complex(ComplexGPUPtr a, Real factor, size_t n);
CUDA_KERNELS_API GpuStatus gpu_fft_backend(ComplexGPUPtr data, size_t n, int inverse);
CUDA_KERNELS_API GpuStatus gpu_fft_backend_shutdown(void);

#ifdef __cplusplus
}
#endif
