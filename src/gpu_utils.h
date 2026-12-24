#pragma once

#include "complex_types.h"

#ifdef __cplusplus
extern "C" {
#endif

GpuStatus gpu_initialize(void);
GpuStatus gpu_synchronize(void);
GpuStatus gpu_shutdown(void);
const char* gpu_error_string(GpuStatus status);

GpuStatus allocate_gpu(ComplexGPUPtr* dst, size_t n);
GpuStatus free_gpu(ComplexGPUPtr* ptr);
GpuStatus copy_cpu_to_gpu(ComplexGPUPtr dst, ComplexCPUPtr src, size_t n);
GpuStatus copy_gpu_to_cpu(ComplexCPUPtr dst, ComplexGPUPtr src, size_t n);
GpuStatus gpu_fft(ComplexGPUPtr data, size_t n, int inverse);

/* Contiguous GPU vectors; returns the scalar on the CPU.
   conjugate_b: 0 = sum(a[i] * b[i]), 1 = sum(a[i] * conj(b[i])).
   An empty sum returns zero. */
GpuStatus gpu_dot_complex(ComplexGPUPtr a, ComplexGPUPtr b, size_t n,
                          int conjugate_b, Complex* result);

#ifdef __cplusplus
}
#endif
