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

#ifdef __cplusplus
}
#endif
