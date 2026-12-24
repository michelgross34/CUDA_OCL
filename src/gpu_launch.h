#pragma once
#include "complex_types.h"

/* Host-side kernel identity and argument ABI. */
#ifdef USE_OPENCL
typedef const char* GpuKernel;
typedef cl_ulong GpuCount;
#define GPU_KERNEL(name) #name
#define GPU_INVALID_VALUE CL_INVALID_VALUE
#else
typedef const void* GpuKernel;
typedef size_t GpuCount;
#define GPU_KERNEL(name) ((const void*)(name))
#define GPU_INVALID_VALUE cudaErrorInvalidValue
#endif

typedef struct {
    size_t size;
    const void* value;
} GpuKernelArg;

#ifdef __cplusplus
extern "C" {
#endif

GpuStatus gpu_launch_kernel(GpuKernel kernel, unsigned dimensions,
                            const size_t* grid, const size_t* block,
                            const GpuKernelArg* args, unsigned count);
GpuStatus gpu_launch_1d(GpuKernel kernel, size_t n,
                        const GpuKernelArg* args, unsigned count);

#ifdef __cplusplus
}
#endif
