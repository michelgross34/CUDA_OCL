#pragma once

#include "complex_types.h"
#include "gpu_launch.h"

#ifdef USE_OPENCL
#ifdef __cplusplus
extern "C" {
#endif

/* Private interface between the OpenCL runtime and kernel wrappers. */
cl_command_queue ocl_get_queue(void);
cl_context ocl_get_context(void);
cl_device_id ocl_get_device(void);
const char* ocl_error_string(GpuStatus status);
GpuStatus ocl_initialize(void);
GpuStatus ocl_synchronize(void);
GpuStatus ocl_shutdown(void);
GpuStatus ocl_release_kernels(void);
GpuStatus ocl_release_runtime(void);
GpuStatus ocl_get_block_size(GpuKernel kernel, size_t* block);
GpuStatus ocl_launch_kernel(GpuKernel kernel, unsigned dimensions,
                            const size_t* grid, const size_t* block,
                            const GpuKernelArg* args, unsigned count);

#ifdef __cplusplus
}
#endif
#endif
