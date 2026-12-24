#pragma once

#include "complex_types.h"

#ifdef USE_OPENCL
#ifdef __cplusplus
extern "C" {
#endif

/* Private interface between the OpenCL runtime and kernel wrappers. */
cl_command_queue ocl_get_queue(void);
cl_context ocl_get_context(void);
cl_device_id ocl_get_device(void);
GpuStatus ocl_initialize_kernels(cl_context context, cl_device_id device);
GpuStatus ocl_release_kernels(void);

#ifdef __cplusplus
}
#endif
#endif
