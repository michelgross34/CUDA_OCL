#include "gpu_launch.h"
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>

enum { THREADS_PER_BLOCK = 256 };

#ifdef USE_OPENCL
#include "gpu_ocl_internal.h"
#include "kernel_device_source.h"
#include <stdio.h>
#include <string.h>

static cl_program program;
static cl_device_id program_device;

typedef struct KernelEntry {
    char* name;
    cl_kernel kernel;
    size_t block_size;
    cl_uint arg_count;
    struct KernelEntry* next;
} KernelEntry;

static KernelEntry* kernels;

GpuStatus ocl_release_kernels(void)
{
    cl_int result = CL_SUCCESS, status;
    while (kernels) {
        KernelEntry* entry = kernels;
        kernels = entry->next;
        status = clReleaseKernel(entry->kernel);
        if (result == CL_SUCCESS) result = status;
        free(entry->name);
        free(entry);
    }
    program_device = NULL;
    if (program) {
        status = clReleaseProgram(program);
        if (result == CL_SUCCESS) result = status;
        program = NULL;
    }
    return result;
}

GpuStatus ocl_initialize_kernels(cl_context context, cl_device_id device)
{
    cl_int status;
    const char* source = kernel_device_source;
    char options[128];

    program = clCreateProgramWithSource(context, 1, &source, NULL, &status);
    if (status != CL_SUCCESS) goto fail;

    snprintf(options, sizeof(options),
             "-cl-std=CL1.2 -DUSE_OPENCL=1 -DCOMPLEX_PRECISION=%d", COMPLEX_PRECISION);
    status = clBuildProgram(program, 1, &device, options, NULL, NULL);
    if (status != CL_SUCCESS) {
        size_t log_size = 0;
        if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size) == CL_SUCCESS && log_size) {
            char* log = malloc(log_size + 1);
            if (log) {
                if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL) == CL_SUCCESS) {
                    log[log_size] = '\0';
                    fprintf(stderr, "OpenCL build log:\n%s\n", log);
                }
                free(log);
            }
        }
        goto fail;
    }
    program_device = device;
    return CL_SUCCESS;

fail:
    ocl_release_kernels();
    return status;
}

static GpuStatus ocl_choose_block_1d(cl_kernel kernel, cl_device_id device,
                              size_t requested, size_t* block)
{
    size_t limit, bytes;
    size_t* sizes;
    cl_int status;
    if (!requested || !block) return CL_INVALID_VALUE;
    status = clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                      sizeof(limit), &limit, NULL);
    if (status != CL_SUCCESS) return status;
    status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, 0, NULL, &bytes);
    if (status != CL_SUCCESS) return status;
    if (bytes < sizeof(size_t)) return CL_INVALID_VALUE;
    sizes = malloc(bytes);
    if (!sizes) return CL_OUT_OF_HOST_MEMORY;
    status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, bytes, sizes, NULL);
    if (status == CL_SUCCESS) {
        if (sizes[0] < limit) limit = sizes[0];
        *block = requested < limit ? requested : limit;
        if (!*block) status = CL_INVALID_WORK_GROUP_SIZE;
    }
    free(sizes);
    return status;
}

static GpuStatus ocl_launch_kernel(cl_kernel kernel, cl_uint dimensions,
                            const size_t* grid, const size_t* block,
                            const GpuKernelArg* args, cl_uint count)
{
    size_t global[3];
    cl_uint i;
    cl_int status;
    cl_command_queue queue = ocl_get_queue();
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    if (!kernel) return CL_INVALID_KERNEL;
    if (dimensions < 1 || dimensions > 3) return CL_INVALID_WORK_DIMENSION;
    if (!grid || !block || (count && !args)) return CL_INVALID_VALUE;

    for (i = 0; i < dimensions; ++i) {
        if (!grid[i] || !block[i] || grid[i] > SIZE_MAX / block[i])
            return CL_INVALID_GLOBAL_WORK_SIZE;
        global[i] = grid[i] * block[i];
    }
    for (i = 0; i < count; ++i) {
        status = clSetKernelArg(kernel, i, args[i].size, args[i].value);
        if (status != CL_SUCCESS) return status;
    }
    return clEnqueueNDRangeKernel(queue, kernel, dimensions, NULL, global, block,
                                  0, NULL, NULL);
}

/* Lazy lookup; a name is copied so callers need not keep it alive. */
static GpuStatus get_kernel(GpuKernel name, KernelEntry** out)
{
    KernelEntry* entry;
    cl_int status;
    if (!program) return CL_INVALID_PROGRAM;
    if (!name) return CL_INVALID_VALUE;
    for (entry = kernels; entry; entry = entry->next)
        if (strcmp(entry->name, name) == 0) { *out = entry; return CL_SUCCESS; }

    entry = calloc(1, sizeof(*entry));
    if (!entry) return CL_OUT_OF_HOST_MEMORY;
    entry->name = malloc(strlen(name) + 1);
    if (!entry->name) { free(entry); return CL_OUT_OF_HOST_MEMORY; }
    strcpy(entry->name, name);
    entry->kernel = clCreateKernel(program, name, &status);
    if (status != CL_SUCCESS) goto fail;
    status = clGetKernelInfo(entry->kernel, CL_KERNEL_NUM_ARGS,
                             sizeof(entry->arg_count), &entry->arg_count, NULL);
    if (status != CL_SUCCESS) goto fail;
    status = ocl_choose_block_1d(entry->kernel, program_device,
                                 THREADS_PER_BLOCK, &entry->block_size);
    if (status != CL_SUCCESS) goto fail;
    entry->next = kernels;
    kernels = entry;
    *out = entry;
    return CL_SUCCESS;

fail:
    if (entry->kernel) clReleaseKernel(entry->kernel);
    free(entry->name);
    free(entry);
    return status;
}
#endif

/* A single launch interface, with CUDA grid/block semantics on both backends. */
GpuStatus gpu_launch_kernel(GpuKernel kernel, unsigned dimensions,
                            const size_t* grid, const size_t* block,
                            const GpuKernelArg* args, unsigned count)
{
    unsigned i;
    if (!kernel || !grid || !block || (count && !args) ||
        dimensions < 1 || dimensions > 3) return GPU_INVALID_VALUE;
    for (i = 0; i < dimensions; ++i)
        if (!grid[i] || !block[i] || grid[i] > SIZE_MAX / block[i])
            return GPU_INVALID_VALUE;
    for (i = 0; i < count; ++i)
        if (!args[i].size || !args[i].value) return GPU_INVALID_VALUE;
#ifdef USE_OPENCL
    KernelEntry* entry;
    GpuStatus status = get_kernel(kernel, &entry);
    if (status != GPU_SUCCESS) return status;
    if (count != entry->arg_count) return CL_INVALID_KERNEL_ARGS;
    return ocl_launch_kernel(entry->kernel, dimensions, grid, block, args, count);
#else
    /* CUDA reads argument bytes from the provided addresses. */
    unsigned g[3] = {1, 1, 1}, b[3] = {1, 1, 1};
    void* small[16];
    void** values = small;
    for (i = 0; i < dimensions; ++i) {
        if (grid[i] > UINT_MAX || block[i] > UINT_MAX)
            return cudaErrorInvalidConfiguration;
        g[i] = (unsigned)grid[i];
        b[i] = (unsigned)block[i];
    }
    if (g[0] > 2147483647U) return cudaErrorInvalidConfiguration;
    if (count > sizeof(small) / sizeof(small[0])) {
        if ((size_t)count > SIZE_MAX / sizeof(*values)) return GPU_INVALID_VALUE;
        values = (void**)malloc((size_t)count * sizeof(*values));
        if (!values) return cudaErrorMemoryAllocation;
    }
    for (i = 0; i < count; ++i) values[i] = (void*)args[i].value;
    GpuStatus status = cudaLaunchKernel(kernel,
        dim3(g[0], g[1], g[2]), dim3(b[0], b[1], b[2]),
        count ? values : NULL, 0, 0);
    if (values != small) free(values);
    return status;
#endif
}

GpuStatus gpu_launch_1d(GpuKernel kernel, size_t n,
                        const GpuKernelArg* args, unsigned count)
{
    size_t block = THREADS_PER_BLOCK;
    size_t grid;
    if (!n) return GPU_SUCCESS;
#ifdef USE_OPENCL
    KernelEntry* entry;
    GpuStatus status = get_kernel(kernel, &entry);
    if (status != GPU_SUCCESS) return status;
    block = entry->block_size;
#endif
    grid = (n - 1) / block + 1;
    return gpu_launch_kernel(kernel, 1, &grid, &block, args, count);
}
