#include "gpu_ocl_internal.h"
#include "kernel.h"
#include "kernel_device_source.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_OPENCL

static cl_context context;
static cl_command_queue queue;
static cl_device_id selected_device;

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
enum { THREADS_PER_BLOCK = 256 };

//------------------------
cl_command_queue ocl_get_queue(void)
{
    return queue;
}

//------------------------
cl_context ocl_get_context(void)
{
    return context;
}

//------------------------
cl_device_id ocl_get_device(void)
{
    return selected_device;
}

//------------------------
const char* ocl_error_string(GpuStatus status)
{
    switch (status) {
    case CL_SUCCESS: return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
    case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
    case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
    case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
    case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
    case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
    case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
    case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
    case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
    case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
    case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
    default: return "OpenCL error";
    }
}

//------------------------
GpuStatus ocl_release_kernels(void)
{
    cl_int result = CL_SUCCESS, status;
    while (kernels) {
        KernelEntry* entry = kernels;
        kernels = entry->next;
        status = clReleaseKernel(entry->kernel);
        if (result == CL_SUCCESS)
            result = status;
        free(entry->name);
        free(entry);
    }
    program_device = NULL;
    if (program)
    {
        status = clReleaseProgram(program);
        if (result == CL_SUCCESS)
            result = status;
        program = NULL;
    }
    return result;
}

//------------------------
GpuStatus ocl_release_runtime(void)
{
    cl_int result = CL_SUCCESS, status;
    if (queue)
    {
        status = clReleaseCommandQueue(queue);
        if (result == CL_SUCCESS)
            result = status;
        queue = NULL;
    }
    if (context)
    {
        status = clReleaseContext(context);
        if (result == CL_SUCCESS)
            result = status;
        context = NULL;
    }
    selected_device = NULL;
    return result;
}

//------------------------
GpuStatus ocl_shutdown(void)
{
    GpuStatus result = ocl_release_kernels();
    GpuStatus status = ocl_release_runtime();
    if (result == CL_SUCCESS)
        result = status;
    return result;
}

//------------------------
GpuStatus ocl_synchronize(void)
{
    if (queue)
        return clFinish(queue);
    return CL_INVALID_COMMAND_QUEUE;
}

//------------------------
GpuStatus ocl_initialize(void)
{
    cl_uint count = 0;
    cl_platform_id* platforms = NULL;
    cl_device_id device = NULL;
    cl_platform_id platform = NULL;
    cl_int status;
    cl_uint i;
    char device_name[256] = {0};

    if (context && queue)
        return CL_SUCCESS;

    status = clGetPlatformIDs(0, NULL, &count);
    if (status != CL_SUCCESS)
        return status;
    if (!count)
        return CL_DEVICE_NOT_FOUND;

    platforms = (cl_platform_id*)malloc(count * sizeof(*platforms));
    if (!platforms)
        return CL_OUT_OF_HOST_MEMORY;
    status = clGetPlatformIDs(count, platforms, NULL);
    if (status != CL_SUCCESS)
        goto fail;

    /* Select the first available GPU supporting the requested precision. */
    for (i = 0; i < count && !device; ++i) {
        cl_uint num_devices = 0, j;
        cl_device_id* devices;
        status = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
        if (status != CL_SUCCESS || !num_devices)
            continue;
        devices = (cl_device_id*)malloc(num_devices * sizeof(*devices));
        if (!devices)
        {
            status = CL_OUT_OF_HOST_MEMORY;
            goto fail;
        }
        status = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, num_devices, devices, NULL);
        if (status == CL_SUCCESS)
        {
            for (j = 0; j < num_devices; ++j) {
                cl_bool available = CL_FALSE, compiler = CL_FALSE;
                if (clGetDeviceInfo(devices[j], CL_DEVICE_AVAILABLE, sizeof(available), &available, NULL) != CL_SUCCESS ||
                    clGetDeviceInfo(devices[j], CL_DEVICE_COMPILER_AVAILABLE, sizeof(compiler), &compiler, NULL) != CL_SUCCESS ||
                    !available || !compiler)
                    continue;
#if COMPLEX_PRECISION == 64
                cl_device_fp_config fp64 = 0;
                if (clGetDeviceInfo(devices[j], CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64, NULL) != CL_SUCCESS || !fp64)
                    continue;
#endif
                device = devices[j];
                selected_device = device;
                platform = platforms[i];
                break;
            }
        }
        free(devices);
    }
    if (!device)
    {
        fprintf(stderr, "No available OpenCL GPU with compiler and FP%d support.\n", COMPLEX_PRECISION);
        status = CL_DEVICE_NOT_FOUND;
        goto fail;
    }
    free(platforms);
    platforms = NULL;

    {
        const cl_context_properties props[] = {
            CL_CONTEXT_PLATFORM, (cl_context_properties)platform, 0
        };
        context = clCreateContext(props, 1, &device, NULL, NULL, &status);
    }
    if (status != CL_SUCCESS)
        goto fail;
    queue = clCreateCommandQueue(context, device, 0, &status);
    if (status != CL_SUCCESS)
        goto fail;

    {
        // Compile kernels from kernel_device_source.h.
        const char* source = kernel_device_source;
        char options[128];
        program = clCreateProgramWithSource(context, 1, &source, NULL, &status);
        if (status != CL_SUCCESS)
            goto fail;
        snprintf(options, sizeof(options),
                 "-cl-std=CL1.2 -DUSE_OPENCL=1 -DCOMPLEX_PRECISION=%d", COMPLEX_PRECISION);
        status = clBuildProgram(program, 1, &device, options, NULL, NULL);
        if (status != CL_SUCCESS)
        {
            size_t log_size = 0;
            if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size) == CL_SUCCESS && log_size)
            {
                char* log = (char*)malloc(log_size + 1);
                if (log)
                {
                    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL) == CL_SUCCESS)
                    {
                        log[log_size] = '\0';
                        fprintf(stderr, "OpenCL build log:\n%s\n", log);
                    }
                    free(log);
                }
            }
            goto fail;
        }
        program_device = device;
    }
    if (clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), device_name, NULL) == CL_SUCCESS)
        printf("OpenCL device: %s\n", device_name);
    return CL_SUCCESS;

fail:
    free(platforms);
    ocl_release_kernels();
    ocl_release_runtime();
    return status;
}

//------------------------
static GpuStatus ocl_choose_block_1d(cl_kernel kernel, cl_device_id device,
                                     size_t requested, size_t* block)
{
    size_t limit, bytes;
    size_t* sizes;
    cl_int status;
    if (!requested || !block)
        return CL_INVALID_VALUE;
    status = clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                      sizeof(limit), &limit, NULL);
    if (status != CL_SUCCESS)
        return status;
    status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, 0, NULL, &bytes);
    if (status != CL_SUCCESS)
        return status;
    if (bytes < sizeof(size_t))
        return CL_INVALID_VALUE;
    sizes = (size_t*)malloc(bytes);
    if (!sizes)
        return CL_OUT_OF_HOST_MEMORY;
    status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, bytes, sizes, NULL);
    if (status == CL_SUCCESS)
    {
        if (sizes[0] < limit)
            limit = sizes[0];
        if (requested < limit)
            *block = requested;
        else
            *block = limit;
        if (!*block)
            status = CL_INVALID_WORK_GROUP_SIZE;
    }
    free(sizes);
    return status;
}

//------------------------
static GpuStatus ocl_get_kernel(GpuKernel name, KernelEntry** out)
{
    KernelEntry* entry;
    cl_int status;
    if (!program || !name || !out)
        return CL_INVALID_VALUE;
    for (entry = kernels; entry; entry = entry->next)
        if (strcmp(entry->name, name) == 0)
        {
            *out = entry;
            return CL_SUCCESS;
        }

    entry = (KernelEntry*)calloc(1, sizeof(*entry));
    if (!entry)
        return CL_OUT_OF_HOST_MEMORY;
    entry->name = (char*)malloc(strlen(name) + 1);
    if (!entry->name)
    {
        free(entry);
        return CL_OUT_OF_HOST_MEMORY;
    }
    strcpy(entry->name, name);
    entry->kernel = clCreateKernel(program, name, &status);
    if (status != CL_SUCCESS)
        goto fail;
    status = clGetKernelInfo(entry->kernel, CL_KERNEL_NUM_ARGS,
                             sizeof(entry->arg_count), &entry->arg_count, NULL);
    if (status != CL_SUCCESS)
        goto fail;
    status = ocl_choose_block_1d(entry->kernel, program_device,
                                 THREADS_PER_BLOCK, &entry->block_size);
    if (status != CL_SUCCESS)
        goto fail;
    entry->next = kernels;
    kernels = entry;
    *out = entry;
    return CL_SUCCESS;

fail:
    if (entry->kernel)
        clReleaseKernel(entry->kernel);
    free(entry->name);
    free(entry);
    return status;
}

//------------------------
GpuStatus ocl_get_block_size(GpuKernel name, size_t* block)
{
    KernelEntry* entry;
    GpuStatus status = ocl_get_kernel(name, &entry);
    if (status != CL_SUCCESS)
        return status;
    *block = entry->block_size;
    return CL_SUCCESS;
}

//------------------------
GpuStatus ocl_launch_kernel(GpuKernel kernel, unsigned dimensions,
                            const size_t* grid, const size_t* block,
                            const GpuKernelArg* args, unsigned count)
{
    KernelEntry* entry;
    cl_command_queue command_queue = ocl_get_queue();
    size_t global[3];
    unsigned i;
    cl_int status;

    status = ocl_get_kernel(kernel, &entry);
    if (status != CL_SUCCESS)
        return status;
    if (!command_queue)
        return CL_INVALID_COMMAND_QUEUE;
    if (!grid || !block || (count && !args) ||
        dimensions < 1 || dimensions > 3)
        return CL_INVALID_VALUE;

    if (count != entry->arg_count)
        return CL_INVALID_KERNEL_ARGS;
    for (i = 0; i < dimensions; ++i) {
        if (!grid[i] || !block[i] || grid[i] > SIZE_MAX / block[i])
            return CL_INVALID_GLOBAL_WORK_SIZE;
        global[i] = grid[i] * block[i];
    }
    for (i = 0; i < count; ++i) {
        status = clSetKernelArg(entry->kernel, i, args[i].size, args[i].value);
        if (status != CL_SUCCESS)
            return status;
    }
    return clEnqueueNDRangeKernel(command_queue, entry->kernel, dimensions,
                                    NULL, global, block, 0, NULL, NULL);
}

#else

cl_command_queue ocl_get_queue(void) { return NULL; }
cl_context ocl_get_context(void) { return NULL; }
cl_device_id ocl_get_device(void) { return NULL; }
const char* ocl_error_string(GpuStatus status) { return "OpenCL is disabled"; }
GpuStatus ocl_initialize(void) { return GPU_INVALID_VALUE; }
GpuStatus ocl_synchronize(void) { return GPU_INVALID_VALUE; }
GpuStatus ocl_shutdown(void) { return GPU_SUCCESS; }
GpuStatus ocl_release_kernels(void) { return GPU_SUCCESS; }
GpuStatus ocl_release_runtime(void) { return GPU_SUCCESS; }
GpuStatus ocl_get_block_size(GpuKernel kernel, size_t* block)
{
    (void)kernel;
    (void)block;
    return GPU_INVALID_VALUE;
}
GpuStatus ocl_launch_kernel(GpuKernel kernel, unsigned dimensions,
                            const size_t* grid, const size_t* block,
                            const GpuKernelArg* args, unsigned count)
{
    (void)kernel;
    (void)dimensions;
    (void)grid;
    (void)block;
    (void)args;
    (void)count;
    return GPU_INVALID_VALUE;
}

#endif
