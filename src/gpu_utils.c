#include "gpu_utils.h"
#include "kernel.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>

#ifdef USE_OPENCL
#include "gpu_ocl_internal.h"
#include <clblast_c.h>
#include <stdlib.h>

static cl_context context;
static cl_command_queue queue;
static cl_device_id selected_device;
static ComplexGPUPtr dot_output;

cl_command_queue ocl_get_queue(void)
{
    return queue;
}

cl_context ocl_get_context(void)
{
    return context;
}

cl_device_id ocl_get_device(void)
{
    return selected_device;
}


static const GpuStatus invalid_value = CL_INVALID_VALUE;

const char* gpu_error_string(GpuStatus status)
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

GpuStatus gpu_shutdown(void)
{
    cl_int result = CL_SUCCESS, status;
    if (queue) {
        status = clFinish(queue);
        if (result == CL_SUCCESS) result = status;
    }
    status = gpu_fft_backend_shutdown();
    if (result == CL_SUCCESS) result = status;
    status = free_gpu(&dot_output);
    if (result == CL_SUCCESS) result = status;
    status = ocl_release_kernels();
    if (result == CL_SUCCESS) result = status;
    if (queue) {
        status = clReleaseCommandQueue(queue);
        if (result == CL_SUCCESS) result = status;
        queue = NULL;
    }
    if (context) {
        status = clReleaseContext(context);
        if (result == CL_SUCCESS) result = status;
        context = NULL;
    }
    return result;
}

GpuStatus gpu_initialize(void)
{
    cl_uint count = 0;
    cl_platform_id* platforms = NULL;
    cl_device_id device = NULL;
    cl_platform_id platform = NULL;
    cl_int status;
    cl_uint i;
    char device_name[256] = {0};

    if (context && queue) return CL_SUCCESS;

    status = clGetPlatformIDs(0, NULL, &count);
    if (status != CL_SUCCESS) return status;
    if (!count) return CL_DEVICE_NOT_FOUND;

    platforms = malloc(count * sizeof(*platforms));
    if (!platforms) return CL_OUT_OF_HOST_MEMORY;
    status = clGetPlatformIDs(count, platforms, NULL);
    if (status != CL_SUCCESS) goto fail;

    /* Select the first available GPU supporting the requested precision. */
    for (i = 0; i < count && !device; ++i) {
        cl_uint num_devices = 0, j;
        cl_device_id* devices;
        status = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
        if (status != CL_SUCCESS || !num_devices) continue;
        devices = malloc(num_devices * sizeof(*devices));
        if (!devices) { status = CL_OUT_OF_HOST_MEMORY; goto fail; }
        status = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, num_devices, devices, NULL);
        if (status == CL_SUCCESS) {
            for (j = 0; j < num_devices; ++j) {
                cl_bool available = CL_FALSE, compiler = CL_FALSE;
                if (clGetDeviceInfo(devices[j], CL_DEVICE_AVAILABLE, sizeof(available), &available, NULL) != CL_SUCCESS ||
                    clGetDeviceInfo(devices[j], CL_DEVICE_COMPILER_AVAILABLE, sizeof(compiler), &compiler, NULL) != CL_SUCCESS ||
                    !available || !compiler) continue;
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
    if (!device) {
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
    if (status != CL_SUCCESS) goto fail;
    queue = clCreateCommandQueue(context, device, 0, &status);
    if (status != CL_SUCCESS) goto fail;
    status = ocl_initialize_kernels(context, device);
    if (status != CL_SUCCESS) goto fail;
    if (clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), device_name, NULL) == CL_SUCCESS)
        printf("OpenCL device: %s\n", device_name);
    return CL_SUCCESS;

fail:
    free(platforms);
    gpu_shutdown();
    return status;
}

GpuStatus gpu_synchronize(void)
{
    return queue ? clFinish(queue) : CL_INVALID_COMMAND_QUEUE;
}

#else

#include <cublas_v2.h>
static const GpuStatus invalid_value = cudaErrorInvalidValue;
static cublasHandle_t blas_handle;

GpuStatus gpu_initialize(void) { return cudaSuccess; }
GpuStatus gpu_synchronize(void) { return cudaDeviceSynchronize(); }
GpuStatus gpu_shutdown(void)
{
    GpuStatus status = cudaDeviceSynchronize();
    GpuStatus fft_status = gpu_fft_backend_shutdown();
    if (blas_handle) {
        cublasStatus_t blas_status = cublasDestroy(blas_handle);
        blas_handle = NULL;
        if (blas_status != CUBLAS_STATUS_SUCCESS && status == cudaSuccess)
            status = cudaErrorUnknown;
    }
    return status == cudaSuccess ? fft_status : status;
}

const char* gpu_error_string(GpuStatus status)
{
    return cudaGetErrorString(status);
}
#endif

/* Common C prototypes and argument checks; only the backend operations differ. */
GpuStatus allocate_gpu(ComplexGPUPtr* dst, size_t n)
{
    GpuStatus status;
    if (!dst || dst->ptr || n > SIZE_MAX / sizeof(Complex)) return invalid_value;
    if (n == 0) return GPU_SUCCESS;

#ifdef USE_OPENCL
    if (!context) return CL_INVALID_CONTEXT;
    cl_mem raw = clCreateBuffer(context, CL_MEM_READ_WRITE, n * sizeof(Complex), NULL, &status);
    if (status == GPU_SUCCESS) dst->ptr = raw;
#else
    void* raw = NULL;
    status = cudaMalloc(&raw, n * sizeof(Complex));
    if (status == GPU_SUCCESS) dst->ptr = (GPUComplexStorage*)raw;
#endif
    return status;
}

GpuStatus free_gpu(ComplexGPUPtr* ptr)
{
    GpuStatus status;
    if (!ptr) return invalid_value;
    if (!ptr->ptr) return GPU_SUCCESS;

#ifdef USE_OPENCL
    status = clReleaseMemObject(ptr->ptr);
#else
    status = cudaFree(ptr->ptr);
#endif
    if (status == GPU_SUCCESS) ptr->ptr = NULL;
    return status;
}

GpuStatus copy_cpu_to_gpu(ComplexGPUPtr dst, ComplexCPUPtr src, size_t n)
{
    if (n == 0) return GPU_SUCCESS;
    if (!dst.ptr || !src.ptr || n > SIZE_MAX / sizeof(Complex)) return invalid_value;

#ifdef USE_OPENCL
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueWriteBuffer(queue, dst.ptr, CL_TRUE, 0,
                                n * sizeof(Complex), src.ptr, 0, NULL, NULL);
#else
    return cudaMemcpy(dst.ptr, src.ptr, n * sizeof(Complex), cudaMemcpyHostToDevice);
#endif
}

GpuStatus copy_gpu_to_cpu(ComplexCPUPtr dst, ComplexGPUPtr src, size_t n)
{
    if (n == 0) return GPU_SUCCESS;
    if (!dst.ptr || !src.ptr || n > SIZE_MAX / sizeof(Complex)) return invalid_value;

#ifdef USE_OPENCL
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueReadBuffer(queue, src.ptr, CL_TRUE, 0,
                               n * sizeof(Complex), dst.ptr, 0, NULL, NULL);
#else
    return cudaMemcpy(dst.ptr, src.ptr, n * sizeof(Complex), cudaMemcpyDeviceToHost);
#endif
}

GpuStatus gpu_fft(ComplexGPUPtr data, size_t n, int inverse)
{
    if (inverse != 0 && inverse != 1) return invalid_value;
    if (n == 0) return GPU_SUCCESS;
    if (!data.ptr) return invalid_value;
    return gpu_fft_backend(data, n, inverse);
}

GpuStatus gpu_dot_complex(ComplexGPUPtr a, ComplexGPUPtr b, size_t n,
                          int conjugate_b, Complex* result)
{
    /* BLAS dotc conjugates its first argument. Swap the inputs for a*conj(b). */
    const ComplexGPUPtr x = conjugate_b ? b : a;
    const ComplexGPUPtr y = conjugate_b ? a : b;
    if (!result || (conjugate_b != 0 && conjugate_b != 1) || n > INT_MAX)
        return invalid_value;
    if (!n) {
        *result = make_complex(0, 0);
        return GPU_SUCCESS;
    }
    if (!a.ptr || !b.ptr) return invalid_value;

#ifdef USE_OPENCL
    CLBlastStatusCode blas_status;
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    if (!dot_output.ptr) {
        GpuStatus status = allocate_gpu(&dot_output, 1);
        if (status != GPU_SUCCESS) return status;
    }
#if COMPLEX_PRECISION == 32
    blas_status = (conjugate_b ? CLBlastCdotc : CLBlastCdotu)(
#else
    blas_status = (conjugate_b ? CLBlastZdotc : CLBlastZdotu)(
#endif
        n, dot_output.ptr, 0, x.ptr, 0, 1, y.ptr, 0, 1, &queue, NULL);
    if (blas_status != CLBlastSuccess) {
        fprintf(stderr, "CLBlast dot: %d\n", (int)blas_status);
        return CL_INVALID_OPERATION;
    }
    return copy_gpu_to_cpu((ComplexCPUPtr){result}, dot_output, 1);
#else
    cublasStatus_t blas_status;
    if (!blas_handle) {
        blas_status = cublasCreate(&blas_handle);
        if (blas_status != CUBLAS_STATUS_SUCCESS) {
            blas_handle = NULL;
            fprintf(stderr, "cublasCreate: %d\n", (int)blas_status);
            return cudaErrorUnknown;
        }
    }
    /* The private handle defaults to host pointer mode. */
#if COMPLEX_PRECISION == 32
    blas_status = (conjugate_b ? cublasCdotc : cublasCdotu)(
#else
    blas_status = (conjugate_b ? cublasZdotc : cublasZdotu)(
#endif
        blas_handle, (int)n, (const Complex*)x.ptr, 1,
        (const Complex*)y.ptr, 1, result);
    if (blas_status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS dot: %d\n", (int)blas_status);
        return cudaErrorUnknown;
    }
    return GPU_SUCCESS;
#endif
}
