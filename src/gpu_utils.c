#include "gpu_utils.h"
#include "Blas_utils.h"
#include "kernel.h"
#include <stdint.h>
#include <stdio.h>

#ifdef USE_OPENCL
#include "gpu_ocl_internal.h"

static const GpuStatus invalid_value = CL_INVALID_VALUE;

//----------------------------
const char* gpu_error_string(GpuStatus status)
{
    return ocl_error_string(status);
}

//----------------------------
GpuStatus gpu_shutdown(void)
{
    GpuStatus result = GPU_SUCCESS, status;
    if (ocl_get_queue())
    {
        status = ocl_synchronize();
        if (result == GPU_SUCCESS)
            result = status;
    }
    status = gpu_fft_backend_shutdown();
    if (result == GPU_SUCCESS)
        result = status;
    status = blas_shutdown();
    if (result == GPU_SUCCESS)
        result = status;
    status = ocl_shutdown();
    if (result == GPU_SUCCESS)
        result = status;
    return result;
}

//----------------------------
GpuStatus gpu_initialize(void)
{
    return ocl_initialize();
}

//----------------------------
GpuStatus gpu_synchronize(void)
{
    return ocl_synchronize();
}

#else

static const GpuStatus invalid_value = cudaErrorInvalidValue;

//----------------------------
GpuStatus gpu_initialize(void) { return cudaSuccess; }
//----------------------------
GpuStatus gpu_synchronize(void) { return cudaDeviceSynchronize(); }
//----------------------------
GpuStatus gpu_shutdown(void)
{
    GpuStatus status = cudaDeviceSynchronize();
    GpuStatus fft_status = gpu_fft_backend_shutdown();
    GpuStatus blas_status = blas_shutdown();
    if (blas_status != cudaSuccess && status == cudaSuccess)
        status = blas_status;
    if (status == cudaSuccess)
        return fft_status;
    return status;
}

//----------------------------
const char* gpu_error_string(GpuStatus status)
{
    return cudaGetErrorString(status);
}
#endif

/* Common C prototypes and argument checks; only the backend operations differ. */
//----------------------------
GpuStatus allocate_gpu(ComplexGPUPtr* dst, size_t n)
{
    GpuStatus status;
    if (!dst || dst->ptr || n > SIZE_MAX / sizeof(Complex))
        return invalid_value;
    if (n == 0)
        return GPU_SUCCESS;

#ifdef USE_OPENCL
    if (!ocl_get_context())
        return CL_INVALID_CONTEXT;
    cl_mem raw = clCreateBuffer(ocl_get_context(), CL_MEM_READ_WRITE,
                                n * sizeof(Complex), NULL, &status);
    if (status == GPU_SUCCESS)
        dst->ptr = raw;
#else
    void* raw = NULL;
    status = cudaMalloc(&raw, n * sizeof(Complex));
    if (status == GPU_SUCCESS)
        dst->ptr = (GPUComplexStorage*)raw;
#endif
    return status;
}

//----------------------------
GpuStatus free_gpu(ComplexGPUPtr* ptr)
{
    GpuStatus status;
    if (!ptr)
        return invalid_value;
    if (!ptr->ptr)
        return GPU_SUCCESS;

#ifdef USE_OPENCL
    status = clReleaseMemObject(ptr->ptr);
#else
    status = cudaFree(ptr->ptr);
#endif
    if (status == GPU_SUCCESS)
        ptr->ptr = NULL;
    return status;
}

//----------------------------
GpuStatus copy_cpu_to_gpu(ComplexGPUPtr dst, ComplexCPUPtr src, size_t n)
{
    if (n == 0)
        return GPU_SUCCESS;
    if (!dst.ptr || !src.ptr || n > SIZE_MAX / sizeof(Complex))
        return invalid_value;

#ifdef USE_OPENCL
    if (!ocl_get_queue())
        return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueWriteBuffer(ocl_get_queue(), dst.ptr, CL_TRUE, 0,
                                n * sizeof(Complex), src.ptr, 0, NULL, NULL);
#else
    return cudaMemcpy(dst.ptr, src.ptr, n * sizeof(Complex), cudaMemcpyHostToDevice);
#endif
}

//----------------------------
GpuStatus copy_gpu_to_cpu(ComplexCPUPtr dst, ComplexGPUPtr src, size_t n)
{
    if (n == 0)
        return GPU_SUCCESS;
    if (!dst.ptr || !src.ptr || n > SIZE_MAX / sizeof(Complex))
        return invalid_value;

#ifdef USE_OPENCL
    if (!ocl_get_queue())
        return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueReadBuffer(ocl_get_queue(), src.ptr, CL_TRUE, 0,
                               n * sizeof(Complex), dst.ptr, 0, NULL, NULL);
#else
    return cudaMemcpy(dst.ptr, src.ptr, n * sizeof(Complex), cudaMemcpyDeviceToHost);
#endif
}

//----------------------------
GpuStatus gpu_fft(ComplexGPUPtr data, size_t n, int inverse)
{
    if (inverse != 0 && inverse != 1)
        return invalid_value;
    if (n == 0)
        return GPU_SUCCESS;
    if (!data.ptr)
        return invalid_value;
    return gpu_fft_backend(data, n, inverse);
}
