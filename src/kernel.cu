#include "kernel.h"
#include "gpu_launch.h"

#ifdef USE_OPENCL
#define VKFFT_BACKEND 3
#else
#define VKFFT_BACKEND 1
#endif
#include "vkFFT/vkFFT.h"

#ifdef USE_OPENCL
#include "gpu_ocl_internal.h"
#endif

#ifndef USE_OPENCL
#include "cuda_ocl_device.h"
#include "kernel_device.h"
#endif

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The same C wrapper is compiled by GCC (OpenCL) or NVCC (CUDA).
   The backend-specific code lives in gpu_launch.c. */
GpuStatus add_complex(ComplexGPUPtr a, ComplexGPUPtr b, ComplexGPUPtr c, size_t n)
{
    const GpuCount count = (GpuCount)n;
    const GpuKernelArg args[] = {
        {sizeof(a.ptr), &a.ptr},
        {sizeof(b.ptr), &b.ptr},
        {sizeof(c.ptr), &c.ptr},
        {sizeof(count), &count}
    };
    if (!n) return GPU_SUCCESS;
    if (!a.ptr || !b.ptr || !c.ptr) return GPU_INVALID_VALUE;
    return gpu_launch_1d(GPU_KERNEL(add_complex_kernel), n, args, 4);
}

GpuStatus substract_complex(ComplexGPUPtr a, ComplexGPUPtr b, ComplexGPUPtr c, size_t n)
{
    const GpuCount count = (GpuCount)n;
    const GpuKernelArg args[] = {
        {sizeof(a.ptr), &a.ptr},
        {sizeof(b.ptr), &b.ptr},
        {sizeof(c.ptr), &c.ptr},
        {sizeof(count), &count}
    };
    if (!n) return GPU_SUCCESS;
    if (!a.ptr || !b.ptr || !c.ptr) return GPU_INVALID_VALUE;
    return gpu_launch_1d(GPU_KERNEL(substract_complex_kernel), n, args, 4);
}

GpuStatus scale_complex(ComplexGPUPtr a, Real factor, size_t n)
{
    const GpuCount count = (GpuCount)n;
    const GpuKernelArg args[] = {
        {sizeof(a.ptr), &a.ptr},
        {sizeof(factor), &factor},
        {sizeof(count), &count}
    };
    if (!n) return GPU_SUCCESS;
    if (!a.ptr) return GPU_INVALID_VALUE;
    return gpu_launch_1d(GPU_KERNEL(scale_complex_kernel), n, args, 3);
}

static VkFFTApplication fft_app;
static size_t fft_size;
static uintptr_t fft_buffer;
static int fft_ready;
static uint64_t fft_buffer_size;
#ifdef USE_OPENCL
static cl_command_queue fft_queue;
static cl_mem fft_opencl_buffer;
static cl_context fft_context;
static cl_device_id fft_device;
#else
static void* fft_cuda_buffer;
static CUdevice fft_cuda_device;
#endif

static GpuStatus fft_status(VkFFTResult result)
{
    if (result == VKFFT_SUCCESS) return GPU_SUCCESS;
    fprintf(stderr, "VkFFT error: %d\n", (int)result);
#ifdef USE_OPENCL
    return CL_INVALID_OPERATION;
#else
    return cudaErrorUnknown;
#endif
}

GpuStatus gpu_fft_backend_shutdown(void)
{
    if (fft_ready) {
        deleteVkFFT(&fft_app);
        memset(&fft_app, 0, sizeof(fft_app));
        fft_ready = 0;
        fft_size = 0;
        fft_buffer = 0;
    }
    return GPU_SUCCESS;
}

static GpuStatus fft_prepare(ComplexGPUPtr data, size_t n)
{
    VkFFTConfiguration configuration = VKFFT_ZERO_INIT;
    VkFFTResult result;
    uintptr_t buffer_id = (uintptr_t)data.ptr;

    if (fft_ready && fft_size == n && fft_buffer == buffer_id)
        return GPU_SUCCESS;
    if (fft_ready) {
        GpuStatus status = gpu_fft_backend_shutdown();
        if (status != GPU_SUCCESS) return status;
    }

    configuration.FFTdim = 1;
    configuration.size[0] = (uint64_t)n;
    configuration.numberBatches = 1;
    configuration.normalize = 1;
    fft_buffer_size = (uint64_t)n * 2u * sizeof(Real);
    configuration.bufferSize = &fft_buffer_size;
    configuration.doublePrecision = (COMPLEX_PRECISION == 64) ? 1 : 0;

#ifdef USE_OPENCL
    {
        fft_context = ocl_get_context();
        fft_device = ocl_get_device();
        if (!fft_context || !fft_device || !ocl_get_queue()) return CL_INVALID_CONTEXT;
        fft_queue = ocl_get_queue();
        fft_opencl_buffer = data.ptr;
        configuration.device = &fft_device;
        configuration.context = &fft_context;
        configuration.commandQueue = &fft_queue;
        configuration.buffer = &fft_opencl_buffer;
    }
#else
    {
        if (cuDeviceGet(&fft_cuda_device, 0) != CUDA_SUCCESS)
            return cudaErrorInvalidDevice;
        fft_cuda_buffer = (void*)data.ptr;
        configuration.device = &fft_cuda_device;
        configuration.buffer = &fft_cuda_buffer;
    }
#endif

    memset(&fft_app, 0, sizeof(fft_app));
    result = initializeVkFFT(&fft_app, configuration);
    if (result != VKFFT_SUCCESS) {
        memset(&fft_app, 0, sizeof(fft_app));
        return fft_status(result);
    }
    fft_ready = 1;
    fft_size = n;
    fft_buffer = buffer_id;
    return GPU_SUCCESS;
}

GpuStatus gpu_fft_backend(ComplexGPUPtr data, size_t n, int inverse)
{
    VkFFTLaunchParams launch_params = VKFFT_ZERO_INIT;
    VkFFTResult result;
    GpuStatus status = fft_prepare(data, n);
    if (status != GPU_SUCCESS) return status;
#ifdef USE_OPENCL
    {
        fft_queue = ocl_get_queue();
        launch_params.commandQueue = &fft_queue;
    }
#endif
    result = VkFFTAppend(&fft_app, inverse ? 1 : 0, &launch_params);
    return fft_status(result);
}
