#include "kernel.h"
#include "gpu_launch.h"

#ifndef USE_OPENCL
#include "kernel_device.h"
#endif

/* The same C wrapper is compiled by GCC (OpenCL) or NVCC (CUDA).
   The backend-specific code lives in gpu_launch.c. */
//----------------------------
GpuStatus add_complex(ComplexGPUPtr a, ComplexGPUPtr b, ComplexGPUPtr c, size_t n)
{
    const GpuCount count = (GpuCount)n;
    const GpuKernelArg args[] = {
        {sizeof(a.ptr), &a.ptr},
        {sizeof(b.ptr), &b.ptr},
        {sizeof(c.ptr), &c.ptr},
        {sizeof(count), &count}
    };
    if (!n)
        return GPU_SUCCESS;
    if (!a.ptr || !b.ptr || !c.ptr)
        return GPU_INVALID_VALUE;
    return gpu_launch_1d(GPU_KERNEL(add_complex_kernel), n, args, 4);
}

//----------------------------
GpuStatus substract_complex(ComplexGPUPtr a, ComplexGPUPtr b, ComplexGPUPtr c, size_t n)
{
    const GpuCount count = (GpuCount)n;
    const GpuKernelArg args[] = {
        {sizeof(a.ptr), &a.ptr},
        {sizeof(b.ptr), &b.ptr},
        {sizeof(c.ptr), &c.ptr},
        {sizeof(count), &count}
    };
    if (!n)
        return GPU_SUCCESS;
    if (!a.ptr || !b.ptr || !c.ptr)
        return GPU_INVALID_VALUE;
    return gpu_launch_1d(GPU_KERNEL(substract_complex_kernel), n, args, 4);
}

//----------------------------
GpuStatus scale_complex(ComplexGPUPtr a, Real factor, size_t n)
{
    const GpuCount count = (GpuCount)n;
    const GpuKernelArg args[] = {
        {sizeof(a.ptr), &a.ptr},
        {sizeof(factor), &factor},
        {sizeof(count), &count}
    };
    if (!n)
        return GPU_SUCCESS;
    if (!a.ptr)
        return GPU_INVALID_VALUE;
    return gpu_launch_1d(GPU_KERNEL(scale_complex_kernel), n, args, 3);
}

