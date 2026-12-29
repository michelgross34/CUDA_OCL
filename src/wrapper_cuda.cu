#include "kernel.h"
#include "kernel_device.h"

enum { THREADS_PER_BLOCK = 256 };

//------------------------
GpuStatus add_complex(ComplexGPUPtr a, ComplexGPUPtr b, ComplexGPUPtr c, size_t n)
{
    if (!n)
        return GPU_SUCCESS;
    if (!a.ptr || !b.ptr || !c.ptr)
        return cudaErrorInvalidValue;

    const size_t blocks = (n - 1) / THREADS_PER_BLOCK + 1;
    if (blocks > 2147483647U)
        return cudaErrorInvalidConfiguration;
    add_complex_kernel<<<(unsigned)blocks, THREADS_PER_BLOCK>>>(
        (const Complex*)a.ptr, (const Complex*)b.ptr, (Complex*)c.ptr,
        (GpuCount)n);
    return cudaGetLastError();
}

//------------------------
GpuStatus substract_complex(ComplexGPUPtr a, ComplexGPUPtr b,
                             ComplexGPUPtr c, size_t n)
{
    if (!n)
        return GPU_SUCCESS;
    if (!a.ptr || !b.ptr || !c.ptr)
        return cudaErrorInvalidValue;

    const size_t blocks = (n - 1) / THREADS_PER_BLOCK + 1;
    if (blocks > 2147483647U)
        return cudaErrorInvalidConfiguration;
    substract_complex_kernel<<<(unsigned)blocks, THREADS_PER_BLOCK>>>(
        (const Complex*)a.ptr, (const Complex*)b.ptr, (Complex*)c.ptr,
        (GpuCount)n);
    return cudaGetLastError();
}

//------------------------
GpuStatus scale_complex(ComplexGPUPtr a, Real factor, size_t n)
{
    if (!n)
        return GPU_SUCCESS;
    if (!a.ptr)
        return cudaErrorInvalidValue;

    const size_t blocks = (n - 1) / THREADS_PER_BLOCK + 1;
    if (blocks > 2147483647U)
        return cudaErrorInvalidConfiguration;
    scale_complex_kernel<<<(unsigned)blocks, THREADS_PER_BLOCK>>>(
        (Complex*)a.ptr, factor, (GpuCount)n);
    return cudaGetLastError();
}
