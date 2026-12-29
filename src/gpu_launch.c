#include "gpu_launch.h"
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>

enum { THREADS_PER_BLOCK = 256 };

#ifdef USE_OPENCL
#include "gpu_ocl_internal.h"
#endif

/* A single launch interface, with CUDA grid/block semantics on both backends. */
//----------------------------
GpuStatus gpu_launch_kernel(GpuKernel kernel, unsigned dimensions,
                            const size_t* grid, const size_t* block,
                            const GpuKernelArg* args, unsigned count)
{
    unsigned i;
    if (!kernel || !grid || !block || (count && !args) ||
        dimensions < 1 || dimensions > 3)
        return GPU_INVALID_VALUE;
    for (i = 0; i < dimensions; ++i)
        if (!grid[i] || !block[i] || grid[i] > SIZE_MAX / block[i])
            return GPU_INVALID_VALUE;
    for (i = 0; i < count; ++i)
        if (!args[i].size || !args[i].value)
            return GPU_INVALID_VALUE;
#ifdef USE_OPENCL
    return ocl_launch_kernel(kernel, dimensions, grid, block, args, count);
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
    if (g[0] > 2147483647U)
        return cudaErrorInvalidConfiguration;
    if (count > sizeof(small) / sizeof(small[0]))
    {
        if ((size_t)count > SIZE_MAX / sizeof(*values))
            return GPU_INVALID_VALUE;
        values = (void**)malloc((size_t)count * sizeof(*values));
        if (!values)
            return cudaErrorMemoryAllocation;
    }
    for (i = 0; i < count; ++i) values[i] = (void*)args[i].value;
    void** launch_values = NULL;
    if (count)
        launch_values = values;
    GpuStatus status = cudaLaunchKernel(kernel,
        dim3(g[0], g[1], g[2]), dim3(b[0], b[1], b[2]),
        launch_values, 0, 0);
    if (values != small)
        free(values);
    return status;
#endif
}

//----------------------------
GpuStatus gpu_launch_1d(GpuKernel kernel, size_t n,
                        const GpuKernelArg* args, unsigned count)
{
    size_t block = THREADS_PER_BLOCK;
    size_t grid;
    if (!n)
        return GPU_SUCCESS;
#ifdef USE_OPENCL
    GpuStatus status = ocl_get_block_size(kernel, &block);
    if (status != GPU_SUCCESS)
        return status;
#endif
    grid = (n - 1) / block + 1;
    return gpu_launch_kernel(kernel, 1, &grid, &block, args, count);
}
