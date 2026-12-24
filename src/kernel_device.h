/* One CUDA-style kernel, compiled by NVCC or the OpenCL C driver. */
__global__ void add_complex_kernel(GPU_GLOBAL const Complex* a,
                                   GPU_GLOBAL const Complex* b,
                                   GPU_GLOBAL Complex* c,
                                   GpuCount n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    /* Common CUDA/OpenCL kernel body. */
    if (i < n) {
        c[i].x = a[i].x + b[i].x;
        c[i].y = a[i].y + b[i].y;
    }
}

__global__ void substract_complex_kernel(GPU_GLOBAL const Complex* a,
                                        GPU_GLOBAL const Complex* b,
                                        GPU_GLOBAL Complex* c,
                                        GpuCount n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i].x = a[i].x - b[i].x;
        c[i].y = a[i].y - b[i].y;
    }
}

__global__ void scale_complex_kernel(GPU_GLOBAL Complex* a, Real factor, GpuCount n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i].x *= factor;
        a[i].y *= factor;
    }
}
