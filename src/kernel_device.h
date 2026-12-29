/* Device compatibility definitions and the common kernel implementations. */
#ifdef USE_OPENCL
#if COMPLEX_PRECISION == 32
typedef float Real;
typedef float2 Complex;
#elif COMPLEX_PRECISION == 64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double Real;
typedef double2 Complex;
#else
#error "COMPLEX_PRECISION must be 32 or 64"
#endif

typedef ulong GpuCount;
#define GPU_GLOBAL __global
#define __global__ __kernel
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__ restrict
#define __shared__ __local
#define __syncthreads() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

typedef struct { size_t x, y, z; } GpuDim3;

#define blockIdx  ((GpuDim3){get_group_id(0), get_group_id(1), get_group_id(2)})
#define blockDim  ((GpuDim3){get_local_size(0), get_local_size(1), get_local_size(2)})
#define threadIdx ((GpuDim3){get_local_id(0), get_local_id(1), get_local_id(2)})
#define gridDim   ((GpuDim3){get_num_groups(0), get_num_groups(1), get_num_groups(2)})

typedef float2 cuFloatComplex;
static inline cuFloatComplex make_cuFloatComplex(float x, float y) { return (float2)(x, y); }
static inline float cuCrealf(cuFloatComplex a) { return a.x; }
static inline float cuCimagf(cuFloatComplex a) { return a.y; }
static inline cuFloatComplex cuCaddf(cuFloatComplex a, cuFloatComplex b) { return a + b; }
static inline cuFloatComplex cuCsubf(cuFloatComplex a, cuFloatComplex b) { return a - b; }
static inline cuFloatComplex cuCmulf(cuFloatComplex a, cuFloatComplex b)
{
    return (float2)(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
static inline cuFloatComplex cuConjf(cuFloatComplex a) { return (float2)(a.x, -a.y); }
static inline float cuCabsf(cuFloatComplex a) { return hypot(a.x, a.y); }

#if COMPLEX_PRECISION == 64
typedef double2 cuDoubleComplex;
static inline cuDoubleComplex make_cuDoubleComplex(double x, double y) { return (double2)(x, y); }
static inline double cuCreal(cuDoubleComplex a) { return a.x; }
static inline double cuCimag(cuDoubleComplex a) { return a.y; }
static inline cuDoubleComplex cuCadd(cuDoubleComplex a, cuDoubleComplex b) { return a + b; }
static inline cuDoubleComplex cuCsub(cuDoubleComplex a, cuDoubleComplex b) { return a - b; }
static inline cuDoubleComplex cuCmul(cuDoubleComplex a, cuDoubleComplex b)
{
    return (double2)(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
static inline cuDoubleComplex cuConj(cuDoubleComplex a) { return (double2)(a.x, -a.y); }
static inline double cuCabs(cuDoubleComplex a) { return hypot(a.x, a.y); }
#endif

#else
typedef size_t GpuCount;
#define GPU_GLOBAL
#endif

/* One CUDA-style kernel, compiled by NVCC or the OpenCL C driver. */

//-----------------------------------------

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

//----------------------------------------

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

//------------------------------------------

__global__ void scale_complex_kernel(GPU_GLOBAL Complex* a, Real factor, GpuCount n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i].x *= factor;
        a[i].y *= factor;
    }
}
