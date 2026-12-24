#pragma once

#include <stddef.h>
#ifdef USE_OPENCL
#include <CL/cl.h>
typedef cl_int GpuStatus;
#define GPU_SUCCESS CL_SUCCESS
#else
#include <cuda_runtime_api.h>
#include <cuComplex.h>
typedef cudaError_t GpuStatus;
#define GPU_SUCCESS cudaSuccess
#endif

#ifndef COMPLEX_PRECISION
#define COMPLEX_PRECISION 64
#endif

#if COMPLEX_PRECISION == 32
typedef float Real;
#ifndef USE_OPENCL
typedef cuFloatComplex Complex;
#endif
#elif COMPLEX_PRECISION == 64
typedef double Real;
#ifndef USE_OPENCL
typedef cuDoubleComplex Complex;
#endif
#else
#error "COMPLEX_PRECISION must be 32 or 64"
#endif

#ifdef USE_OPENCL
/* Same contiguous real/imaginary layout as OpenCL float2/double2. */
typedef struct { Real x, y; } Complex;
#endif

static inline Complex make_complex(Real re, Real im)
{
    Complex z;
    z.x = re;
    z.y = im;
    return z;
}

#ifdef __cplusplus
static_assert(sizeof(Complex) == 2 * sizeof(Real), "Unexpected complex layout");
#else
_Static_assert(sizeof(Complex) == 2 * sizeof(Real), "Unexpected complex layout");
#endif

/* Non-owning host pointer: access elements using a.ptr[i]. */
typedef struct {
    Complex* ptr;
} ComplexCPUPtr;

/* Incomplete type: the host cannot dereference a GPU pointer. */
typedef struct GPUComplexStorage GPUComplexStorage;

typedef struct {
#ifdef USE_OPENCL
    cl_mem ptr;
#else
    GPUComplexStorage* ptr;
#endif
} ComplexGPUPtr;
