#include "Blas_utils.h"

#include <limits.h>
#include <stdio.h>

#ifdef USE_OPENCL
#include "gpu_ocl_internal.h"
#include <clblast_c.h>

static cl_mem dot_output;
static const GpuStatus invalid_value = CL_INVALID_VALUE;
#else
#include <cublas_v2.h>

static cublasHandle_t blas_handle;
static const GpuStatus invalid_value = cudaErrorInvalidValue;
#endif

//----------------------------
GpuStatus blas_shutdown(void)
{
#ifdef USE_OPENCL
    if (!dot_output)
        return GPU_SUCCESS;
    GpuStatus status = clReleaseMemObject(dot_output);
    if (status == GPU_SUCCESS)
        dot_output = NULL;
    return status;
#else
    if (!blas_handle)
        return GPU_SUCCESS;
    cublasStatus_t status = cublasDestroy(blas_handle);
    blas_handle = NULL;
    if (status != CUBLAS_STATUS_SUCCESS)
        return cudaErrorUnknown;
    return GPU_SUCCESS;
#endif
}

//----------------------------
GpuStatus gpu_dot_complex(ComplexGPUPtr a, ComplexGPUPtr b, size_t n,
                          int conjugate_b, Complex* result)
{
    /* BLAS dotc conjugates its first argument. Swap the inputs for a*conj(b). */
    ComplexGPUPtr x;
    ComplexGPUPtr y;
    if (conjugate_b)
    {
        x = b;
        y = a;
    }
    else
    {
        x = a;
        y = b;
    }

    if (!result || (conjugate_b != 0 && conjugate_b != 1) || n > INT_MAX)
        return invalid_value;
    if (!n)
    {
        *result = make_complex(0, 0);
        return GPU_SUCCESS;
    }
    if (!a.ptr || !b.ptr)
        return invalid_value;

#ifdef USE_OPENCL
    CLBlastStatusCode blas_status;
    cl_command_queue command_queue = ocl_get_queue();
    cl_int status;
    if (!command_queue)
        return CL_INVALID_COMMAND_QUEUE;
    if (!ocl_get_context())
        return CL_INVALID_CONTEXT;
    if (!dot_output)
    {
        dot_output = clCreateBuffer(ocl_get_context(), CL_MEM_READ_WRITE,
                                    sizeof(Complex), NULL, &status);
        if (status != CL_SUCCESS)
            return status;
    }
#if COMPLEX_PRECISION == 32
    if (conjugate_b)
        blas_status = CLBlastCdotc(
            n, dot_output, 0, x.ptr, 0, 1, y.ptr, 0, 1, &command_queue, NULL);
    else
        blas_status = CLBlastCdotu(
            n, dot_output, 0, x.ptr, 0, 1, y.ptr, 0, 1, &command_queue, NULL);
#else
    if (conjugate_b)
        blas_status = CLBlastZdotc(
            n, dot_output, 0, x.ptr, 0, 1, y.ptr, 0, 1, &command_queue, NULL);
    else
        blas_status = CLBlastZdotu(
            n, dot_output, 0, x.ptr, 0, 1, y.ptr, 0, 1, &command_queue, NULL);
#endif
    if (blas_status != CLBlastSuccess)
    {
        fprintf(stderr, "CLBlast dot: %d\n", (int)blas_status);
        return CL_INVALID_OPERATION;
    }
    return clEnqueueReadBuffer(command_queue, dot_output, CL_TRUE, 0,
                               sizeof(Complex), result, 0, NULL, NULL);
#else
    cublasStatus_t blas_status;
    if (!blas_handle)
    {
        blas_status = cublasCreate(&blas_handle);
        if (blas_status != CUBLAS_STATUS_SUCCESS)
        {
            blas_handle = NULL;
            fprintf(stderr, "cublasCreate: %d\n", (int)blas_status);
            return cudaErrorUnknown;
        }
    }
    /* The private handle defaults to host pointer mode. */
#if COMPLEX_PRECISION == 32
    if (conjugate_b)
        blas_status = cublasCdotc(
            blas_handle, (int)n, (const Complex*)x.ptr, 1,
            (const Complex*)y.ptr, 1, result);
    else
        blas_status = cublasCdotu(
            blas_handle, (int)n, (const Complex*)x.ptr, 1,
            (const Complex*)y.ptr, 1, result);
#else
    if (conjugate_b)
        blas_status = cublasZdotc(
            blas_handle, (int)n, (const Complex*)x.ptr, 1,
            (const Complex*)y.ptr, 1, result);
    else
        blas_status = cublasZdotu(
            blas_handle, (int)n, (const Complex*)x.ptr, 1,
            (const Complex*)y.ptr, 1, result);
#endif
    if (blas_status != CUBLAS_STATUS_SUCCESS)
    {
        fprintf(stderr, "cuBLAS dot: %d\n", (int)blas_status);
        return cudaErrorUnknown;
    }
    return GPU_SUCCESS;
#endif
}
