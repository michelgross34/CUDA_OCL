# CUDA_OCL - CUDA and OpenCL complex-array addition example

## Architecture

- `src/main.c`: C11 host program compiled with GCC MinGW x64. It handles allocations, copies, launches, validation and cleanup.
- `src/complex_types.h`: `Real`, `Complex`, `GpuStatus`, and the distinct C structures `ComplexCPUPtr` and `ComplexGPUPtr`. The GPU field is an opaque CUDA pointer or an OpenCL `cl_mem` handle, depending on `USE_OPENCL`.
- `src/gpu_utils.h`: common C prototypes for allocation, copies, initialization, synchronization, cleanup and error handling, identical for CUDA and OpenCL.
- `src/gpu_utils.c`: common implementation compiled with GCC C11 in both projects; `#ifdef USE_OPENCL` selects the backend calls. Memory-argument validation is shared.
- `src/gpu_ocl_internal.h`: private interface between the OpenCL utilities (context and queue) and the launcher.
- `src/gpu_memory.h` and `src/cuda_memory.h`: compatibility headers redirecting to `gpu_utils.h`, with no duplicated implementation.
- `src/kernel.h`: common typed C interface for both backends (addition, subtraction and scalar multiplication).
- `src/kernel.cu`: one C wrapper per operation, compiled with NVCC or GCC as C (`-x c`). The wrappers contain no `ifdef`.
- `src/gpu_launch.h` and `src/gpu_launch.c`: generic CUDA/OpenCL launch interface and implementation; OpenCL program and kernel cache; compiled into the CUDA DLL by NVCC and into the OpenCL executable by GCC.
- `src/kernel_device.h`: single kernel body shared by CUDA and OpenCL. OpenCL C is compiled by the driver at runtime from source embedded in the executable by CMake.
- `src/cuda_ocl_device.h`: device compatibility layer for CUDA index syntax, functions, synchronization and complex types. CMake prepends it to `kernel_device.h` in OpenCL mode.
- `cmake/cuda/build_cuda.bat`: builds `cuda_kernels_fp32.dll` / `cuda_kernels_fp64.dll` and their import libraries with NVCC and MSVC x64. The shared CUDA runtime is copied to the output directory.
- `cmake/cuda/CMakeLists.txt`: CMake runs the batch file, then compiles and links `main.c` and `gpu_utils.c` with GCC MinGW in C11 mode. The MSVC import `.lib` is directly usable by the GNU x64 linker in the tested configuration.
- `cmake/ocl/CMakeLists.txt`: compiles `main.c`, `gpu_utils.c`, `gpu_launch.c` and `kernel.cu` with GCC C11 and links the OpenCL loader and CLBlast. It does not call NVCC or cudart.

## Precision selection

The `#define COMPLEX_PRECISION` in `complex_types.h` defaults to 64. Build options set the same definition for MinGW and NVCC.

Both DLLs export the same `add_complex` symbol. CMake selects the import library associated with the selected precision. Do not manually rename or replace an FP32 DLL with an FP64 DLL, or vice versa: the function name can no longer detect such a mismatch at link time.

| Value | Real | Complex | Complex size |
|---|---|---|---|
| 32 | float | `cuFloatComplex` (CUDA), x/y struct (OpenCL) | 8 bytes |
| 64 | double | `cuDoubleComplex` (CUDA), x/y struct (OpenCL) | 16 bytes |

Pointer structures do not own memory. The `.ptr` field is accessible from C; an explicit cast can bypass the type system and does not verify provenance. Copy functions receive element counts, not byte counts; callers must respect allocation sizes.

Example:

```c
ComplexGPUPtr d_a = {NULL};
ComplexCPUPtr a = {malloc(n * sizeof(Complex))};
GPU_CHECK(allocate_gpu(&d_a, n));
GPU_CHECK(copy_cpu_to_gpu(d_a, a, n));
// copy_cpu_to_gpu(a, d_a, n); // compilation error
// d_a.ptr[0];                // compilation error (incomplete type)
GPU_CHECK(free_gpu(&d_a));
free(a.ptr);
```

## CUDA-only build (CMD)

From `cmake\cuda`:

```bat
set CUDA_ARCH=sm_70
set COMPLEX_PRECISION=64
build_cuda.bat
set COMPLEX_PRECISION=32
build_cuda.bat
```

Output is placed in `cmake\cuda\bin`. `CUDA_ARCH` is optional; otherwise NVCC selects its default architecture. Another output directory can be passed to the batch file.

## Complete CMake build (CMD)

From `cmake\cuda`:

```bat
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=sm_70 -DCOMPLEX_PRECISION=64
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build\bin\cuda_add.exe
cmake -S . -B build_fp32 -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=sm_70 -DCOMPLEX_PRECISION=32
cmake --build build_fp32 --parallel 2
ctest --test-dir build_fp32 --output-on-failure
build_fp32\bin\cuda_add.exe
```

For CLion, open the `cmake/cuda` directory, select a MinGW x64 toolchain and add the CMake option `-DCUDA_ARCH=sm_70` for the TITAN V, together with `-DCOMPLEX_PRECISION=32` or `64`. CMake uses `CUDA_PATH` by default; `-DCUDA_ROOT=...` explicitly selects another Toolkit.

## OpenCL build (CMD or CLion)

From `cmake/ocl`:

```bat
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCOMPLEX_PRECISION=64
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build\bin\ocl_add.exe
cmake -S . -B build_fp32 -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCOMPLEX_PRECISION=32
cmake --build build_fp32 --parallel 2
ctest --test-dir build_fp32 --output-on-failure
build_fp32\bin\ocl_add.exe
```

The OpenCL project defines `USE_OPENCL=1` and `CL_TARGET_OPENCL_VERSION=120`. Open `cmake/ocl` in CLion and select the MinGW toolchain. `CL/cl.h` and the OpenCL library can come from a standalone OpenCL SDK; `-DOPENCL_ROOT=...` selects it explicitly. On this PC they are provided by CUDA 11.8. The OpenCL executable does not depend on the CUDA Runtime. An OpenCL driver and a compatible GPU are required. The first available GPU with a compiler and the selected precision is chosen; there is no CPU fallback. FP64 requires double-precision support on the GPU. The driver compiles the kernel as OpenCL C 1.2.

## Initial validation on 2026-12-23 (before typed pointers)

- Windows, NVIDIA TITAN V (compute capability 7.0).
- CUDA 11.8; MinGW GCC 11.2.0; Visual Studio 2019 (MSVC 14.29).
- Standalone batch build: OK.
- CMake build (MinGW Makefiles): OK.
- CTest: 1/1 test passed.
- Executable run: PASS, 100003 double-precision complex values, maximum absolute error for the real and imaginary components = 0.
- Non-blocking CUDA 11.8 warning in `crt/host_defines.h`: redefinition of `__cdecl` during MinGW compilation.
- The first NVCC attempt with Visual Studio 2026 was rejected by CUDA 11.8; the batch file was corrected to prefer the MSVC already present in `PATH` (VS2019 on this machine).

This example is a new calculation, not a Fortran port. The reference is computed independently on the CPU in the selected precision. It has no Python dependency.

## Validation after CPU/GPU typing and FP32/FP64 selection

On the TITAN V (sm_70), with CUDA 11.8, MSVC 2019 and MinGW 11.2, both CMake builds (including the NVCC batch build) and both CTest runs passed:

| Precision | Bytes per complex | Number of elements | Maximum CPU/GPU error | CTest |
|---|---:|---:|---:|---|
| FP32 | 8 | 100003 | 0 | PASS |
| FP64 | 16 | 100003 | 0 | PASS |

Compile-time assertions verify the absence of implicit conversions, rejection of CPU arguments in the CUDA wrapper and rejection of incorrect copy directions. C symbols and DLL names differ by precision. The `__cdecl` redefinition warning remains in the NVIDIA header but has no effect on these tests.

## Interface simplification

`detail::CUDA_ADD_COMPLEX_SYMBOL` was removed: C symbols are declared and called directly. The kernel simply adds the x and y fields, with no precision-related compilation branch. The technical `CUDA_KERNELS_API` macro is retained for DLL import/export. Both CMake builds and CTest runs were repeated successfully on the TITAN V: FP32 and FP64, 100003 elements, and zero maximum CPU/GPU error in both cases.

## Conversion to C11

`main.cpp` was replaced by `main.c` after validating the new implementation. The three project headers are compatible with C and C++ (NVCC). CPU memory uses `malloc/free`; GPU memory uses typed C functions. Classes, references, exceptions and the STL were removed. CUDA code retains only the NVCC syntax required for kernels and the DLL's C linkage.

Both CMake configurations detected GCC 11.2.0 and compiled and linked a C executable, using CUDA 11.8 and MSVC 2019 for the DLL. On the TITAN V, CTest passed for FP32 (100003 elements, maximum error 0) and FP64 (100003 elements, maximum error 0). A GCC C11 test with deliberately invalid calls confirmed compilation errors for reversed CPU/GPU copies, a CPU pointer passed to the kernel and `d.ptr[0]` access on the incomplete GPU type. The NVIDIA `__cdecl` warning remains non-blocking. `COMPLEX_PRECISION` selection and the two DLL names are unchanged.

## Single C wrapper

`add_complex_fp32`, `add_complex_fp64` and the intermediate inline wrapper were removed. The direct interface `add_complex(ComplexGPUPtr, ComplexGPUPtr, ComplexGPUPtr, size_t)` is exported by both DLLs; exports were verified with objdump. C structures are passed by value between GCC MinGW x64 and NVCC/MSVC x64. Null-pointer checks, the empty case and grid-size checks remain in place. CMake selects the correct DLL; manual DLL substitution is no longer detectable from the symbol name.

Validation: C11 and NVCC compilation/linking OK for both versions; FP32 and FP64 CTest PASS on the TITAN V, with 100003 complex values and maximum CPU/GPU error 0. The negative GCC test still rejects CPU arguments passed to the kernel, reversed copies and dereferencing `d.ptr[0]`. The CUDA `__cdecl` redefinition warning remains non-blocking.

## OpenCL backend validation and CUDA regression testing

Windows, GCC MinGW 11.2, CUDA 11.8 for the CUDA backend, and OpenCL headers/libraries supplied by this Toolkit for the OpenCL backend. The CMake compilation log explicitly confirms `gcc -x c -std=c11 -DUSE_OPENCL=1` for `kernel.cu`; the OpenCL executable imports `OpenCL.dll`, `KERNEL32.dll` and `msvcrt.dll`, without `cudart` or CUDA DLLs (verified with objdump). The OpenCL driver selects the NVIDIA TITAN V and compiles the embedded source as OpenCL C 1.2.

| Backend | Precision | Number of elements | Maximum CPU/GPU error | CTest |
|---|---|---:|---:|---|
| CUDA | FP32 | 100003 | 0 | PASS |
| CUDA | FP64 | 100003 | 0 | PASS |
| OpenCL | FP32 | 100003 | 0 | PASS |
| OpenCL | FP64 | 100003 | 0 | PASS |

In OpenCL mode, GCC also rejects reversed copies, passing a CPU pointer to the kernel and dereferencing `d.ptr[0]` (`cl_mem` is opaque). OpenCL initialization selects only GPUs with a compiler and the requested precision. This was not tested on AMD or Intel hardware; no performance comparison is claimed. The project remains Python-free.

## Extracting GPU utilities into C11

`gpu_utils.h` declares one C interface for both backends (`extern "C"` when included from C++). `gpu_utils.c` contains the allocation, copy, cleanup, initialization, synchronization and error-management implementations. Memory functions have one body and shared validation; `#ifdef USE_OPENCL` selects only the native calls. The OpenCL context and queue are managed in this file; `kernel.cu` retains the program, kernel, compilation and launch logic. The old headers remain as compatibility redirects.

Both CMake files compile `gpu_utils.c` with GCC C11. `nm` verification shows external C symbols in the CUDA and OpenCL executables. Reversed copies are still rejected by GCC in both modes. On the TITAN V, the four CUDA FP32/FP64 and OpenCL FP32/FP64 configurations were rebuilt and executed: 100003 complex values, maximum CPU/GPU error 0, and CTest PASS in every configuration. The CUDA `__cdecl` warning remains non-blocking. No AMD/Intel test was performed.

## Porting many CUDA kernels to OpenCL

Goal: keep one kernel source instead of two implementations. A CUDA binary
cannot be executed by OpenCL; the CUDA-compatible C source is compiled by both
compilers.

Portable kernel example:

```c
__global__ void add_complex_kernel(GPU_GLOBAL const Complex* a,
                                   GPU_GLOBAL const Complex* b,
                                   GPU_GLOBAL Complex* c,
                                   GpuCount n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i].x = a[i].x + b[i].x;
        c[i].y = a[i].y + b[i].y;
    }
}
```

The two signature adaptations are `GPU_GLOBAL` (empty in CUDA, `__global` in
OpenCL) for pointers to global memory and `GpuCount` for values passed by value
(`size_t` on CUDA, `ulong` on OpenCL). The OpenCL wrapper passes a matching
`cl_ulong`. Local indices can remain `size_t`. Pointers in device functions
must also use the correct address space (global, local or private).

The device layer automatically translates:

| Preserved CUDA syntax | OpenCL C equivalent |
|---|---|
| `__global__` | `__kernel` |
| `__device__`, `__host__`, `__forceinline__` | C functions, inline |
| `blockIdx`, `threadIdx`, `blockDim`, `gridDim` (`.x/.y/.z`) | `get_group_id`, `get_local_id`, `get_local_size`, `get_num_groups` |
| `__shared__` (static array at kernel scope) | `__local` |
| `__syncthreads()` | barrier with local and global fences |
| `cuFloatComplex`, `make_cuFloatComplex`, `cuCaddf`, `cuCsubf`, `cuCmulf`, `cuConjf`, `cuCabsf`, `cuCrealf`, `cuCimagf` | `float2` and inline functions |
| `cuDoubleComplex` and unsuffixed double equivalents | `double2` and inline functions in FP64 |

To add an independent 1D kernel:

1. Add its CUDA-compatible C definition to `kernel_device.h`; preserve its name, indices and calculations, and adapt pointers and arguments.
2. Declare its C wrapper in `kernel.h`.
3. In `kernel.cu`, build the common `GpuKernelArg` array containing the size and address of every argument (the address of the `cl_mem` handle for a buffer, or the address of the scalar value), then return `gpu_launch_1d(GPU_KERNEL(kernel_name), n, args, argument_count)`.
4. Rebuild both projects and validate against a CPU reference.

The OpenCL program is compiled once during initialization. The 1D launcher automatically creates and caches each named kernel on first use; all kernels are released at shutdown, without adding per-kernel initialization or cleanup code. It selects up to 256 threads per group and rounds the grid upward. This is suitable for independent elementary kernels; a kernel requiring a specific block size or reduction must choose its dimensions explicitly and check GPU limits. The low-level `gpu_launch_kernel` launcher in `gpu_launch.c` accepts CUDA grid/block dimensions in 1D, 2D and 3D and handles `cudaLaunchKernel` or `clSetKernelArg` plus `clEnqueueNDRangeKernel`.

Limitations: this is not a complete CUDA C++ translator. Templates,
overloads, warp/shuffle intrinsics, specific atomics, textures, PTX and dynamic
parallelism require dedicated porting. Dynamic shared memory requires an
additional launcher adaptation; the current common launcher accepts ordinary
non-NULL arguments and launches CUDA without dynamic shared-memory allocation.
A barrier must be reached by every work-item in the group. cuBLAS/cuFFT
libraries must be replaced separately. The complex operations provided are a
subset of cuComplex. The kernel cache and command queue in this example are
intended for a single-threaded host caller.

Validation of the porting layer: CUDA and OpenCL compilation in FP32 and FP64
on the TITAN V; four CTest tests passed, with 100003 complex values and maximum
CPU/GPU error = 0. Both OpenCL tests were also rerun successfully after the
named-kernel cache was introduced. Numerical validation covers addition; the
other compatibility functions, reductions and 2D/3D grids have not yet been
tested individually. No AMD or Intel test has been performed.

## Common wrappers and generic CUDA/OpenCL launcher

Each wrapper is now written only once in `kernel.cu`, for example:

```c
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
```

`GPU_KERNEL` denotes the CUDA symbol or its textual OpenCL name. No symbol
table needs to be extended for each new kernel. `GpuCount` is `size_t` in CUDA
and `cl_ulong` on the OpenCL host side. The launcher remains internal to the
kernel module, keeping the CUDA DLL self-contained and `gpu_utils.c` compiled
by MinGW without a reverse DLL-to-executable dependency.

The same `gpu_launch.c` is compiled by NVCC in the DLL and by GCC for OpenCL.
Sizes and addresses must exactly match the device signature: CUDA reads
argument sizes from its own signature, whereas OpenCL uses the supplied sizes
and checks the argument count. Typed wrappers preserve this correspondence.
Host calls remain single-threaded, and the 1D launcher uses 256 CUDA threads or
up to 256 OpenCL work-items according to kernel limits.

Two new operations provide examples: `substract_complex` (4 arguments) and
`scale_complex` (3 arguments, including a `Real` scalar). Subtraction writes a
separate array; scaling operates in place.

Validation on 2026-12-23: Windows, NVIDIA TITAN V, CUDA 11.8, MSVC 2019,
MinGW GCC 11.2. The four CMake CUDA FP32/FP64 and OpenCL FP32/FP64 builds
(including both DLLs rebuilt by `build_cuda.bat`) passed. CTest PASS in all
four configurations, on 100003 elements per operation:

| Backend | Precision | Addition | Subtraction | Scaling |
|---|---|---:|---:|---:|
| CUDA | FP32 | 0 | 0 | 0 |
| CUDA | FP64 | 0 | 0 | 0 |
| OpenCL | FP32 | 0 | 0 | 0 |
| OpenCL | FP64 | 0 | 0 | 0 |

Values are maximum absolute errors against the CPU reference in the
corresponding precision. The test calls `add_complex` twice to exercise the
OpenCL kernel cache, then subtracts and multiplies the result by -2. The
historical `__cdecl` redefinition warning in the CUDA SDK remains harmless.
2D/3D grids and AMD/Intel GPUs have not yet been tested.

## GPU FFT with VkFFT

`gpu_utils.h` now exposes the common C interface:

```c
GpuStatus gpu_fft(ComplexGPUPtr data, size_t n, int inverse);
```

The transform operates in place on a complex array of size `n`:
`inverse=0` performs the forward FFT and `inverse=1` performs the inverse FFT.
The VkFFT plan is created on the first call and reused for the same buffer and
size. Inverse normalization is enabled (`normalize=1`). CUDA uses VkFFT's CUDA
backend; OpenCL uses its OpenCL backend and the OpenCL queue already managed by
`gpu_utils.c`.

The VkFFT repository is provided in `third_party/VkFFT`. It is header-only for
project compilation, but the CUDA backend uses `nvrtc` and `cuda`, already
linked by `build_cuda.bat`. The first FFT call may therefore compile the VkFFT
kernel at runtime. `gpu_shutdown()` destroys the plan after synchronizing the
GPU queue.

The `main.c` test allocates a separate FFT buffer of 1024 complex values and
checks the forward and inverse FFT round trip against CPU data:

| Backend | Precision | Round-trip error | Result |
|---|---|---:|---|
| CUDA | FP32 | 1.68e-4 | PASS |
| CUDA | FP64 | 1.42e-13 | PASS |
| OpenCL | FP32 | 1.68e-4 | PASS |
| OpenCL | FP64 | 9.59e-14 | PASS |

FP32 error is compared with a tolerance of `1e-3`, appropriate for a
single-precision complex FFT; addition/subtraction/scaling retain their strict
tolerance. The interface is intentionally limited to in-place 1D complex FFTs;
2D/3D transforms, R2C/C2R and batches require extending the wrapper parameters.

## Complex dot products with cuBLAS and CLBlast

`gpu_dot_complex(a, b, n, conjugate_b, &result)` in `gpu_utils.h` computes the
dot product of two contiguous GPU vectors and returns the scalar on the CPU.
Pass 0 for the sum of `a[i] * b[i]` and 1 for the sum of
`a[i] * conj(b[i])`. BLAS `dotc` routines conjugate their first argument, so
the wrapper passes `b` and then `a`. FP32 or FP64 follows
`COMPLEX_PRECISION`. An empty vector returns zero.

CUDA links the Toolkit's cuBLAS library. On Windows, the `bin` directory of
the selected CUDA Toolkit must be in `PATH` to run the CUDA test and load
cuBLAS and NVRTC. OpenCL uses CLBlast through its C API. To rebuild the local
CLBlast 1.6.3 installation on Windows, run the following from the project root
in PowerShell with the OpenCL SDK and Visual Studio 2022 x64 available:

```powershell
git clone --depth 1 --branch 1.6.3 https://github.com/CNugteren/CLBlast.git cmake/ocl/build_clblast/source
$prefix = Join-Path (Get-Location) 'cmake/ocl/build_clblast/install'
cmake -S cmake/ocl/build_clblast/source -B cmake/ocl/build_clblast/compile -G 'Visual Studio 17 2022' -A x64 '-DCMAKE_POLICY_VERSION_MINIMUM=3.5' -DBUILD_SHARED_LIBS=ON -DSAMPLES=OFF -DTESTS=OFF -DTUNERS=OFF -DCLIENTS=OFF "-DCMAKE_INSTALL_PREFIX=$prefix"
cmake --build cmake/ocl/build_clblast/compile --config Release --parallel
cmake --install cmake/ocl/build_clblast/compile --config Release
```

The OpenCL project detects this prefix automatically. For an installation in
another location, pass `-DCLBLAST_ROOT=...` to CMake. On Windows, CMake copies
the CLBlast DLL next to the executable. The existing test compares both
variants with CPU sums in double precision over 100003 complex values.

Validation on the NVIDIA TITAN V under Windows: CTest passed for CUDA and
OpenCL in FP32 and FP64. Maximum component error, relative to the sum of the
L1 products of the complex pairs, is at most `4.1e-8` in FP32 and `8.1e-14`
in FP64 for both variants.
