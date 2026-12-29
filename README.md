# CUDA_OCL

CUDA_OCL is a small C/C++ GPU example that exposes the same host-side
interface through two backends:

- CUDA, using native CUDA kernels, cuBLAS and VkFFT.
- OpenCL, using OpenCL C kernels, CLBlast and VkFFT.

The example operates on arrays of complex values. It provides complex
addition, subtraction, scaling, dot products, in-place one-dimensional FFTs,
GPU memory management, synchronization and backend-independent error
handling. The numerical results are checked against an independent CPU
reference.

## Project architecture

### Common host interface

- `src/complex_types.h` defines `Real`, `Complex`, `GpuStatus`,
  `ComplexCPUPtr` and `ComplexGPUPtr`. `COMPLEX_PRECISION=32` selects
  single precision and `COMPLEX_PRECISION=64` selects double precision.
- `src/kernel.h` declares the common C ABI for the elementary operations and
  FFT backend.
- `src/gpu_utils.h` declares the common memory, initialization,
  synchronization, FFT and dot-product functions.
- `src/gpu_utils.c` contains the backend-independent host logic. Conditional
  compilation selects CUDA Runtime calls or OpenCL calls only where the APIs
  differ.

The public functions use C linkage so that the CUDA DLL built by NVCC/MSVC
can be called by the MinGW C executable. The GPU pointer is intentionally
opaque to host C code: it is a CUDA allocation in CUDA mode and a `cl_mem`
handle in OpenCL mode.

### Device kernels and wrappers

`src/kernel_device.h` is the single source file containing both the device
compatibility definitions and the elementary kernel bodies. There is no
second copy of the kernel implementation.

The same kernel source uses a small compatibility layer:

- In CUDA compilation, `GPU_GLOBAL` is empty and `GpuCount` is `size_t`.
- In OpenCL compilation, `GPU_GLOBAL` becomes `__global` and `GpuCount`
  becomes `ulong`.
- CUDA indexing expressions such as `blockIdx.x`, `blockDim.x` and
  `threadIdx.x` are mapped to the corresponding OpenCL built-ins when the
  source is compiled as OpenCL C.

The host wrappers are intentionally backend-specific:

- `src/wrapper_cuda.cu` contains the CUDA wrappers. It launches kernels with
  the usual CUDA syntax:

  ```cpp
  add_complex_kernel<<<blocks, threads>>>(a, b, c, n);
  ```

  CUDA does not use `gpu_launch.c` or the generic launcher. Each wrapper
  validates its arguments, computes the one-dimensional grid and returns
  `cudaGetLastError()`.

- `src/wrapper_ocl.cpp` contains the OpenCL wrappers. It builds a
  `GpuKernelArg` array for each operation and calls `gpu_launch_1d`. The
  wrapper does not compile a kernel and does not contain CUDA code.

For OpenCL, `gpu_launch_1d` computes the one-dimensional grid and delegates to
`gpu_launch_kernel`. The OpenCL launcher passes the typed arguments with
`clSetKernelArg` and enqueues the already compiled kernel with
`clEnqueueNDRangeKernel`.

### OpenCL initialization and kernel compilation

OpenCL kernels are compiled once during GPU initialization rather than at
every operation:

1. The application calls `gpu_initialize()` from `src/gpu_utils.c`.
2. In OpenCL mode, `gpu_initialize()` calls `ocl_initialize()`.
3. `ocl_initialize()` in `src/ocl_utils.cpp` selects a suitable OpenCL GPU,
   creates the context and command queue, creates the OpenCL program and
   builds it with `clBuildProgram`.
4. The source passed to `clCreateProgramWithSource` is the
   `kernel_device_source` string generated from `kernel_device.h`.
5. The build options include `-cl-std=CL1.2`, `-DUSE_OPENCL=1` and the selected
   `COMPLEX_PRECISION`.
6. The program remains cached. Named `cl_kernel` objects are created lazily
   by the launcher on their first use and released by `ocl_shutdown()`.

The compilation call is in `src/ocl_utils.cpp` immediately before
`clCreateProgramWithSource` and `clBuildProgram` (around line 218 in the
current source). The source is explicitly marked by the comment:

```cpp
// Compile kernels from kernel_device_source.h.
```

After initialization, an OpenCL wrapper follows this path:

```text
wrapper_ocl.cpp
    -> gpu_launch_1d
        -> gpu_launch_kernel
            -> ocl_launch_kernel
                -> clSetKernelArg
                -> clEnqueueNDRangeKernel
```

The program is therefore compiled before the first wrapper call. The wrapper
only supplies arguments and requests execution.

### Generating `kernel_device_source.h`

OpenCL requires a source string at runtime; it cannot compile the C/C++ header
file directly from the executable. The project converts the single source
header into a C header containing a string literal named
`kernel_device_source`.

There are two supported generation paths.

#### CMake OpenCL build

`cmake/ocl/CMakeLists.txt`:

1. Registers `src/kernel_device.h` as a configure dependency.
2. Reads the complete file with CMake `file(READ ...)`.
3. Escapes backslashes, quotes and newlines.
4. Writes `kernel_device_source.h` into the CMake build directory:

   ```c
   static const char kernel_device_source[] =
   "...the contents of kernel_device.h...";
   ```

5. Adds the generated directory to the executable include paths.

`src/ocl_utils.cpp` includes this generated header and passes the string to
`clCreateProgramWithSource`.

#### Visual Studio OpenCL project

The project at `cmake/MSVC/ocl` uses
`cmake/MSVC/ocl/generate_kernel_source.ps1`.

The MSBuild target `GenerateOpenCLKernelSource` runs before `ClCompile` and
executes the script with the source directory and output path. The script:

1. Reads `src/kernel_device.h`.
2. Escapes backslashes and double quotes.
3. Writes one C string line per source line.
4. Produces `cmake/MSVC/ocl/kernel_device_source.h`.

This keeps `kernel_device.h` as the only maintained kernel source while still
providing OpenCL with the runtime string required by `clCreateProgramWithSource`.

## VkFFT

`src/vkfft_utils.cpp` contains the common VkFFT state and wrappers:

- `gpu_fft_backend()` prepares and launches the FFT.
- `gpu_fft_backend_shutdown()` destroys the VkFFT application.
- CUDA uses the VkFFT CUDA backend.
- OpenCL uses the VkFFT OpenCL backend, the OpenCL context, device and queue
  managed by `ocl_utils.cpp`.

`gpu_fft()` in `gpu_utils.c` validates the request and delegates to this
backend. The plan is reused when the buffer and transform size are unchanged.
The transform is an in-place one-dimensional complex FFT and inverse
normalization is enabled.

## BLAS operations

`src/Blas_utils.cpp` contains all BLAS-specific code:

- CUDA uses cuBLAS (`cublasCdotu`, `cublasCdotc`, `cublasZdotu` and
  `cublasZdotc`).
- OpenCL uses CLBlast (`CLBlastCdotu`, `CLBlastCdotc`, `CLBlastZdotu` and
  `CLBlastZdotc`).

`gpu_dot_complex()` exposes the same C interface for both backends. It
computes either:

```text
sum(a[i] * b[i])
```

or:

```text
sum(a[i] * conj(b[i]))
```

Because BLAS `dotc` conjugates its first argument, the implementation swaps
the input vectors when `conjugate_b` is requested. CUDA keeps a private
cuBLAS handle; OpenCL keeps a one-element device buffer for the CLBlast
result. `blas_shutdown()` releases the handle or buffer during
`gpu_shutdown()`.

## Building the CUDA backend

The CUDA DLL is built with NVCC and MSVC. The CUDA DLL contains:

- `wrapper_cuda.cu`
- `vkfft_utils.cpp`
- `Blas_utils.cpp`

It does not compile `gpu_launch.c`; that generic launcher is only required by
OpenCL.

From `cmake\cuda`:

```bat
set CUDA_ARCH=sm_70
set COMPLEX_PRECISION=64
build_cuda.bat
```

The DLL and import library are written to the selected output directory.
`CUDA_ARCH` is optional. The DLL links the CUDA Runtime, CUDA driver,
NVRTC and cuBLAS libraries.

The complete MinGW/CMake build is:

```bat
cmake -S . -B cmake-build-debug -G "MinGW Makefiles" ^
  -DCMAKE_BUILD_TYPE=Debug -DCUDA_ARCH=sm_70 ^
  -DCOMPLEX_PRECISION=64
cmake --build cmake-build-debug --target cuda_add --parallel 2
ctest --test-dir cmake-build-debug --output-on-failure
```

## Building the OpenCL backend

From `cmake\ocl`:

```bat
cmake -S . -B cmake-build-debug -G "MinGW Makefiles" ^
  -DCMAKE_BUILD_TYPE=Debug -DCOMPLEX_PRECISION=64
cmake --build cmake-build-debug --target ocl_add --parallel 2
ctest --test-dir cmake-build-debug --output-on-failure
```

The OpenCL build compiles:

- `main.c`
- `gpu_utils.c`
- `gpu_launch.c`
- `wrapper_ocl.cpp`
- `ocl_utils.cpp`
- `Blas_utils.cpp`
- `vkfft_utils.cpp`

It links the OpenCL loader and CLBlast. It does not use NVCC or the CUDA
Runtime for kernel execution. The OpenCL driver must support OpenCL C 1.2
and the selected precision. FP64 also requires device double-precision
support.

## Visual Studio projects

The manually maintained projects are:

- `cmake/MSVC/cuda/CUDA_OCL.vcxproj` for the CUDA executable and native CUDA
  wrapper.
- `cmake/MSVC/ocl/CUDA_OCL_OCL.vcxproj` for the OpenCL executable,
  `wrapper_ocl.cpp`, OpenCL utilities and generated kernel source.

The CUDA project uses NVCC for `wrapper_cuda.cu`, `vkfft_utils.cpp` and
`Blas_utils.cpp`. The OpenCL project uses MSVC for the host-side C/C++ files
and runs `generate_kernel_source.ps1` before compilation.

## Precision and validation

`COMPLEX_PRECISION` must be `32` or `64`:

| Value | Real type | Complex storage |
|---|---|---|
| `32` | `float` | 8 bytes |
| `64` | `double` | 16 bytes |

The host test computes an independent CPU reference and checks addition,
subtraction, scaling, dot products and FFT round trips. CUDA and OpenCL use
the same public host API, while their kernel launch, FFT and BLAS
implementations remain backend-specific.
