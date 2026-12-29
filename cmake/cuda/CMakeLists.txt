cmake_minimum_required(VERSION 3.20)
project(CUDA_OCL_example LANGUAGES C)

if(NOT WIN32 OR NOT MINGW OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Select a Windows x64 MinGW C toolchain.")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# main.c and gpu_utils.c are built with MinGW. NVCC/MSVC builds the DLL separately.
set(CUDA_ROOT "$ENV{CUDA_PATH}" CACHE PATH "CUDA Toolkit directory")
if(NOT EXISTS "${CUDA_ROOT}/bin/nvcc.exe" OR
   NOT EXISTS "${CUDA_ROOT}/lib/x64/cudart.lib" OR
   NOT EXISTS "${CUDA_ROOT}/lib/x64/cublas.lib")
    message(FATAL_ERROR "Set CUDA_ROOT or CUDA_PATH to the CUDA Toolkit.")
endif()

set(SRC "${CMAKE_CURRENT_LIST_DIR}/../../src")
set(BIN "${CMAKE_BINARY_DIR}/bin")
set(COMPLEX_PRECISION "64" CACHE STRING "Complex component precision: 32 or 64 bits")
set_property(CACHE COMPLEX_PRECISION PROPERTY STRINGS 32 64)
if(NOT COMPLEX_PRECISION MATCHES "^(32|64)$")
    message(FATAL_ERROR "COMPLEX_PRECISION must be 32 or 64.")
endif()
set(CUDA_DLL "${BIN}/cuda_kernels_fp${COMPLEX_PRECISION}.dll")
set(CUDA_IMPLIB "${BIN}/cuda_kernels_fp${COMPLEX_PRECISION}.lib")
set(CUDA_ARCH "" CACHE STRING "Optional NVCC architecture, e.g. sm_70")

add_custom_command(
    OUTPUT "${CUDA_DLL}" "${CUDA_IMPLIB}"
    COMMAND "${CMAKE_COMMAND}" -E env "CUDA_PATH=${CUDA_ROOT}"
            "CUDA_ARCH=${CUDA_ARCH}" "COMPLEX_PRECISION=${COMPLEX_PRECISION}" cmd.exe /d /c call
            "${CMAKE_CURRENT_LIST_DIR}/build_cuda.bat" "${BIN}"
    DEPENDS "${SRC}/wrapper_cuda.cu" "${SRC}/vkfft_utils.cpp" "${SRC}/Blas_utils.cpp"
            "${SRC}/kernel.h" "${SRC}/Blas_utils.h"
            "${CMAKE_CURRENT_LIST_DIR}/../../third_party/VkFFT/vkFFT/vkFFT.h"
            "${SRC}/complex_types.h" "${SRC}/kernel_device.h"
            "${CMAKE_CURRENT_LIST_DIR}/build_cuda.bat"
    VERBATIM
)
add_custom_target(cuda_dll DEPENDS "${CUDA_DLL}" "${CUDA_IMPLIB}")

add_executable(cuda_add "${SRC}/main.c" "${SRC}/gpu_utils.c" "${SRC}/kernel.h"
    "${SRC}/complex_types.h" "${SRC}/gpu_utils.h")
add_dependencies(cuda_add cuda_dll)
target_include_directories(cuda_add PRIVATE "${CUDA_ROOT}/include")
target_compile_definitions(cuda_add PRIVATE COMPLEX_PRECISION=${COMPLEX_PRECISION})
target_link_libraries(cuda_add PRIVATE "${CUDA_IMPLIB}"
    "${CUDA_ROOT}/lib/x64/cudart.lib" "${CUDA_ROOT}/lib/x64/cublas.lib")
set_target_properties(cuda_add PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${BIN}")

enable_testing()
add_test(NAME complex_add COMMAND "$<TARGET_FILE:cuda_add>")
