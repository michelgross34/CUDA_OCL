cmake_minimum_required(VERSION 3.20)
project(CUDA_OCL_MSVC LANGUAGES C CXX CUDA)

if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
   NOT CMAKE_GENERATOR MATCHES "Visual Studio 16 2019")
    message(FATAL_ERROR "Use Visual Studio 2019 x64 (v142).")
endif()
find_package(CUDAToolkit 11.8 REQUIRED)
if(NOT CUDAToolkit_VERSION MATCHES "^11\\.8\\.")
    message(FATAL_ERROR "CUDA Toolkit 11.8 is required.")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CUDA_ARCH "70" CACHE STRING "CUDA architecture (70 for TITAN V)")
set(SRC "${CMAKE_CURRENT_LIST_DIR}/../../../src")
set(VKFFT "${CMAKE_CURRENT_LIST_DIR}/../../../third_party/VkFFT")
set_source_files_properties("${SRC}/vkfft_utils.cpp" PROPERTIES LANGUAGE CUDA)
set_source_files_properties("${SRC}/Blas_utils.cpp" PROPERTIES LANGUAGE CUDA)

enable_testing()
foreach(PRECISION IN ITEMS 32 64)
    set(KERNELS cuda_kernels_fp${PRECISION})
    set(APP cuda_add_fp${PRECISION})
    add_library(${KERNELS} SHARED
        "${SRC}/wrapper_cuda.cu" "${SRC}/vkfft_utils.cpp"
        "${SRC}/Blas_utils.cpp"
        "${SRC}/kernel.h"
        "${SRC}/Blas_utils.h"
        "${SRC}/kernel_device.h"
        "${SRC}/complex_types.h")
    target_compile_definitions(${KERNELS} PRIVATE
        CUDA_KERNELS_EXPORTS COMPLEX_PRECISION=${PRECISION} VKFFT_BACKEND=1)
    target_include_directories(${KERNELS} PRIVATE "${VKFFT}" "${VKFFT}/vkFFT")
    target_link_libraries(${KERNELS} PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::nvrtc)
    set_target_properties(${KERNELS} PROPERTIES CUDA_ARCHITECTURES "${CUDA_ARCH}")

    add_executable(${APP} "${SRC}/main.c" "${SRC}/gpu_utils.c"
        "${SRC}/gpu_utils.h" "${SRC}/kernel.h" "${SRC}/complex_types.h")
    target_compile_definitions(${APP} PRIVATE COMPLEX_PRECISION=${PRECISION})
    target_link_libraries(${APP} PRIVATE ${KERNELS} CUDA::cudart CUDA::cublas)
    set_target_properties(${KERNELS} ${APP} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    add_test(NAME ${APP} COMMAND $<TARGET_FILE:${APP}>)
    set_tests_properties(${APP} PROPERTIES
        ENVIRONMENT "PATH=${CUDAToolkit_BIN_DIR};$ENV{PATH}")
endforeach()
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT cuda_add_fp64)
