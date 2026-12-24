cmake_minimum_required(VERSION 3.20)
project(CUDA_OCL_example_opencl LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(SRC "${CMAKE_CURRENT_LIST_DIR}/../../src")
set(COMPLEX_PRECISION "64" CACHE STRING "Complex component precision: 32 or 64 bits")
set_property(CACHE COMPLEX_PRECISION PROPERTY STRINGS 32 64)
if(NOT COMPLEX_PRECISION MATCHES "^(32|64)$")
    message(FATAL_ERROR "COMPLEX_PRECISION must be 32 or 64.")
endif()

# Use installed OpenCL SDK. On this Windows machine CUDA Toolkit supplies
# the OpenCL headers/import library, but neither NVCC nor cudart is used.
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()
set(OPENCL_ROOT "$ENV{CUDA_PATH}" CACHE PATH "Optional OpenCL SDK root")
find_path(OpenCL_INCLUDE_DIR NAMES CL/cl.h HINTS "${OPENCL_ROOT}/include" "$ENV{CUDA_PATH}/include")
find_library(OpenCL_LIBRARY NAMES OpenCL OpenCL.lib HINTS
    "${OPENCL_ROOT}/lib/x64" "${OPENCL_ROOT}/lib" "$ENV{CUDA_PATH}/lib/x64")
find_package(OpenCL REQUIRED)
set(CLBLAST_ROOT "${CMAKE_CURRENT_LIST_DIR}/build_clblast/install"
    CACHE PATH "CLBlast installation prefix")
find_package(CLBlast CONFIG REQUIRED HINTS "${CLBLAST_ROOT}")

# Embed the single common device source: no runtime working-directory dependency.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${SRC}/cuda_ocl_device.h" "${SRC}/kernel_device.h")
file(READ "${SRC}/cuda_ocl_device.h" DEVICE_COMPAT)
file(READ "${SRC}/kernel_device.h" DEVICE_KERNELS)
set(DEVICE_SOURCE "${DEVICE_COMPAT}\n${DEVICE_KERNELS}")
string(REPLACE "\\" "\\\\" DEVICE_SOURCE "${DEVICE_SOURCE}")
string(REPLACE "\"" "\\\"" DEVICE_SOURCE "${DEVICE_SOURCE}")
string(REPLACE "\n" "\\n\"\n\"" DEVICE_SOURCE "${DEVICE_SOURCE}")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kernel_device_source.h"
    CONTENT "static const char kernel_device_source[] =\n\"${DEVICE_SOURCE}\";\n")

# The same kernel.cu is a normal C translation unit on the OpenCL path.
set_source_files_properties("${SRC}/kernel.cu" PROPERTIES LANGUAGE C)
add_executable(ocl_add "${SRC}/main.c" "${SRC}/gpu_utils.c" "${SRC}/kernel.cu"
    "${SRC}/gpu_launch.c" "${SRC}/gpu_launch.h"
    "${SRC}/kernel.h" "${SRC}/complex_types.h" "${SRC}/gpu_utils.h" "${SRC}/gpu_ocl_internal.h"
    "${SRC}/kernel_device.h" "${SRC}/cuda_ocl_device.h")
target_include_directories(ocl_add PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(ocl_add PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../third_party/VkFFT")
target_include_directories(ocl_add PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../third_party/VkFFT/vkFFT")
target_compile_definitions(ocl_add PRIVATE USE_OPENCL=1
    CL_TARGET_OPENCL_VERSION=120 COMPLEX_PRECISION=${COMPLEX_PRECISION}
    VKFFT_BACKEND=3)
target_link_libraries(ocl_add PRIVATE OpenCL::OpenCL clblast)
if(WIN32)
    get_target_property(CLBLAST_TYPE clblast TYPE)
    if(CLBLAST_TYPE STREQUAL "SHARED_LIBRARY")
        add_custom_command(TARGET ocl_add POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:clblast>" "$<TARGET_FILE_DIR:ocl_add>"
            VERBATIM)
    endif()
endif()
if(NOT WIN32)
    target_link_libraries(ocl_add PRIVATE m)
endif()
set_target_properties(ocl_add PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

enable_testing()
add_test(NAME complex_add COMMAND "$<TARGET_FILE:ocl_add>")
