# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
cmake_minimum_required(VERSION 3.19)
find_package(ASC REQUIRED)
project(xllm_fabric_kernels LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# The collective uses the device-side, header-only ACLSHMEM operations.
set(SHMEM_ROOT "$ENV{SHMEM_ROOT}" CACHE PATH "Complete ACLSHMEM source/header installation")
if(NOT EXISTS "${SHMEM_ROOT}/src/device/ub2gm/mte/shmem_device_mte.hpp")
    message(FATAL_ERROR "Set SHMEM_ROOT to the complete ACLSHMEM source (device headers required)")
endif()
ascendc_library(xllm_fabric_kernels STATIC fabric_h2d_allgather.asc fabric_block_copy.asc)
target_include_directories(xllm_fabric_kernels PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device"
    "${SHMEM_ROOT}/src/device_simt")
target_compile_options(xllm_fabric_kernels PRIVATE --npu-arch=dav-2201)
