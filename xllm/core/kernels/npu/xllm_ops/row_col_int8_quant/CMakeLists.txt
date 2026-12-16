# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.19)
project(row_col_int8_quant LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(SOC_VERSION "Ascend910_9382" CACHE STRING "Target SoC")
set(RUN_MODE "npu")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN installation")
if(NOT ASCEND_CANN_PACKAGE_PATH)
  message(FATAL_ERROR "Source the CANN environment before building")
endif()

include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
get_filename_component(XLLM_ROOT "${PROJECT_SOURCE_DIR}/../../../../.." ABSOLUTE)
ascendc_library(task_kernels SHARED
  ${PROJECT_SOURCE_DIR}/op_kernel/row_col_stats.cpp
  ${PROJECT_SOURCE_DIR}/op_kernel/row_col_merge.cpp
  ${PROJECT_SOURCE_DIR}/op_kernel/row_col_quant.cpp
)
ascendc_include_directories(task_kernels PRIVATE "${XLLM_ROOT}")
set_target_properties(task_kernels PROPERTIES OUTPUT_NAME task2_kernels)

find_package(Torch REQUIRED CONFIG PATHS "${TORCH_ROOT}/share/cmake/Torch" NO_DEFAULT_PATH)
find_package(glog CONFIG REQUIRED)
add_library(task_torch SHARED op_host/torch_binding.cpp op_host/aclnn_binding.cpp)
target_include_directories(task_torch PRIVATE
  "${XLLM_ROOT}"
  ${TORCH_INCLUDE_DIRS}
  "${TORCH_NPU_ROOT}/include"
  "${ASCEND_CANN_PACKAGE_PATH}/include"
  "${ACLNN_ROOT}/op_api/include"
)
target_compile_definitions(task_torch PRIVATE C10_USE_GLOG)
target_link_directories(task_torch PRIVATE "${TORCH_NPU_ROOT}/lib")
target_link_libraries(task_torch PRIVATE
  task_kernels ${TORCH_LIBRARIES} torch_npu glog::glog
  "${ASCEND_CANN_PACKAGE_PATH}/lib64/libnnopbase.so" ${CMAKE_DL_LIBS}
)
set_target_properties(task_torch PROPERTIES
  OUTPUT_NAME task2_torch
  BUILD_RPATH "$ORIGIN;${TORCH_ROOT}/lib;${TORCH_NPU_ROOT}/lib;${ASCEND_CANN_PACKAGE_PATH}/lib64"
)

add_executable(run_aclnn_example examples/run_aclnn_example.cpp)
target_include_directories(run_aclnn_example PRIVATE
  "${ACLNN_ROOT}/op_api/include" "${ASCEND_CANN_PACKAGE_PATH}/include"
)
target_link_libraries(run_aclnn_example PRIVATE
  "${ACLNN_ROOT}/op_api/lib/libcust_opapi.so"
  "${ASCEND_CANN_PACKAGE_PATH}/lib64/libnnopbase.so"
  "${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so"
  glog::glog
)
set_target_properties(run_aclnn_example PROPERTIES
  BUILD_RPATH "$ORIGIN/../aclnn_install/vendors/community_task2/op_api/lib;${ASCEND_CANN_PACKAGE_PATH}/lib64"
)
