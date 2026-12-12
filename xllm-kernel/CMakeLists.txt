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

cmake_minimum_required(VERSION 3.27)
project(xllm_kernel LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(USE_NPU "Build Ascend device adapters" OFF)
find_package(Torch REQUIRED)
add_library(kernel_headers INTERFACE)
target_compile_features(kernel_headers INTERFACE cxx_std_20)
separate_arguments(_kernel_torch_options NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(kernel_headers INTERFACE ${_kernel_torch_options})
set_target_properties(kernel_headers PROPERTIES EXPORT_NAME headers)
target_include_directories(kernel_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(kernel_headers INTERFACE torch)
set(_kernel_targets kernel_headers)
if(USE_NPU)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(glog CONFIG REQUIRED)
  find_package(nlohmann_json CONFIG QUIET)
  if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    set(JSON_Install ON CACHE BOOL "" FORCE)
    FetchContent_Declare(nlohmann_json
      URL https://github.com/nlohmann/json/releases/download/v3.11.2/json.tar.xz
      URL_HASH SHA256=8c4b26bf4b422252e13f332bc5e388ec0ab5c3443d24399acb675e68278d341f
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(nlohmann_json)
  endif()
  add_library(kernel_native STATIC
    csrc/npu/utils.cpp
    csrc/npu/mega_moe.cpp
    csrc/npu/dispatch_ffn_combine.cpp
    csrc/npu/dispatch_gmm_combine_decode.cpp
    csrc/npu/replace_token.cpp
    csrc/npu/laser_attention.cpp
    csrc/npu/top_k_top_p.cpp)
  set_target_properties(kernel_native PROPERTIES EXPORT_NAME native)
  add_subdirectory(csrc/npu/atb_adapter)
  add_subdirectory(csrc/npu/triton_adapter)
  foreach(_target kernel_native kernel_atb kernel_triton)
    target_compile_definitions(${_target} PRIVATE USE_NPU BUILD_LIBTORCH C10_USE_GLOG TORCH_HIGHER_THAN_PTA6 TORCH_SETCUSTOMHANDLER=ON)
    target_include_directories(${_target} PRIVATE
      "${TORCH_NPU_ROOT}/include" "${TORCH_NPU_ROOT}/include/third_party/op-plugin"
      "$ENV{NPU_HOME_PATH}/include" "$ENV{NPU_HOME_PATH}/include/aclnnop" "$ENV{ATB_HOME_PATH}/include")
    target_link_libraries(${_target} PUBLIC kernel_headers PRIVATE $<BUILD_INTERFACE:glog::glog> $<BUILD_INTERFACE:nlohmann_json::nlohmann_json> $<BUILD_INTERFACE:Python::Module>)
  endforeach()
  foreach(_dependency glog::glog nlohmann_json::nlohmann_json)
    get_target_property(_dependency_includes ${_dependency} INTERFACE_INCLUDE_DIRECTORIES)
    if(_dependency STREQUAL "glog::glog")
      set(_headers glog)
    else()
      set(_headers nlohmann)
    endif()
    foreach(_include IN LISTS _dependency_includes)
      if(IS_DIRECTORY "${_include}/${_headers}")
        install(DIRECTORY "${_include}/${_headers}" DESTINATION include FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")
      endif()
    endforeach()
  endforeach()
  list(APPEND _kernel_targets kernel_native kernel_atb kernel_triton)
endif()
install(TARGETS ${_kernel_targets} EXPORT XLLMKernelTargets ARCHIVE DESTINATION lib)
install(EXPORT XLLMKernelTargets NAMESPACE XLLMKernel:: DESTINATION lib/cmake/XLLMKernel)
install(DIRECTORY csrc/ DESTINATION include/csrc FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "*.inc")
configure_package_config_file(cmake/XLLMKernelConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/XLLMKernelConfig.cmake INSTALL_DESTINATION lib/cmake/XLLMKernel)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/XLLMKernelConfig.cmake DESTINATION lib/cmake/XLLMKernel)
