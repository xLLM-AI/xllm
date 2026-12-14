#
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
#
# ==============================================================================

cmake_minimum_required(VERSION 3.27)

get_filename_component(xllm_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(xllm_src "${xllm_root}/xllm")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(XLLMCommon LANGUAGES CXX)
  option(USE_CXX11_ABI "Use the C++11 libstdc++ ABI" ON)
  find_package(absl CONFIG REQUIRED)
  find_package(glog CONFIG REQUIRED)
  find_package(nlohmann_json CONFIG REQUIRED)
  if(NOT NATIVE_LIBRARY_BUILD_REVISION)
    execute_process(COMMAND git rev-parse HEAD
      WORKING_DIRECTORY "${xllm_root}"
      OUTPUT_VARIABLE NATIVE_LIBRARY_BUILD_REVISION
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
else()
  # Keep engine-wide libraries and device flags out of the SDK.
  set_property(DIRECTORY PROPERTY LINK_LIBRARIES "")
  set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS "")
  set_property(DIRECTORY PROPERTY INCLUDE_DIRECTORIES "")
endif()

include(CMakePackageConfigHelpers)
set(common_package_dir lib/cmake/XLLMCommon)
if(USE_CXX11_ABI)
  set(common_abi 1)
else()
  set(common_abi 0)
endif()

function(xllm_common_component target name component)
  add_library(XLLM::${name} ALIAS ${target})
  set_target_properties(${target} PROPERTIES
    EXPORT_NAME ${name} POSITION_INDEPENDENT_CODE ON)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_compile_definitions(${target} PUBLIC _GLIBCXX_USE_CXX11_ABI=${common_abi})
  install(TARGETS ${target} EXPORT XLLMCommon${component}Targets
    ARCHIVE DESTINATION lib/xllm-common COMPONENT native_sdk
    FILE_SET HEADERS DESTINATION include/xllm COMPONENT native_sdk)
  install(EXPORT XLLMCommon${component}Targets NAMESPACE XLLM::
    DESTINATION "${common_package_dir}" COMPONENT native_sdk)
endfunction()

add_library(xllm_base STATIC
  ${xllm_src}/core/util/env_var.cpp
  ${xllm_src}/core/util/json_reader.cpp
  ${xllm_src}/core/util/timer.cpp
  ${xllm_src}/core/util/uuid.cpp)
target_sources(xllm_base PUBLIC FILE_SET HEADERS BASE_DIRS "${xllm_src}" FILES
  ${xllm_src}/core/common/etcd_utils.h
  ${xllm_src}/core/util/concurrent_queue.h
  ${xllm_src}/core/util/env_var.h
  ${xllm_src}/core/util/json_reader.h
  ${xllm_src}/core/util/slice.h
  ${xllm_src}/core/util/timer.h
  ${xllm_src}/core/util/uuid.h)
target_link_libraries(xllm_base PUBLIC
  absl::random_random absl::strings absl::synchronization absl::time
  glog::glog nlohmann_json::nlohmann_json)
xllm_common_component(xllm_base base Base)

configure_package_config_file(XLLMCommonConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/XLLMCommonConfig.cmake"
  INSTALL_DESTINATION "${common_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/XLLMCommonConfig.cmake"
  DESTINATION "${common_package_dir}" COMPONENT native_sdk)
