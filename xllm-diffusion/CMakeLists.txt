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
project(xllm_diffusion LANGUAGES CXX)
find_package(XLLM CONFIG REQUIRED)
if(DEFINED XLLM_REQUESTED_DEVICE AND NOT XLLM_REQUESTED_DEVICE STREQUAL "auto"
   AND NOT XLLM_REQUESTED_DEVICE STREQUAL XLLM_DEVICE_TYPE)
  message(FATAL_ERROR "The requested device does not match the installed xLLM SDK")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(XLLM_DEV_MODE "Use -O1 for development" OFF)
if(XLLM_DEV_MODE)
  add_compile_options(-O1)
endif()
# Preserve published include paths without requiring a neighboring xLLM tree.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include")
file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/include/xllm-diffusion" SYMBOLIC)
include(libraries.cmake)

# Resolve sibling wheels before system packages. Appending every link directory
# here would also embed the build environment's private copy of libxllm_core.
list(APPEND CMAKE_INSTALL_RPATH
  "$ORIGIN/../xllm/lib" "$ORIGIN/../torch/lib"
  "$<TARGET_FILE_DIR:torch>" "$<TARGET_FILE_DIR:Python::Python>")
if(USE_NPU)
  list(APPEND CMAKE_INSTALL_RPATH "$ORIGIN/../torch_npu/lib"
    "$ENV{PYTORCH_NPU_INSTALL_PATH}/lib" "$ENV{NPU_HOME_PATH}/lib64"
    "$ENV{ATB_HOME_PATH}/lib")
endif()

add_executable(xllm_diffusion xllm_diffusion.cpp)
target_link_libraries(xllm_diffusion PRIVATE diffusion_server)
add_executable(spawn_worker spawn_worker.cpp)
target_link_libraries(spawn_worker PRIVATE diffusion_application)
foreach(_target xllm_diffusion spawn_worker)
  set_target_properties(${_target} PROPERTIES ENABLE_EXPORTS ON)
  install(TARGETS ${_target} RUNTIME DESTINATION .)
endforeach()
include(CMakePackageConfigHelpers)
install(DIRECTORY
  api_service batch config distributed_runtime model model_context model_loader
  models parallel_state request runtime scheduler transport
  DESTINATION include/xllm-diffusion COMPONENT native_sdk
  FILES_MATCHING PATTERN "*.h" PATTERN "*.inc")
install(TARGETS diffusion_model EXPORT XLLMDiffusionTargets COMPONENT native_sdk)
install(EXPORT XLLMDiffusionTargets NAMESPACE XLLMDiffusion:: DESTINATION lib/cmake/XLLMDiffusion COMPONENT native_sdk)
configure_package_config_file(cmake/XLLMDiffusionConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/XLLMDiffusionConfig.cmake" INSTALL_DESTINATION lib/cmake/XLLMDiffusion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/XLLMDiffusionConfig.cmake"
  DESTINATION lib/cmake/XLLMDiffusion COMPONENT native_sdk)
include(CTest)
if(BUILD_TESTING)
  find_package(GTest CONFIG REQUIRED)
  add_custom_target(all_tests)
  add_subdirectory(tests)
endif()
