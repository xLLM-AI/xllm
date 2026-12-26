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

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(xllm_omni LANGUAGES CXX)
  find_package(XLLMNative CONFIG REQUIRED)
  find_package(unofficial-brpc CONFIG REQUIRED)
  find_package(Python COMPONENTS Interpreter Development REQUIRED)
endif()

add_library(xllm_omni_objects OBJECT)
set_target_properties(xllm_omni_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(xllm_omni_objects PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(xllm_omni_objects PUBLIC
  XLLM::native_extension
  $<COMPILE_ONLY:unofficial::brpc::brpc>
  $<COMPILE_ONLY:Python::Python>
)

add_subdirectory(api_service)
add_subdirectory(core)
add_subdirectory(entrypoints)
add_subdirectory(python)

# The host exports its runtime and registries. Linking static host libraries
# here would duplicate global configuration, metrics and protobuf descriptors.
add_library(xllm_omni MODULE)
target_link_libraries(xllm_omni PRIVATE xllm_omni_objects)
set_target_properties(xllm_omni PROPERTIES
  INSTALL_RPATH "$ORIGIN"
  BUILD_WITH_INSTALL_RPATH ON
)
if(TARGET xllm)
  add_dependencies(xllm_omni_objects xllm)
  # The server discovers its backend next to the executable in both the build
  # tree and the installed wheel.
  set_target_properties(xllm_omni PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:xllm>")
  if(BUILD_TESTING)
    add_subdirectory(tests)
  endif()
endif()
install(TARGETS xllm_omni LIBRARY DESTINATION . COMPONENT omni)
