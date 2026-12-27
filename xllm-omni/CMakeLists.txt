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
  include("${XLLMNative_DIR}/cc_library.cmake")

  # Exposing the checkout root here would shadow installed xllm/... headers
  # with a second copy from the source tree. Expose only Omni's headers.
  set(omni_include_dir "${CMAKE_CURRENT_BINARY_DIR}/include")
  file(MAKE_DIRECTORY "${omni_include_dir}/xllm-omni")
  foreach(dir IN ITEMS api_service core)
    file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}/${dir}"
         "${omni_include_dir}/xllm-omni/${dir}" SYMBOLIC)
  endforeach()
elseif(NOT USE_NPU)
  return()
else()
  include(cc_library)
  set(XLLMNative_PROTO_DIR "${PROJECT_SOURCE_DIR}/xllm/proto")
  set(omni_include_dir "${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()

add_subdirectory(proto)

# The pipeline bridge uses the Tensor caster implemented by libtorch_python.
find_library(OMNI_TORCH_PYTHON torch_python HINTS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED)

cc_library(
  NAME
    omni_sdk
  INCLUDES
    "${omni_include_dir}"
  DEPS
    :omni_proto
    $<COMPILE_ONLY:unofficial::brpc::brpc>
    Folly::folly
    gflags::gflags
    glog::glog
    Python::Python
    ${OMNI_TORCH_PYTHON}
)

add_subdirectory(api_service)
add_subdirectory(core)
add_subdirectory(entrypoints)
add_subdirectory(python)

# Link the objects directly. The entry points are discovered with dlsym and
# have no link-time references that would extract them from a static archive.
# Resolve protobuf and Abseil in the core before Torch's static dependencies.
set(omni_backend_deps
  XLLM::core
  :omni_proto
  :omni_api_service
  :omni_distributed_runtime
  :omni_batch
  :omni_config
  :omni_model
  :omni_model_loader
  :omni_parallel_state
  :omni_request
  :omni_runtime
  :omni_scheduler
  :omni_transport
  :omni_entrypoints
)
add_library(xllm_omni MODULE)
target_link_libraries(xllm_omni PRIVATE ${omni_backend_deps})
target_link_options(xllm_omni PRIVATE "LINKER:-z,defs")
set_target_properties(xllm_omni PROPERTIES
  INSTALL_RPATH "$ORIGIN"
  BUILD_WITH_INSTALL_RPATH ON
)
if(TARGET xllm)
  # The server discovers its backend next to the executable in both the build
  # tree and the installed wheel.
  set_target_properties(xllm_omni PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:xllm>")
  if(BUILD_TESTING)
    add_subdirectory(tests)
  endif()
endif()
install(TARGETS xllm_omni LIBRARY DESTINATION . COMPONENT omni)
