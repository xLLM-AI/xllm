# Copyright 2026 The xLLM Authors.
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

# xLLM and Mooncake share one glog/gflags pair so shared libraries do not
# register the same flags more than once.
# Install separately so downstream find_package calls receive imported targets,
# including Mooncake's compile definitions on glog::glog.
include(FetchContent)
FetchContent_Declare(xllm_gflags
  URL https://api.github.com/repos/gflags/gflags/tarball/v2.2.2
  URL_HASH SHA256=660b2cd42849d720f8b403c4e78b6e16bdd05c9af33c0fdd19860c96d7b695c0)
FetchContent_Declare(xllm_glog
  URL https://api.github.com/repos/google/glog/tarball/v0.6.0
  URL_HASH SHA256=8eb8a80e63839beb9587bbd7deb95ba263bc112f55db9042c6cd8c77f69a2a1f)

set(_logging_prefix "${CMAKE_BINARY_DIR}/shared-logging")
if(USE_CXX11_ABI)
  set(_logging_cxx_flags "-D_GLIBCXX_USE_CXX11_ABI=1")
else()
  set(_logging_cxx_flags "-D_GLIBCXX_USE_CXX11_ABI=0")
endif()
foreach(dependency gflags glog)
  FetchContent_GetProperties(xllm_${dependency})
  if(NOT xllm_${dependency}_POPULATED)
    FetchContent_Populate(xllm_${dependency})
  endif()
  set(_logging_options "")
  if(dependency STREQUAL "gflags")
    list(APPEND _logging_options
      -DGFLAGS_BUILD_SHARED_LIBS=ON -DGFLAGS_BUILD_STATIC_LIBS=OFF
      -DGFLAGS_BUILD_gflags_nothreads_LIB=OFF)
  else()
    # Export a target dependency instead of -lgflags, which can select vcpkg's
    # static archive alongside Mooncake's shared gflags library.
    list(APPEND _logging_options
      -DWITH_GFLAGS=ON -DWITH_GTEST=OFF -DWITH_UNWIND=OFF
      -DGFLAGS_USE_TARGET_NAMESPACE=ON
      "-Dgflags_DIR=${_logging_prefix}/lib/cmake/gflags")
  endif()
  execute_process(
    COMMAND ${CMAKE_COMMAND}
      -S "${xllm_${dependency}_SOURCE_DIR}"
      -B "${xllm_${dependency}_BINARY_DIR}"
      -G "${CMAKE_GENERATOR}"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_CXX_FLAGS=${_logging_cxx_flags}"
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF
      "-DCMAKE_INSTALL_PREFIX=${_logging_prefix}"
      -DCMAKE_INSTALL_LIBDIR=lib "-DCMAKE_INSTALL_RPATH=$ORIGIN"
      ${_logging_options}
    COMMAND_ERROR_IS_FATAL ANY)
  execute_process(
    COMMAND ${CMAKE_COMMAND} --build "${xllm_${dependency}_BINARY_DIR}" --parallel 4
    COMMAND_ERROR_IS_FATAL ANY)
  execute_process(
    COMMAND ${CMAKE_COMMAND} --install "${xllm_${dependency}_BINARY_DIR}"
    COMMAND_ERROR_IS_FATAL ANY)
endforeach()

set(gflags_DIR "${_logging_prefix}/lib/cmake/gflags")
set(glog_DIR "${_logging_prefix}/lib/cmake/glog")
# brpc uses find_library rather than the package's imported targets.
set(GFLAGS_LIBRARY "${_logging_prefix}/lib/libgflags.so" CACHE FILEPATH "gflags library" FORCE)
set(GLOG_LIB "${_logging_prefix}/lib/libglog.so" CACHE FILEPATH "glog library" FORCE)
