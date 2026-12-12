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

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
get_property(_core_libraries GLOBAL PROPERTY XLLM_CORE_LIBRARIES)
set(_core_objects)
foreach(_library IN LISTS _core_libraries)
  list(APPEND _core_objects "$<TARGET_OBJECTS:${_library}>")
endforeach()
# Keep each implementation and startup registration exactly once. Normal
# archive dependencies resolve third-party objects shared by several targets.
add_library(xllm_core SHARED "$<REMOVE_DUPLICATES:${_core_objects}>")
add_library(XLLM::core ALIAS xllm_core)
add_dependencies(xllm_core xllm_public_glog)
set_property(TARGET xllm_core APPEND PROPERTY LINK_DEPENDS "$<TARGET_FILE:glog::glog>")
xllm_export_native_host(xllm_core)
# FFmpeg's AArch64 assembly uses local data relocations. Keep its private
# static symbols local to the shared runtime, as for the private TLS libraries.
target_link_options(xllm_core PRIVATE
  "LINKER:--exclude-libs,libavcodec.a:libavformat.a:libavutil.a:libswscale.a:libswresample.a")
target_link_options(xllm_core PRIVATE
  "LINKER:--whole-archive,$<TARGET_FILE:glog::glog>,--no-whole-archive")
# Every application and Python module shares the same runtime state.
target_link_libraries(xllm_core PRIVATE
  ${_core_libraries}
  brpc leveldb::leveldb ${OpenCV_LIBS} ${FFMPEG_LIBRARIES})
if(USE_NPU)
  # Kernel APIs used only by downstream applications must also stay exported.
  target_link_options(xllm_core PRIVATE
    "LINKER:--whole-archive,$<TARGET_FILE:XLLMKernel::native>,--no-whole-archive")
endif()
target_link_libraries(xllm_core PUBLIC XLLMKernel::headers torch Python::Python)
target_compile_features(xllm_core PUBLIC cxx_std_20)
target_include_directories(xllm_core PUBLIC
  "$<BUILD_INTERFACE:${COMMON_INCLUDE_DIRS}>"
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/xllm>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/xllm/proto>
  $<INSTALL_INTERFACE:include>
  $<INSTALL_INTERFACE:include/xllm>
  $<INSTALL_INTERFACE:include/xllm/core>
  $<INSTALL_INTERFACE:include/xllm/proto>
  $<INSTALL_INTERFACE:include/vendor>
  $<INSTALL_INTERFACE:include/third_party>)
get_target_property(_native_defines native_extension INTERFACE_COMPILE_DEFINITIONS)
get_target_property(_native_options native_extension INTERFACE_COMPILE_OPTIONS)
target_compile_definitions(xllm_core PUBLIC ${_native_defines} YLT_ENABLE_IBV)
if(_native_options)
  target_compile_options(xllm_core PUBLIC ${_native_options})
endif()
if(CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(_runtime_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
else()
  set(_runtime_dir "${CMAKE_CURRENT_BINARY_DIR}")
endif()
# The executables must resolve the runtime's ASIO dependency at link time,
# before Python packages the wheel. Keep it beside the Mooncake executables.
set_target_properties(asio_shared PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${_runtime_dir}")
set_target_properties(xllm_core PROPERTIES EXPORT_NAME core
  LINKER_LANGUAGE CXX LIBRARY_OUTPUT_DIRECTORY "${_runtime_dir}/lib"
  BUILD_WITH_INSTALL_RPATH TRUE
  BUILD_RPATH "$ORIGIN;$ORIGIN/.."
  INSTALL_RPATH "$ORIGIN;$ORIGIN/.."
  INSTALL_RPATH_USE_LINK_PATH TRUE)
if(USE_NPU)
  target_link_libraries(xllm_core PUBLIC
    $<BUILD_INTERFACE:torch_npu> $<BUILD_INTERFACE:torch_python>
    $<BUILD_INTERFACE:ascendcl> $<BUILD_INTERFACE:atb_customize>)
  # Some Torch wheels embed TensorPipe in libtorch_cpu instead of shipping
  # a standalone library. Link it explicitly only when this Torch provides it.
  find_library(TENSORPIPE_LIBRARY NAMES tensorpipe
    HINTS "${TORCH_INSTALL_PREFIX}/lib"
          "$ENV{PYTORCH_INSTALL_PATH}/lib"
          "$ENV{PYTORCH_NPU_INSTALL_PATH}/lib"
    NO_DEFAULT_PATH)
  if(TENSORPIPE_LIBRARY)
    target_link_libraries(xllm_core PRIVATE "${TENSORPIPE_LIBRARY}")
  endif()
elseif(USE_MUSA)
  target_link_libraries(xllm_core PRIVATE atomic musa_python torch_cpu c10)
endif()
install(TARGETS xllm_core EXPORT XLLMTargets LIBRARY DESTINATION lib COMPONENT native_sdk)
install(EXPORT XLLMTargets NAMESPACE XLLM:: DESTINATION lib/cmake/XLLM COMPONENT native_sdk)
# Public third-party headers travel with the SDK; applications do not depend
# on the producer's vcpkg or source tree.
if(DEFINED VCPKG_INSTALLED_DIR AND DEFINED VCPKG_TARGET_TRIPLET)
  install(DIRECTORY "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/include/"
    DESTINATION include/vendor COMPONENT native_sdk
    PATTERN "pybind11" EXCLUDE PATTERN "gtest" EXCLUDE
    PATTERN "gmock" EXCLUDE PATTERN "benchmark" EXCLUDE)
endif()
install(DIRECTORY "${XLLM_PYBIND11_INCLUDE_ROOT}/pybind11"
  DESTINATION include/vendor COMPONENT native_sdk)
foreach(_include IN LISTS OpenCV_INCLUDE_DIRS)
  install(DIRECTORY "${_include}/opencv2" DESTINATION include/vendor COMPONENT native_sdk)
endforeach()
# BRPC stages its public and generated headers together at build time.
install(DIRECTORY "${BRPC_OUTPUT_DIR}/include/"
  DESTINATION include/vendor COMPONENT native_sdk)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/third_party/etcd_cpp_apiv3/etcd"
  DESTINATION include/third_party COMPONENT native_sdk)
# Mirror the public include roots, without exporting submodule tests, examples
# or the build tree's private include directories.
set(_sdk_header_dirs
  cpprestsdk/Release/include
  minja/include
  Mooncake/mooncake-common/include
  Mooncake/mooncake-store/include
  Mooncake/mooncake-transfer-engine/include
  sentencepiece)
if(USE_CUDA)
  list(APPEND _sdk_header_dirs cutlass/include cutlass/tools/util/include)
endif()
foreach(_dir IN LISTS _sdk_header_dirs)
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/third_party/${_dir}/"
    DESTINATION "include/third_party/${_dir}" COMPONENT native_sdk
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "*.inc"
    PATTERN "*.cuh" PATTERN "*.inl")
  target_include_directories(xllm_core INTERFACE
    "$<INSTALL_INTERFACE:include/third_party/${_dir}>")
endforeach()
set(XLLM_DEVICE_TYPE "cpu")
foreach(_device NPU CUDA MLU MUSA DCU ILU MACA)
  if(USE_${_device})
    string(TOLOWER "${_device}" XLLM_DEVICE_TYPE)
  endif()
endforeach()
configure_package_config_file("${PROJECT_SOURCE_DIR}/cmake/XLLMConfig.cmake.in"
  "${PROJECT_BINARY_DIR}/XLLMConfig.cmake" INSTALL_DESTINATION lib/cmake/XLLM)
install(FILES "${PROJECT_BINARY_DIR}/XLLMConfig.cmake"
  DESTINATION lib/cmake/XLLM COMPONENT native_sdk)
