# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

include(ExternalProject)
set(_public_glog_prefix "${PROJECT_BINARY_DIR}/public_glog/install")
set(_public_glog_library "${PROJECT_BINARY_DIR}/public_glog/build/_deps/glog-build/libglog.a")
if(USE_CXX11_ABI)
  set(_public_glog_abi 1)
else()
  set(_public_glog_abi 0)
endif()
ExternalProject_Add(xllm_public_glog
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/public_glog"
  BINARY_DIR "${PROJECT_BINARY_DIR}/public_glog/build"
  BUILD_ALWAYS TRUE
  INSTALL_COMMAND ""
  CMAKE_ARGS
    "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_INSTALL_PREFIX=${_public_glog_prefix}"
    "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
    "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=${_public_glog_abi}"
    "-Dgflags_DIR=${gflags_DIR}"
  BUILD_BYPRODUCTS "${_public_glog_library}")
get_target_property(_glog_target glog::glog ALIASED_TARGET)
if(NOT _glog_target)
  set(_glog_target glog::glog)
endif()
get_target_property(_glog_configurations ${_glog_target} IMPORTED_CONFIGURATIONS)
set_property(TARGET ${_glog_target} PROPERTY IMPORTED_LOCATION "${_public_glog_library}")
foreach(_configuration IN LISTS _glog_configurations)
  set_property(TARGET ${_glog_target} PROPERTY
    IMPORTED_LOCATION_${_configuration} "${_public_glog_library}")
endforeach()
add_dependencies(${_glog_target} xllm_public_glog)
