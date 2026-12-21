# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0.

include(cc_library)

if(USE_NPU AND TARGET build_etcd_wrapper)
  get_target_property(etcd_dir build_etcd_wrapper BINARY_DIR)
  set(generator "${PROJECT_SOURCE_DIR}/scripts/build_support/generate_mooncake_etcd.py")
  set(wrappers "${CMAKE_CURRENT_BINARY_DIR}/mooncake_etcd_wrappers.inc")
  # cgo writes the header alongside the .so, Mooncake's declared output.
  # Stage the backend even when only the transfer engine is built.
  add_custom_command(
    OUTPUT "${wrappers}"
    COMMAND "${Python3_EXECUTABLE}" "${generator}" "${etcd_dir}/libetcd_wrapper.h" "${wrappers}"
    DEPENDS stage_mooncake_ha_runtime "${etcd_dir}/libetcd_wrapper.so" "${generator}"
    VERBATIM
  )
  add_library(xllm_mooncake_etcd_loader STATIC mooncake_etcd_loader.cpp "${wrappers}")
  # Keep the forwarders local to the consuming library.
  set_target_properties(xllm_mooncake_etcd_loader PROPERTIES CXX_VISIBILITY_PRESET hidden)
  target_include_directories(xllm_mooncake_etcd_loader PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${etcd_dir}")
  target_link_libraries(xllm_mooncake_etcd_loader PRIVATE glog::glog ${CMAKE_DL_LIBS})
endif()

set(MOONCAKE_TRANSFER_ENGINE_SRCS)
if(USE_NPU OR USE_MLU OR USE_DCU)
  list(APPEND MOONCAKE_TRANSFER_ENGINE_SRCS
    mooncake_transfer_engine.cpp
    mooncake_session_service.cpp)
endif()

cc_library(
  NAME
    transfer_types
  HDRS
    byte_region.h
)

cc_library(
  NAME
    mooncake_transfer_engine
  HDRS
    byte_region.h
    mooncake_transfer_engine.h
    mooncake_session_service.h
  SRCS
    ${MOONCAKE_TRANSFER_ENGINE_SRCS}
  DEPS
    :transfer_types
    :common
    :platform
    :util
    glog::glog
    torch
    mooncake_store
    proto::xllm_proto
    unofficial::brpc::brpc
)
