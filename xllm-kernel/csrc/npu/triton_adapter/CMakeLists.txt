# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

include(cc_library)

cc_library(
  NAME triton_adapter
  HDRS
    args_builder.h
    kernel_registry.h
    operation_base.h
    operations.h
    torch_api/operation_factory.h
    torch_api/triton_ops_api.h
  SRCS
    kernel_registry.cpp
    torch_api/npu_triton_l2norm.cpp
    torch_api/npu_triton_rope_inplace.cpp
    torch_api/npu_triton_fused_gdn_gating.cpp
    torch_api/npu_triton_layernorm_fwd.cpp
    torch_api/npu_triton_causal_conv1d_update.cpp
    torch_api/npu_triton_causal_conv1d_update_v2.cpp
    torch_api/npu_triton_recurrent_gated_delta_rule.cpp
    torch_api/npu_triton_fused_sigmoid_gating_delta_rule_update.cpp
    torch_api/npu_triton_chunk_gated_delta_rule.cpp
    torch_api/npu_triton_fused_qkvzba_split_reshape.cpp
    torch_api/npu_triton_split_rmsnorm_rope.cpp
  INCLUDES "${PROJECT_SOURCE_DIR}/xllm-kernel"
  DEPS
    "${NPU_RUNTIME_SO}"
    ascendcl
    nlohmann_json::nlohmann_json
    glog::glog
)

if(DEFINED ENV{TRITON_BINARY_PATH} AND NOT "$ENV{TRITON_BINARY_PATH}" STREQUAL "")
  # User-provided bundles are read-only inputs, never compiler output.
  set(TRITON_BIN_PATH "$ENV{TRITON_BINARY_PATH}" CACHE INTERNAL "NPU Triton binaries")
else()
  set(TRITON_BIN_PATH "${CMAKE_BINARY_DIR}/xllm-kernel/triton_npu/binary"
    CACHE INTERNAL "NPU Triton binaries")

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  file(GLOB_RECURSE TRITON_KERNEL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.py")
  set(_triton_builder "${PROJECT_SOURCE_DIR}/scripts/build_support/npu_triton.py")
  set(_triton_stamp "${CMAKE_CURRENT_BINARY_DIR}/binaries.stamp")
  add_custom_command(
    OUTPUT "${_triton_stamp}"
    COMMAND ${CMAKE_COMMAND} -E env
      "PYTHONPATH=${PROJECT_SOURCE_DIR}:$ENV{PYTHONPATH}"
      ${Python3_EXECUTABLE} "${_triton_builder}"
        --source-dir "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
        --binary-dir "${TRITON_BIN_PATH}"
    COMMAND ${CMAKE_COMMAND} -E touch "${_triton_stamp}"
    DEPENDS "${_triton_builder}" ${TRITON_KERNEL_SOURCES}
    COMMENT "Compiling native NPU Triton kernels"
    VERBATIM)
  add_custom_target(triton_npu_binaries DEPENDS "${_triton_stamp}")
  add_dependencies(triton_adapter triton_npu_binaries)
endif()
target_compile_definitions(triton_adapter PUBLIC
  TRITON_BINARY_PATH="${TRITON_BIN_PATH}")
