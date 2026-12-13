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
    torch_api/npu_triton_recurrent_gated_delta_rule.cpp
    torch_api/npu_triton_fused_sigmoid_gating_delta_rule_update.cpp
    torch_api/npu_triton_fused_qkvzba_split_reshape.cpp
  INCLUDES "${PROJECT_SOURCE_DIR}/xllm-kernel"
  DEPS
    "${NPU_RUNTIME_SO}"
    ascendcl
    nlohmann_json::nlohmann_json
    glog::glog
)

# Native tests and the wheel share the same package layout.
if(CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  get_filename_component(_package_root "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}" DIRECTORY)
else()
  set(_package_root "${CMAKE_BINARY_DIR}")
endif()
set(_triton_dir "${_package_root}/xllm_kernel/triton_npu/binary")
set(_triton_stamp "${CMAKE_CURRENT_BINARY_DIR}/binaries.stamp")
# The wheel build tree may be cleaned independently of the CMake tree.
if(NOT IS_DIRECTORY "${_triton_dir}")
  file(REMOVE "${_triton_stamp}")
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)
file(GLOB_RECURSE TRITON_KERNEL_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.py")
set(_triton_builder "${PROJECT_SOURCE_DIR}/scripts/build_support/npu_triton.py")
add_custom_command(
  OUTPUT "${_triton_stamp}"
  COMMAND ${CMAKE_COMMAND} -E env
    "PYTHONPATH=${PROJECT_SOURCE_DIR}:$ENV{PYTHONPATH}"
    ${Python3_EXECUTABLE} "${_triton_builder}"
      --source-dir "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
      --binary-dir "${_triton_dir}"
      --stamp "${_triton_stamp}"
  DEPENDS "${_triton_builder}" ${TRITON_KERNEL_SOURCES}
  COMMENT "Compiling native NPU Triton kernels"
  VERBATIM)
add_custom_target(triton_npu_binaries DEPENDS "${_triton_stamp}")
add_dependencies(triton_adapter triton_npu_binaries)
install(DIRECTORY "${_triton_dir}" DESTINATION xllm_kernel/triton_npu)
