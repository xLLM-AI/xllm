# Copyright 2027 The xLLM Authors. Licensed under Apache-2.0.
include(cc_library)
find_package(ASC REQUIRED HINTS "$ENV{NPU_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
enable_language(ASC)

set(verify_dir "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/ascendc/greedy_prefix_verify")

cc_library(
  NAME
    ascendc_kernels
  HDRS
    greedy_prefix_verify.h
    "${verify_dir}/verify_inputs.h"
    "${verify_dir}/greedy_prefix_verify_launch.h"
  SRCS
    greedy_prefix_verify.cpp
    "${verify_dir}/verify_inputs.cpp"
    "${verify_dir}/greedy_prefix_verify.asc"
  DEPS
    torch
    torch_npu
    ascendc_runtime_deps
    glog::glog
)
target_include_directories(ascendc_kernels PRIVATE "${PROJECT_SOURCE_DIR}/xllm-kernel")
set_target_properties(ascendc_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
