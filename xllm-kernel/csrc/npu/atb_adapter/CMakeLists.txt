# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

include(cc_library)

cc_library(
  NAME atb_adapter
  HDRS
    atb_common.h
    operation_cache_compute.h
    operation_create.h
    ops_api.h
    utils.h
  SRCS
    atb_common.cpp
    operation_cache_compute.cpp
    paged_attention_atb.cpp
    reshape_and_cach_atb.cpp
    rope_atb.cpp
    self_attention_atb.cpp
    utils.cpp
  INCLUDES "${PROJECT_SOURCE_DIR}/xllm-kernel"
  DEPS glog::glog torch torch_npu atb_customize atb
)

# torch_npu's libop_plugin_atb contains incompatible caches with the same names.
set_target_properties(atb_adapter PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
