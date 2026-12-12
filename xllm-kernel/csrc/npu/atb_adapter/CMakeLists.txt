# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

add_library(kernel_atb STATIC
  atb_common.cpp
  operation_cache_compute.cpp
  paged_attention_atb.cpp
  reshape_and_cach_atb.cpp
  rope_atb.cpp
  self_attention_atb.cpp
  utils.cpp)
# torch_npu's libop_plugin_atb contains incompatible caches with the same names.
set_target_properties(kernel_atb PROPERTIES
  EXPORT_NAME atb_adapter
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
