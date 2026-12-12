# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

add_library(kernel_triton STATIC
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
  torch_api/npu_triton_split_rmsnorm_rope.cpp)
set_target_properties(kernel_triton PROPERTIES EXPORT_NAME triton_adapter)
