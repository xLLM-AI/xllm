# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

# Native worker targets. The standalone Python extension has a separate,
# explicit source list in xllm-kernel/setup.py and registers xllm_kernel::*.
include(cc_library)

add_subdirectory(atb_adapter)
add_subdirectory(triton_adapter)
add_subdirectory(tilelang)
add_subdirectory(xllm_ops)

# Keep this adapter's cache separate from torch_npu's incompatible TLS cache.
set_source_files_properties(rope.cpp PROPERTIES
  COMPILE_OPTIONS "-fvisibility=hidden"
)

cc_library(
  NAME
    npu_kernels
  HDRS
    cp_context.h
    npu_ops_api.h
    npu_ops_library.h
    native_host_path.h
    paged_attention_tiling_layout.h
    soc.h
    aclnn/pytorch_npu_helper.hpp
  SRCS
    active.cpp
    attention.cpp
    fused_layernorm.cpp
    matmul.cpp
    matmul_reduce_scatter.cpp
    npu_causal_conv1d.cpp
    npu_fused_infer_attention.cpp
    npu_grouped_matmul.cpp
    npu_moe_gating_topk_softmax.cpp
    mega_moe.cpp
    dispatch_ffn_combine.cpp
    dispatch_gmm_combine_decode.cpp
    npu_moe_distribute_combine_v2.cpp
    npu_moe_distribute_dispatch_v2.cpp
    npu_moe_init_routing_v2.cpp
    npu_moe_token_unpermute.cpp
    rope.cpp
    npu_recurrent_gated_delta_rule.cpp
    w4a8_dynamic_moe_preprocess.cpp
    npu_ops_library.cpp
  INCLUDES
    "${PROJECT_SOURCE_DIR}/xllm-kernel"
    "$ENV{PYTORCH_NPU_INSTALL_PATH}/include/third_party/op-plugin"
  DEPS
    glog::glog
    torch
    torch_npu
    :atb_adapter
    xllm_ops
    nnopbase
    # The monolithic opapi duplicates CANN 9.3 split-library metadata at exit.
    opapi_nn
)
