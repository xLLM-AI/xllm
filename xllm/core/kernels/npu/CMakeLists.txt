include(cc_library)

add_subdirectory("${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/atb_adapter"
  "${CMAKE_BINARY_DIR}/xllm-kernel/atb_adapter")
add_subdirectory("${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/triton_adapter"
  "${CMAKE_BINARY_DIR}/xllm-kernel/triton_adapter")

# Direct Ascend C launches and TileLang-generated objects use the same CANN runtime.
add_library(ascendc_runtime_deps INTERFACE)
target_link_libraries(ascendc_runtime_deps
  INTERFACE
    "$ENV{NPU_HOME_PATH}/lib64/libascendc_runtime.a"
    "$ENV{NPU_HOME_PATH}/lib64/libtiling_api.a"
    "$ENV{NPU_HOME_PATH}/lib64/libascendcl.so"
    "$ENV{NPU_HOME_PATH}/lib64/libruntime.so"
    "$ENV{NPU_HOME_PATH}/lib64/libplatform.so"
    "$ENV{NPU_HOME_PATH}/lib64/libc_sec.so"
    "$ENV{NPU_HOME_PATH}/lib64/libascend_dump.so"
    "$ENV{NPU_HOME_PATH}/lib64/libprofapi.so"
    "$ENV{NPU_HOME_PATH}/lib64/libmmpa.so"
    unified_dlog
    m
    dl
)

add_subdirectory(ascendc)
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
    npu_ops_api.h
    npu_ops_library.h
    paged_attention_tiling_layout.h
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/aclnn/pytorch_npu_helper.hpp"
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
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/mega_moe.cpp"
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/dispatch_ffn_combine.cpp"
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/dispatch_gmm_combine_decode.cpp"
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
    :util
    :atb_adapter
    xllm_ops
    nnopbase
    # The monolithic opapi duplicates CANN 9.3 split-library metadata at exit.
    opapi_nn
    :platform
    platform_npu
)
