include(cc_test)

cc_test(
  NAME
    apply_token_bitmask_wrapper_test
  SRCS
    apply_token_bitmask_wrapper_test.cpp
  DEPS
    :sampler
    :tilelang_kernels
    torch
    GTest::gtest_main
    glog::glog
    unified_dlog
)

cc_test(
  NAME
    spec_verify_token_update_wrapper_test
  SRCS
    spec_verify_token_update_wrapper_test.cpp
  DEPS
    :tilelang_kernels
    torch
    GTest::gtest_main
    glog::glog
    unified_dlog
)

cc_test(
  NAME
    spec_verify_attention_tiling_update_wrapper_test
  SRCS
    spec_verify_attention_tiling_update_wrapper_test.cpp
  DEPS
    :tilelang_kernels
    torch
    GTest::gtest_main
    glog::glog
    unified_dlog
)

target_compile_definitions(spec_verify_attention_tiling_update_wrapper_test PRIVATE
  XLLM_TEST_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

cc_test(
  NAME
    fused_gdn_gating_wrapper_test
  SRCS
    fused_gdn_gating_wrapper_test.cpp
  DEPS
    :tilelang_kernels
    torch
    GTest::gtest_main
    glog::glog
    unified_dlog
)

cc_test(
  NAME
    split_qkv_rmsnorm_mrope_wrapper_test
  SRCS
    split_qkv_rmsnorm_mrope_wrapper_test.cpp
  DEPS
    :tilelang_kernels
    torch
    GTest::gtest_main
    glog::glog
    unified_dlog
)

cc_test(
  NAME
    causal_conv1d_decode_wrapper_test
  SRCS
    causal_conv1d_decode_wrapper_test.cpp
  DEPS
    :tilelang_kernels
    torch
    GTest::gtest_main
    glog::glog
    unified_dlog
)

cc_test(
  NAME
    greedy_prefix_verify_wrapper_test
  SRCS
    greedy_prefix_verify_wrapper_test.cpp
  DEPS
    :tilelang_kernels
    torch
    GTest::gtest_main
    glog::glog
    unified_dlog
)
