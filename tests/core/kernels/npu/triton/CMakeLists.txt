# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

include(cc_test)

set(BINARY_DIR "${TRITON_BIN_PATH}")

cc_test(
  NAME
    l2norm_test
  SRCS
    triton_l2norm_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    rope_inplace_test
  SRCS
    triton_rope_inplace_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    fused_gdn_gating_test
  SRCS
    triton_fused_gdn_gating_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    fused_recurrent_gated_delta_rule_test
  SRCS
    triton_recurrent_gated_delta_rule_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    chunk_gated_delta_rule_test
  SRCS
    triton_chunk_gated_delta_rule_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    layer_norm_fwd_test
  SRCS
    triton_layernorm_fwd_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    causal_conv1d_update_test
  SRCS
    triton_causal_conv1d_update_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    causal_conv1d_update_v2_test
  SRCS
    triton_causal_conv1d_update_v2_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    fused_qkvzba_split_reshape_test
  SRCS
    triton_fused_qkvzba_split_reshape_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

cc_test(
  NAME
    split_rmsnorm_rope_test
  SRCS
    triton_split_rmsnorm_rope_test.cpp
  DEPS
    GTest::gtest
    GTest::gtest_main
    triton_adapter
    torch
    torch_npu
)

target_compile_definitions(fused_recurrent_gated_delta_rule_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(l2norm_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(chunk_gated_delta_rule_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)


target_compile_definitions(fused_gdn_gating_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(layer_norm_fwd_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(causal_conv1d_update_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(causal_conv1d_update_v2_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(rope_inplace_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(fused_qkvzba_split_reshape_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)

target_compile_definitions(split_rmsnorm_rope_test PRIVATE
  TEST_BINARY_DIR="${BINARY_DIR}"
)
