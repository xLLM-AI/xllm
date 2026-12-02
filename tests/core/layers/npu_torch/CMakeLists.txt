include(cc_test)

cc_test(
  NAME
    qwen3_5_shared_state_test
  SRCS
    qwen3_5_shared_state_test.cpp
  DEPS
    :npu_torch_layers
    :kv_cache
    :static_kv_tensor_allocator
    :state_dict
    GTest::gtest_main
)
target_link_libraries(qwen3_5_shared_state_test PRIVATE
                      ascendcl hccl c_sec nnopbase atb)
target_link_options(qwen3_5_shared_state_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")

cc_test(
  NAME
    qwen3_5_gated_delta_net_indices_test
  CPU_ONLY
  SRCS
    qwen3_5_gated_delta_net_indices_test.cpp
  DEPS
    :npu_torch_layers
    glog::glog
    torch
    GTest::gtest_main
)

target_link_libraries(qwen3_5_gated_delta_net_indices_test
                      PRIVATE
                      ascendcl
                      hccl
                      c_sec
                      nnopbase
                      atb)

target_link_options(qwen3_5_gated_delta_net_indices_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")

get_property(_qwen3_5_gdn_tests DIRECTORY PROPERTY TESTS)
list(FILTER _qwen3_5_gdn_tests
     INCLUDE REGEX "^Qwen3_5GatedDeltaNetIndices")
set_tests_properties(${_qwen3_5_gdn_tests} PROPERTIES RUN_SERIAL TRUE)


cc_test(
  NAME
    deepseek_v4_eplb_load_utils_test
  CPU_ONLY
  SRCS
    deepseek_v4_eplb_load_utils_test.cpp
  DEPS
    glog::glog
    torch
    GTest::gtest_main
)

cc_test(
  NAME
    npu_deepseek_v4_indexer_test
  SRCS
    deepseek_v4_indexer_tests.cpp
  DEPS
    :npu_torch_layers
    :state_dict
    :xllm_ops
    glog::glog
    torch
    GTest::gtest_main
)

target_link_libraries(npu_deepseek_v4_indexer_test
                      PRIVATE
                      ascendcl
                      hccl
                      c_sec
                      nnopbase
                      atb)

target_link_options(npu_deepseek_v4_indexer_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")

cc_test(
  NAME
    deepseek_v4_eplb_test
  CPU_ONLY
  SRCS
    deepseek_v4_eplb_test.cpp
  DEPS
    :npu_torch_layers
    glog::glog
    torch
    GTest::gtest_main
)

target_link_libraries(deepseek_v4_eplb_test
                      PRIVATE
                      ascendcl
                      hccl
                      c_sec
                      nnopbase
                      atb)

target_link_options(deepseek_v4_eplb_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")

cc_test(
  NAME
    npu_linear_w8a8_dynamic_test
  SRCS
    linear_w8a8_dynamic_tests.cpp
    tests_utils.cpp
  DEPS
    :npu_torch_layers
    :common_layers
    :parallel_state
    :model
    :state_dict
    :xllm_ops
    glog::glog
    torch
    GTest::gtest_main
)

target_link_libraries(npu_linear_w8a8_dynamic_test
                      PRIVATE
                      ascendcl
                      hccl
                      c_sec
                      nnopbase
                      atb)

target_link_options(npu_linear_w8a8_dynamic_test PRIVATE
  "-Wl,--whole-archive"
  "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
  "-Wl,--no-whole-archive")

cc_test(
  NAME
    npu_dcp_attention_test
  SRCS
    dcp_attention_test.cpp
  DEPS
    :npu_torch_layers
    GTest::gtest_main
)

cc_library(
  NAME
    deepseek_v4_rotary_embedding_lib
  HDRS
    ${PROJECT_SOURCE_DIR}/xllm/core/layers/common/deepseek_v4_rotary_embedding.h
    ${PROJECT_SOURCE_DIR}/xllm/core/layers/common/rotary_embedding_util.h
  SRCS
    ${PROJECT_SOURCE_DIR}/xllm/core/layers/common/deepseek_v4_rotary_embedding.cpp
    ${PROJECT_SOURCE_DIR}/xllm/core/layers/common/rotary_embedding_util.cpp
  INCLUDES
    ${PROJECT_SOURCE_DIR}/xllm
  DEPS
    :platform
    glog::glog
    torch
)

cc_test(
  NAME
    deepseek_v4_rotary_embedding_test
  CPU_ONLY
  SRCS
    deepseek_v4_rotary_embedding_tests.cpp
  DEPS
    :deepseek_v4_rotary_embedding_lib
    torch
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME
    dflash2_grouped_conv_test
  CPU_ONLY
  SRCS
    dflash2_grouped_conv_tests.cpp
  DEPS
    :common_layers
    torch
    glog::glog
    GTest::gtest_main
)
