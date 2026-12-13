include(cc_test)

cc_test(
  CPU_ONLY
  NAME
    fast_tokenizer_test
  SRCS
    fast_tokenizer_test.cpp
  DEPS
    :rust_chat_template
    :tokenizer
    glog::glog
    GTest::gtest_main
)

cc_test(
  CPU_ONLY
  NAME
    rwkv_tokenizer_test
  SRCS
    rwkv_tokenizer_test.cpp
  DEPS
    :tokenizer
    glog::glog
    GTest::gtest_main
)
