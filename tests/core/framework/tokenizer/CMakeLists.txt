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
