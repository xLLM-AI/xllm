include(cc_test)

cc_test (
  CPU_ONLY
  NAME
    kimi_k3_chat_template_test
  SRCS
    kimi_k3_chat_template_test.cpp
  DEPS
    :kimi_k3_chat_template
    GTest::gtest_main
)

cc_test (
  CPU_ONLY
  NAME
    chat_template_test
  SRCS
    chat_template_test.cpp
  DEPS
    :chat_template_factory
    :glm53_chat_template
    :rust_chat_template
    :deepseek_v32_chat_template
    :deepseek_v4_chat_template
    GTest::gtest_main
)

cc_test(
  CPU_ONLY
  NAME
    jinja_chat_template_test
  SRCS
    jinja_chat_template_test.cpp
  DEPS
    :rust_chat_template
    GTest::gtest_main
)

cc_test (
  CPU_ONLY
  NAME
    deepseek_v32_chat_template_test
  SRCS
    deepseek_v32_chat_template_test.cpp
  DEPS
    :deepseek_v32_chat_template
    GTest::gtest_main
)

cc_test (
  CPU_ONLY
  NAME
    deepseek_v4_chat_template_test
  SRCS
    deepseek_v4_chat_template_test.cpp
  DEPS
    :deepseek_v4_chat_template
    GTest::gtest_main
)
