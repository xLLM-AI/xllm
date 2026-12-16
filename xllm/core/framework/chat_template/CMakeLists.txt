include(cc_binary)
include(cc_library)

add_subdirectory(rust)

cc_library(
  NAME
    minijinja_renderer
  HDRS
    minijinja_renderer.h
  SRCS
    minijinja_renderer.cpp
  DEPS
    rust_chat_renderer
    nlohmann_json::nlohmann_json
    glog::glog
)

# Base class (independent of concrete implementations)
cc_library (
  NAME
    chat_template
  HDRS
    chat_template.h
  SRCS
    chat_template.cpp
  DEPS
    :common
    nlohmann_json::nlohmann_json
)

cc_library(
  NAME
    deepseek_v32_chat_template
  HDRS
    deepseek_v32_chat_template.h
  SRCS
    deepseek_v32_chat_template.cpp
  DEPS
    :chat_template
    nlohmann_json::nlohmann_json
    glog::glog
    absl::strings
)

cc_library(
  NAME kimi_k3_chat_template
  HDRS kimi_k3_chat_template.h
  SRCS kimi_k3_chat_template.cpp
  DEPS :chat_template :tokenizer nlohmann_json::nlohmann_json glog::glog
)

cc_library(
  NAME
    deepseek_v4_chat_template
  HDRS
    deepseek_v4_chat_template.h
    deepseek_v41_chat_template.h
  SRCS
    deepseek_v4_chat_template.cpp
    deepseek_v41_chat_template.cpp
  DEPS
    :chat_template
    nlohmann_json::nlohmann_json
    glog::glog
    absl::strings
)

cc_library(
  NAME
    rust_chat_template
  HDRS
    rust_chat_template.h
  SRCS
    rust_chat_template.cpp
  DEPS
    :chat_template
    :minijinja_renderer
    :tokenizer
)

cc_library(
  NAME
    glm53_chat_template
  HDRS
    glm53_chat_template.h
  SRCS
    glm53_chat_template.cpp
  DEPS
    :chat_template
)

# Factory (depends on all implementations)
cc_library (
  NAME
    chat_template_factory
  HDRS
    chat_template_factory.h
  SRCS
    chat_template_factory.cpp
    native_chat_template.cpp
  DEPS
    :chat_template
    :glm53_chat_template
    :rust_chat_template
    :deepseek_v32_chat_template
    :kimi_k3_chat_template
    :deepseek_v4_chat_template
    nlohmann_json::nlohmann_json
    glog::glog
)

# Request-path hop 2: the chat-template render LLMRequestFactory performs on
# Qwen2.5 Jinja and DeepSeek V3.2/V4 native templates. Compare Release builds.
cc_binary(
  NAME
    chat_template_benchmark
  SRCS
    chat_template_benchmark.cpp
  DEPS
    :rust_chat_template
    :deepseek_v32_chat_template
    :deepseek_v4_chat_template
    nlohmann_json::nlohmann_json
    benchmark::benchmark
    benchmark::benchmark_main
)
