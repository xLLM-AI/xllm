include(cc_library)

set(XLLM_CHAT_TEMPLATE_DIR "${XLLM_ROOT}/xllm/core/framework/chat_template")
add_subdirectory("${XLLM_CHAT_TEMPLATE_DIR}/rust" rust)

cc_library(
  NAME
    minijinja_renderer
  HDRS
    ${XLLM_CHAT_TEMPLATE_DIR}/minijinja_renderer.h
  SRCS
    ${XLLM_CHAT_TEMPLATE_DIR}/minijinja_renderer.cpp
  INCLUDES
    ${XLLM_ROOT}/xllm
  DEPS
    rust_chat_renderer
    nlohmann_json::nlohmann_json
    glog::glog
)

cc_library (
  NAME
    chat_template
  HDRS
    chat_template.h
    jinja_chat_template.h
  SRCS
    jinja_chat_template.cpp
  DEPS
    :minja
    :minijinja_renderer
    :tokenizer
    nlohmann_json::nlohmann_json
    glog::glog
)

cc_library (
  NAME
    model_type
  HDRS
    model_type.h
  SRCS
    model_type.cpp
  DEPS
    :common
    glog::glog
    nlohmann_json::nlohmann_json
)

cc_library (
  NAME
    message_projection
  HDRS
    message_projection.h
    mm_content_text.h
  SRCS
    message_projection.cpp
    mm_content_text.cpp
  INCLUDES
    ${XLLM_ROOT}
    ${XLLM_ROOT}/xllm
    ${XLLM_ROOT}/xllm/core
  DEPS
    :chat_template
    glog::glog
    nlohmann_json::nlohmann_json
    proto_xllm
)
target_link_libraries(message_projection PUBLIC brpc-static leveldb::leveldb ZLIB::ZLIB protobuf::libprotobuf OpenSSL::SSL OpenSSL::Crypto)

# Torch is header-only here: xllm::Message pulls in <torch/torch.h>, but the V4
# template uses no torch symbols, so we add include paths without linking libtorch.
set(TORCH_HEADER_INCLUDE_DIRS "" CACHE STRING "Torch header include dirs")
if(NOT TORCH_HEADER_INCLUDE_DIRS)
  execute_process(
    COMMAND python -c "import torch,os;p=os.path.dirname(torch.__file__);print(os.path.join(p,'include'));print(os.path.join(p,'include','torch','csrc','api','include'))"
    OUTPUT_VARIABLE _torch_include_out
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _torch_include_res)
  if(NOT _torch_include_res EQUAL 0)
    message(FATAL_ERROR "Failed to locate torch include dirs for DeepSeek V4 cpp chat template")
  endif()
  string(REPLACE "\n" ";" TORCH_HEADER_INCLUDE_DIRS "${_torch_include_out}")
endif()

cc_library (
  NAME
    deepseek_v4_cpp_chat_template
  HDRS
    deepseek_v4_cpp_chat_template.h
  SRCS
    deepseek_v4_cpp_chat_template.cpp
    ${XLLM_CHAT_TEMPLATE_DIR}/chat_template.cpp
    ${XLLM_CHAT_TEMPLATE_DIR}/deepseek_v4_cpp_template.cpp
  INCLUDES
    ${XLLM_ROOT}
    ${XLLM_ROOT}/xllm
    ${XLLM_ROOT}/xllm/core
  DEPS
    :chat_template
    :message_projection
    glog::glog
    nlohmann_json::nlohmann_json
    proto_xllm
)
target_compile_features(deepseek_v4_cpp_chat_template PRIVATE cxx_std_20)
target_link_libraries(deepseek_v4_cpp_chat_template PUBLIC brpc-static leveldb::leveldb ZLIB::ZLIB protobuf::libprotobuf OpenSSL::SSL OpenSSL::Crypto)

# Torch ships its own protobuf 3.13 headers. Adding torch via a plain -I would
# let them shadow vcpkg's protobuf 3.21 headers that the generated .pb.h files
# require, breaking the build. Add torch dirs with -idirafter so they sit at the
# very end of the search path: <google/protobuf/...> resolves to vcpkg's copy,
# while torch-only headers (<torch/torch.h>) still resolve as a fallback. The
# "SHELL:" prefix keeps each "-idirafter <dir>" pair intact and stops CMake from
# de-duplicating the repeated -idirafter flag.
set(_torch_idirafter_opts "")
foreach(_torch_dir IN LISTS TORCH_HEADER_INCLUDE_DIRS)
  list(APPEND _torch_idirafter_opts "SHELL:-idirafter ${_torch_dir}")
endforeach()
target_compile_options(deepseek_v4_cpp_chat_template PRIVATE ${_torch_idirafter_opts})
