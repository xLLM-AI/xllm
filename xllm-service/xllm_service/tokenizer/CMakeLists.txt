include(cc_library)

# Use the engine's Rust bridge, while retaining the service's shared library.
list(PREPEND CMAKE_MODULE_PATH "${XLLM_ROOT}/cmake")
set(XLLM_TOKENIZERS_SHARED ON)
add_subdirectory("${XLLM_ROOT}/xllm/core/framework/tokenizer/tokenizers" tokenizers)

cc_library(
  NAME 
    tokenizer
  HDRS
    tokenizer_args.h
    tokenizer.h
    tokenizer_pool.h
    tokenizer_factory.h
    tiktoken_tokenizer.h
    sentencepiece_tokenizer.h
    fast_tokenizer.h
  SRCS
    tokenizer_args.cpp
    tokenizer_factory.cpp
    tokenizer_pool.cpp
    tiktoken_tokenizer.cpp
    sentencepiece_tokenizer.cpp
    fast_tokenizer.cpp
  DEPS
    :common
    SentencePiece::sentencepiece
    absl::flat_hash_map
    absl::strings
    glog::glog
    rust_tokenizers
    re2::re2
)
target_include_directories(tokenizer PUBLIC ${XLLM_ROOT}/xllm)

