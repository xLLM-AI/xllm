include(cargo_library)

if(XLLM_TOKENIZERS_SHARED)
  set(tokenizer_library_type SHARED)
endif()

cargo_library(
  NAME rust_tokenizers
  ${tokenizer_library_type}
  # Bundle PCRE2 even on hosts with a system libpcre2-8.
  ENV PCRE2_SYS_STATIC=1
  HDRS tokenizers.h
)

if(XLLM_TOKENIZERS_SHARED)
  set_target_properties(rust_tokenizers PROPERTIES IMPORTED_NO_SONAME TRUE)
  target_include_directories(rust_tokenizers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
