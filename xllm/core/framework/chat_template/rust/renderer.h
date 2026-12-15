/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
struct RustChatRenderer;

struct RustChatString {
  const char* data;
  size_t len;
};

// Matches RustChatValue in rust/src/input.rs. A container is followed by all
// its descendants in field order. Indices stay valid as the vector grows.
enum class RustChatKind : uint32_t {
  Null,
  Bool,
  Signed,
  Unsigned,
  Float,
  String,
  Arguments,
  Array,
  Object,
  HistoryArguments,
};

struct RustChatValue {
  RustChatKind kind;
  union {
    bool boolean;
    int64_t signed_number;
    uint64_t unsigned_number;
    double number;
    RustChatString text;
    size_t descendants;
  };
};

struct RustChatField {
  RustChatString key;  // Empty for array elements.
  RustChatValue value;
};

struct RustChatBuffer {
  const char* data;
  size_t len;
};

// The writer and its context are borrowed synchronously. A failed render
// can leave a prefix in the destination. Discard it and free the error buffer.
struct RustChatWriter {
  void* context;
  bool (*append)(void* context, const char* data, size_t len) noexcept;
};

// Release error buffers from failed calls with rust_chat_buffer_free.
RustChatRenderer* rust_chat_compile(const char* source,
                                    size_t len,
                                    RustChatBuffer* error);
bool rust_chat_render_to(const RustChatRenderer* renderer,
                         const RustChatField* fields,
                         size_t len,
                         RustChatWriter writer,
                         RustChatBuffer* error);
void rust_chat_buffer_free(RustChatBuffer buffer);
void rust_chat_renderer_free(RustChatRenderer* renderer);

// Implemented by the C++ caller. Keep argument contents out of the log.
void rust_chat_warn_invalid_arguments(size_t len) noexcept;
}
