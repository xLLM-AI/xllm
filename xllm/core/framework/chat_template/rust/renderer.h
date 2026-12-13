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

// Arguments are borrowed for the duration of each call. Release both prompt
// and error buffers with rust_chat_buffer_free, including empty strings.
RustChatRenderer* rust_chat_compile(const char* source,
                                    size_t len,
                                    RustChatBuffer* error);
bool rust_chat_render(const RustChatRenderer* renderer,
                      const RustChatField* fields,
                      size_t len,
                      RustChatBuffer* result);
void rust_chat_buffer_free(RustChatBuffer buffer);
void rust_chat_renderer_free(RustChatRenderer* renderer);
}
