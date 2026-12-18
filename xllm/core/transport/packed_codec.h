/* Copyright 2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <torch/types.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace butil {
class IOBuf;
}

namespace xllm::packed {

inline constexpr uint64_t kTensorArenaAlignment = 16;
inline constexpr uint64_t kMinBorrowedTensorBytes = 64 * 1024;
inline constexpr uint32_t kPackedInputHeaderBytes = 40;

// Domain values are stable across the forward-input migrations.
enum class PackedInputDomain : uint8_t { LLM = 1, VLM = 2, DIT = 4 };

struct RawInputLayoutHeader final {
  uint64_t descriptor_bytes = 0;
  uint64_t tensor_arena_offset = 0;
  uint64_t tensor_arena_bytes = 0;
  PackedInputDomain domain = PackedInputDomain::LLM;
  uint16_t schema_version = 0;
};

inline uint64_t get_input_layout_size(const RawInputLayoutHeader& layout) {
  return layout.tensor_arena_offset + layout.tensor_arena_bytes;
}

struct RawInputSectionCursor final {
  char* ptr = nullptr;
  uint64_t size = 0;
  butil::IOBuf* attachment = nullptr;
  bool write_ok = true;
};

struct RawInputSerializeContext final {
  RawInputSectionCursor descriptor;
  RawInputSectionCursor tensor_arena;
};

bool read_input_layout(const char* payload,
                       uint64_t payload_size,
                       RawInputLayoutHeader& layout);
bool input_layout_fits(const RawInputLayoutHeader& layout, size_t segment_size);
inline constexpr uint64_t get_aligned_tensor_arena_bytes(uint64_t bytes) {
  return (bytes + kTensorArenaAlignment - 1) / kTensorArenaAlignment *
         kTensorArenaAlignment;
}

RawInputLayoutHeader make_input_layout(const RawInputSerializeContext& context,
                                       PackedInputDomain domain,
                                       uint16_t schema_version);
void write_input_layout(char*& buffer, const RawInputLayoutHeader& layout);

// A null cursor measures a section without copying data. The same serializer
// runs again with a destination after the transport has checked capacity.
template <typename T>
inline void write_data(char*& buffer, const T& data) {
  static_assert(std::is_trivially_copyable_v<T>);
  std::memcpy(buffer, &data, sizeof(data));
  buffer += sizeof(T);
}

template <typename T>
inline void write_data(RawInputSectionCursor& cursor, const T& data) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (cursor.ptr != nullptr) {
    std::memcpy(cursor.ptr, &data, sizeof(data));
    cursor.ptr += sizeof(T);
  }
  cursor.size += sizeof(T);
}

void write_bytes(RawInputSectionCursor& cursor,
                 const void* data,
                 uint64_t bytes);
void write_padding(RawInputSectionCursor& cursor, uint64_t bytes);
void write_string(RawInputSectionCursor& cursor, const std::string& str);
void write_string_vector(RawInputSectionCursor& cursor,
                         const std::vector<std::string>& values);
void write_tensor(RawInputSerializeContext& context,
                  const torch::Tensor& tensor);
void write_tensor(char*& buffer, const torch::Tensor& tensor);
bool valid_dense_output_tensor(const torch::Tensor& tensor);
size_t get_tensor_size(const torch::Tensor& tensor);
size_t get_vector_tensor_size(const std::vector<torch::Tensor>& tensors);
void write_vector_tensor(char*& buffer,
                         const std::vector<torch::Tensor>& tensors);

// Packed inputs store tensor data in an aligned arena. Outputs store it inline.
// Readers copy the data so tensors outlive RPC attachments and SHM segments.
class Reader final {
 public:
  Reader(const char* cursor, uint64_t remaining)
      : cursor_(cursor), remaining_(remaining) {}

  bool empty() const { return remaining_ == 0; }

  template <typename T>
  bool read(T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (sizeof(T) > remaining_) {
      return false;
    }
    std::memcpy(&value, cursor_, sizeof(T));
    advance(sizeof(T));
    return true;
  }

  bool read(bool& value) {
    uint8_t encoded = 0;
    if (!read(encoded) || encoded > 1) {
      return false;
    }
    value = encoded != 0;
    return true;
  }

  bool read_count(uint64_t& count, uint64_t minimum_record_bytes) {
    return read(count) && count <= remaining_ / minimum_record_bytes;
  }

  template <typename T>
  bool read_vector(std::vector<T>& values) {
    static_assert(std::is_trivially_copyable_v<T>);
    uint64_t count = 0;
    if (!read_count(count, sizeof(T))) {
      return false;
    }
    values.resize(count);
    const uint64_t bytes = count * sizeof(T);
    if (bytes > 0) {
      std::memcpy(values.data(), cursor_, bytes);
      advance(bytes);
    }
    return true;
  }

  bool read(std::string& value);
  bool read_tensor(torch::Tensor& tensor, Reader* arena = nullptr);
  bool read_tensors(std::vector<torch::Tensor>& tensors);

 private:
  void advance(uint64_t bytes) {
    cursor_ += bytes;
    remaining_ -= bytes;
  }

  const char* cursor_;
  uint64_t remaining_;
};

}  // namespace xllm::packed
