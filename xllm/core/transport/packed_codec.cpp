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

#include "core/transport/packed_codec.h"

#include <butil/iobuf.h>
#include <glog/logging.h>

#include <limits>

#include "core/util/tensor_helper.h"

namespace xllm::packed {
namespace {

constexpr uint64_t kPackedInputMagic = 0x584c4c4d494e5032;
constexpr uint16_t kPackedInputSchemaVersion = 17;

size_t get_tensor_size(const torch::Tensor& tensor) {
  uint64_t size = sizeof(uint64_t);  // ndim
  if (!tensor.defined()) {
    return size;
  }
  size += sizeof(uint64_t) * tensor.dim();         // shape
  size += sizeof(int8_t);                          // dtype
  size += sizeof(uint64_t);                        // databytes
  size += tensor.numel() * tensor.element_size();  // data
  return size;
}

template <typename Cursor>
uint64_t write_tensor_metadata(Cursor& cursor, const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    write_data(cursor, uint64_t{0});
    return 0;
  }
  write_data(cursor, static_cast<uint64_t>(tensor.dim()));
  for (int64_t dimension : tensor.sizes()) {
    write_data(cursor, static_cast<uint64_t>(dimension));
  }
  write_data(cursor, static_cast<int8_t>(tensor.scalar_type()));
  const uint64_t bytes = tensor.numel() * tensor.element_size();
  write_data(cursor, bytes);
  return bytes;
}

bool supported_dtype(torch::ScalarType dtype) {
  return torch::isIntegralType(dtype, /*includeBool=*/true) ||
         torch::isFloatingType(dtype) || torch::isComplexType(dtype);
}

}  // namespace

RawInputLayoutHeader make_input_layout(const RawInputSerializeContext& context,
                                       PackedInputDomain domain) {
  return {context.descriptor.size,
          get_aligned_tensor_arena_bytes(kPackedInputHeaderBytes +
                                         context.descriptor.size),
          context.tensor_arena.size,
          domain};
}

// Each domain has its own descriptor. Reject incompatible peers before
// allocating pinned or device buffers.
bool read_input_layout(const char* payload,
                       uint64_t payload_size,
                       RawInputLayoutHeader& layout) {
  if (payload_size < kPackedInputHeaderBytes ||
      payload_size >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  Reader reader(payload, kPackedInputHeaderBytes);
  uint64_t magic = 0;
  uint16_t version = 0;
  uint8_t flags = 0;
  uint32_t header_bytes = 0;
  if (!reader.read(magic) || magic != kPackedInputMagic ||
      !reader.read(version) || version != kPackedInputSchemaVersion ||
      !reader.read(layout.domain) ||
      (layout.domain != PackedInputDomain::LLM &&
       layout.domain != PackedInputDomain::VLM &&
       layout.domain != PackedInputDomain::DIT) ||
      !reader.read(flags) || flags != 0 || !reader.read(header_bytes) ||
      header_bytes != kPackedInputHeaderBytes ||
      !reader.read(layout.descriptor_bytes) ||
      !reader.read(layout.tensor_arena_offset) ||
      !reader.read(layout.tensor_arena_bytes)) {
    return false;
  }
  if (layout.tensor_arena_offset < kPackedInputHeaderBytes ||
      layout.tensor_arena_offset > payload_size ||
      layout.descriptor_bytes >
          layout.tensor_arena_offset - kPackedInputHeaderBytes ||
      layout.tensor_arena_bytes != payload_size - layout.tensor_arena_offset ||
      layout.tensor_arena_offset % kTensorArenaAlignment != 0) {
    return false;
  }
  return true;
}

bool input_layout_fits(const RawInputLayoutHeader& layout,
                       size_t segment_size) {
  constexpr uint64_t kOverhead = sizeof(uint64_t);
  return segment_size >= kOverhead &&
         layout.tensor_arena_offset <= segment_size - kOverhead &&
         layout.tensor_arena_bytes <=
             segment_size - kOverhead - layout.tensor_arena_offset;
}

void write_input_layout(char*& buffer, const RawInputLayoutHeader& layout) {
  write_data(buffer, kPackedInputMagic);
  write_data(buffer, kPackedInputSchemaVersion);
  write_data(buffer, static_cast<uint8_t>(layout.domain));
  write_data(buffer, static_cast<uint8_t>(0));
  write_data(buffer, kPackedInputHeaderBytes);
  write_data(buffer, layout.descriptor_bytes);
  write_data(buffer, layout.tensor_arena_offset);
  write_data(buffer, layout.tensor_arena_bytes);
  const uint64_t padding_bytes = layout.tensor_arena_offset -
                                 kPackedInputHeaderBytes -
                                 layout.descriptor_bytes;
  std::memset(buffer + layout.descriptor_bytes, 0, padding_bytes);
}

size_t get_vector_tensor_size(const std::vector<torch::Tensor>& tensor_vec) {
  size_t size = sizeof(int32_t);  // vector size
  for (const auto& tensor : tensor_vec) {
    size += get_tensor_size(tensor);
  }
  return size;
}

void write_bytes(RawInputSectionCursor& cursor,
                 const void* data,
                 uint64_t bytes) {
  if (bytes == 0) {
    return;
  }
  if (cursor.attachment != nullptr) {
    cursor.write_ok &= cursor.attachment->append(data, bytes) == 0;
  } else if (cursor.ptr != nullptr) {
    std::memcpy(cursor.ptr, data, bytes);
    cursor.ptr += bytes;
  }
  cursor.size += bytes;
}

void write_padding(RawInputSectionCursor& cursor, uint64_t bytes) {
  if (bytes == 0) {
    return;
  }
  if (cursor.attachment != nullptr) {
    static constexpr char kPadding[kTensorArenaAlignment] = {};
    CHECK_LT(bytes, sizeof(kPadding));
    cursor.write_ok &= cursor.attachment->append(kPadding, bytes) == 0;
  } else if (cursor.ptr != nullptr) {
    std::memset(cursor.ptr, 0, bytes);
    cursor.ptr += bytes;
  }
  cursor.size += bytes;
}

void write_string(RawInputSectionCursor& cursor, const std::string& str) {
  const uint64_t len = str.size();
  write_data(cursor, len);
  if (len > 0) {
    write_bytes(cursor, str.data(), len);
  }
}

void write_string_vector(RawInputSectionCursor& cursor,
                         const std::vector<std::string>& vec) {
  const uint64_t size = vec.size();
  write_data(cursor, size);
  for (const auto& str : vec) {
    write_string(cursor, str);
  }
}

void write_tensor(char*& buffer, const torch::Tensor& tensor) {
  const uint64_t bytes = write_tensor_metadata(buffer, tensor);
  if (bytes > 0) {
    const torch::Tensor contiguous = to_cpu_contiguous(tensor);
    std::memcpy(buffer, contiguous.const_data_ptr(), bytes);
    buffer += bytes;
  }
}

void write_tensor(RawInputSerializeContext& context,
                  const torch::Tensor& tensor) {
  const uint64_t tensor_data_bytes =
      write_tensor_metadata(context.descriptor, tensor);
  if (tensor_data_bytes == 0) {
    return;
  }

  if (context.tensor_arena.attachment != nullptr) {
    torch::Tensor owner = to_cpu_contiguous(tensor);
    // Keep small tensors packed into IOBuf blocks instead of adding an
    // external block and a retained Tensor handle for every scalar field.
    if (tensor_data_bytes >= kMinBorrowedTensorBytes) {
      context.tensor_arena.write_ok &=
          context.tensor_arena.attachment->append_user_data(
              owner.data_ptr(), tensor_data_bytes, [owner](void*) {}) == 0;
      context.tensor_arena.size += tensor_data_bytes;
    } else {
      write_bytes(
          context.tensor_arena, owner.const_data_ptr(), tensor_data_bytes);
    }
  } else if (context.tensor_arena.ptr != nullptr) {
    if (tensor.device().is_cpu() && tensor.is_contiguous()) {
      write_bytes(
          context.tensor_arena, tensor.const_data_ptr(), tensor_data_bytes);
    } else {
      const torch::Tensor contiguous_tensor = to_cpu_contiguous(tensor);
      write_bytes(context.tensor_arena,
                  contiguous_tensor.const_data_ptr(),
                  tensor_data_bytes);
    }
  } else {
    context.tensor_arena.size += tensor_data_bytes;
  }

  const uint64_t aligned_bytes =
      get_aligned_tensor_arena_bytes(tensor_data_bytes);
  write_padding(context.tensor_arena, aligned_bytes - tensor_data_bytes);
}

void write_vector_tensor(char*& buffer,
                         const std::vector<torch::Tensor>& tensor_vec) {
  const int32_t tensor_num = static_cast<int32_t>(tensor_vec.size());
  write_data(buffer, tensor_num);
  for (const auto& tensor : tensor_vec) {
    write_tensor(buffer, tensor);
  }
}

bool valid_dense_output_tensor(const torch::Tensor& tensor) {
  if (!tensor.defined() || !tensor.device().is_cpu() ||
      !tensor.is_contiguous() || tensor.dim() == 0 || tensor.dim() > 64) {
    return false;
  }
  return supported_dtype(tensor.scalar_type());
}

bool Reader::read(std::string& value) {
  uint64_t bytes = 0;
  if (!read(bytes) || bytes > remaining_) {
    return false;
  }
  value.assign(cursor_, bytes);
  advance(bytes);
  return true;
}

bool Reader::read_tensor(torch::Tensor& tensor, Reader* arena) {
  uint64_t rank = 0;
  if (!read_count(rank, sizeof(int64_t)) || rank > 64) {
    return false;
  }
  if (rank == 0) {
    tensor = torch::Tensor();
    return true;
  }
  std::vector<int64_t> shape(rank);
  uint64_t elements = 1;
  for (int64_t& dimension : shape) {
    if (!read(dimension) || dimension < 0 ||
        (elements != 0 && static_cast<uint64_t>(dimension) >
                              std::numeric_limits<int64_t>::max() / elements)) {
      return false;
    }
    elements *= static_cast<uint64_t>(dimension);
  }
  int8_t encoded_dtype = 0;
  uint64_t bytes = 0;
  if (!read(encoded_dtype) || encoded_dtype < 0 ||
      encoded_dtype >= static_cast<int8_t>(torch::ScalarType::Undefined) ||
      !read(bytes)) {
    return false;
  }
  const torch::ScalarType dtype = static_cast<torch::ScalarType>(encoded_dtype);
  if (!supported_dtype(dtype)) {
    return false;
  }
  const uint64_t element_bytes = torch::elementSize(dtype);
  if (elements > std::numeric_limits<uint64_t>::max() / element_bytes ||
      bytes != elements * element_bytes) {
    return false;
  }
  Reader& storage = arena ? *arena : *this;
  if (bytes > storage.remaining_) {
    return false;
  }
  const uint64_t consumed =
      arena ? get_aligned_tensor_arena_bytes(bytes) : bytes;
  if (consumed > storage.remaining_) {
    return false;
  }
  tensor = torch::empty(
      shape, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
  if (bytes > 0) {
    std::memcpy(tensor.data_ptr(), storage.cursor_, bytes);
    storage.advance(consumed);
  }
  return true;
}

bool Reader::read_tensors(std::vector<torch::Tensor>& tensors) {
  int32_t count = 0;
  if (!read(count) || count < 0 ||
      static_cast<uint64_t>(count) > remaining_ / sizeof(uint64_t)) {
    return false;
  }
  tensors.resize(count);
  for (torch::Tensor& tensor : tensors) {
    if (!read_tensor(tensor) || !tensor.defined()) {
      return false;
    }
  }
  return true;
}

}  // namespace xllm::packed
