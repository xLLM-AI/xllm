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

#include "xllm-omni/core/transport/dit_packed_codec.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "xllm/core/transport/packed_codec.h"
#include "xllm/proto/model_execution.pb.h"

namespace xllm_omni {
namespace {

using xllm::packed::PackedInputDomain;
using xllm::packed::RawInputLayoutHeader;
using xllm::packed::RawInputSectionCursor;
using xllm::packed::RawInputSerializeContext;
using xllm::packed::write_data;

constexpr uint16_t kDiTInputSchemaVersion = 31;
// A valid DiT RAW_OUTPUT always starts with zero token rows, including an
// empty acknowledgement from a non-driver rank.
constexpr uint64_t kDiTOutputError = std::numeric_limits<uint64_t>::max();

enum class RawTensorParameterType : uint8_t {
  BOOL = 0,
  INT64 = 1,
  STRING = 2,
  DOUBLE = 3,
  UINT64 = 4,
  INT64_VECTOR = 5,
};

template <typename ValueType>
constexpr RawTensorParameterType raw_tensor_parameter_type() {
  if constexpr (std::is_same_v<ValueType, bool>) {
    return RawTensorParameterType::BOOL;
  } else if constexpr (std::is_same_v<ValueType, int64_t>) {
    return RawTensorParameterType::INT64;
  } else if constexpr (std::is_same_v<ValueType, std::string>) {
    return RawTensorParameterType::STRING;
  } else if constexpr (std::is_same_v<ValueType, double>) {
    return RawTensorParameterType::DOUBLE;
  } else if constexpr (std::is_same_v<ValueType, uint64_t>) {
    return RawTensorParameterType::UINT64;
  } else {
    static_assert(std::is_same_v<ValueType, std::vector<int64_t>>,
                  "unsupported tensor parameter type");
    return RawTensorParameterType::INT64_VECTOR;
  }
}

// Preserve the v31 field order for both directions of the packed protocol.
template <typename Params>
auto generation_fields(Params& params) {
  return std::tie(params.width,
                  params.height,
                  params.num_inference_steps,
                  params.true_cfg_scale,
                  params.guidance_scale,
                  params.num_images_per_prompt,
                  params.seed,
                  params.max_sequence_length,
                  params.strength,
                  params.num_frames,
                  params.video_fps,
                  params.guidance_scale_2,
                  params.seconds,
                  params.boundary_ratio,
                  params.flow_shift,
                  params.num_videos_per_prompt,
                  params.seed_is_set,
                  params.audio_sampling_rate,
                  params.enable_cache_dit,
                  params.cache_dit_params.fn_compute_blocks,
                  params.cache_dit_params.bn_compute_blocks,
                  params.cache_dit_params.max_warmup_steps,
                  params.cache_dit_params.residual_diff_threshold,
                  params.cache_dit_params.max_continuous_cached_steps,
                  params.cache_dit_params.enable_taylorseer,
                  params.cache_dit_params.taylorseer_order,
                  params.cache_dit_params.static_step_mask,
                  params.use_exact_duration,
                  params.control_id);
}

template <typename T>
void write_value(RawInputSectionCursor& cursor, const T& value) {
  if constexpr (std::is_same_v<T, std::string>) {
    write_string(cursor, value);
  } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
    write_data(cursor, static_cast<uint64_t>(value.size()));
    write_bytes(cursor, value.data(), value.size() * sizeof(int64_t));
  } else {
    write_data(cursor, value);
  }
}

template <typename Source>
void write_sources(RawInputSerializeContext& context,
                   const std::vector<Source>& sources) {
  auto& descriptor = context.descriptor;
  write_data(descriptor, static_cast<uint64_t>(sources.size()));
  for (const auto& source : sources) {
    write_string(descriptor, source.name);
    if constexpr (std::is_same_v<Source, MediaNamedTensor>) {
      write_string(descriptor, source.modality);
    }
    write_tensor(context, source.tensor);
    write_data(descriptor, static_cast<uint64_t>(source.parameters.size()));
    for (const auto& [key, value] : source.parameters) {
      write_string(descriptor, key);
      std::visit(
          [&descriptor](const auto& item) {
            using T = std::decay_t<decltype(item)>;
            write_data(descriptor, raw_tensor_parameter_type<T>());
            write_value(descriptor, item);
          },
          value);
    }
  }
}

void write_dit_forward_input(RawInputSerializeContext& context,
                             const DiTForwardInput& input) {
  const auto& params = input.model_params;
  auto& descriptor = context.descriptor;
  write_data(descriptor, params.batch_size);
  write_data(descriptor, params.stage);
  write_string_vector(descriptor, params.conditioning_request_ids);
  write_string_vector(descriptor, params.prompts);
  write_string_vector(descriptor, params.prompts_2);
  write_string_vector(descriptor, params.negative_prompts);
  write_string_vector(descriptor, params.negative_prompts_2);
  write_sources(context, params.media_sources.entries());
  write_sources(context, params.tensor_sources.entries());
  std::apply(
      [&descriptor](const auto&... values) {
        (write_value(descriptor, values), ...);
      },
      generation_fields(params.generation_params));
}

bool read_parameter(xllm::packed::Reader& reader,
                    xllm::TensorParameterValue& value) {
  RawTensorParameterType type;
  if (!reader.read(type)) {
    return false;
  }
  switch (type) {
    case RawTensorParameterType::BOOL:
      return reader.read(value.emplace<bool>());
    case RawTensorParameterType::INT64:
      return reader.read(value.emplace<int64_t>());
    case RawTensorParameterType::STRING:
      return reader.read(value.emplace<std::string>());
    case RawTensorParameterType::DOUBLE:
      return reader.read(value.emplace<double>());
    case RawTensorParameterType::UINT64:
      return reader.read(value.emplace<uint64_t>());
    case RawTensorParameterType::INT64_VECTOR:
      return reader.read_vector(value.emplace<std::vector<int64_t>>());
  }
  return false;
}

bool read_parameters(xllm::packed::Reader& reader,
                     xllm::TensorParameters& parameters) {
  uint64_t count = 0;
  if (!reader.read_count(count,
                         sizeof(uint64_t) + sizeof(RawTensorParameterType))) {
    return false;
  }
  parameters.reserve(count);
  for (uint64_t index = 0; index < count; ++index) {
    std::string name;
    xllm::TensorParameterValue value;
    if (!reader.read(name) || !read_parameter(reader, value)) {
      return false;
    }
    parameters.emplace(std::move(name), std::move(value));
  }
  return true;
}

template <typename Source>
bool read_sources(xllm::packed::Reader& descriptor,
                  xllm::packed::Reader& arena,
                  std::vector<Source>& sources) {
  uint64_t count = 0;
  // Even an empty source has a name length, a rank and a parameter count.
  if (!descriptor.read_count(count, 3 * sizeof(uint64_t))) {
    return false;
  }
  sources.resize(count);
  for (auto& source : sources) {
    if (!descriptor.read(source.name)) {
      return false;
    }
    if constexpr (std::is_same_v<Source, MediaNamedTensor>) {
      if (!descriptor.read(source.modality)) {
        return false;
      }
    }
    if (!descriptor.read_tensor(source.tensor, &arena) ||
        !read_parameters(descriptor, source.parameters)) {
      return false;
    }
  }
  return true;
}

bool read_prompts(xllm::packed::Reader& reader,
                  std::vector<std::string>& prompts) {
  uint64_t count = 0;
  if (!reader.read_count(count, sizeof(uint64_t))) {
    return false;
  }
  prompts.resize(count);
  for (auto& prompt : prompts) {
    if (!reader.read(prompt)) {
      return false;
    }
  }
  return true;
}

bool deserialize_dit_input_payload(const char* payload,
                                   uint64_t payload_size,
                                   DiTForwardInput& input) {
  RawInputLayoutHeader layout;
  if (!read_input_layout(payload, payload_size, layout) ||
      layout.domain != PackedInputDomain::DIT ||
      layout.schema_version != kDiTInputSchemaVersion) {
    return false;
  }

  xllm::packed::Reader descriptor(
      payload + xllm::packed::kPackedInputHeaderBytes, layout.descriptor_bytes);
  xllm::packed::Reader arena(payload + layout.tensor_arena_offset,
                             layout.tensor_arena_bytes);
  DiTForwardInput decoded;
  auto& params = decoded.model_params;
  if (!descriptor.read(params.batch_size) || params.batch_size < 0 ||
      !descriptor.read(params.stage) ||
      params.stage > DiTModelParams::Stage::RELEASE ||
      !read_prompts(descriptor, params.conditioning_request_ids) ||
      !read_prompts(descriptor, params.prompts) ||
      !read_prompts(descriptor, params.prompts_2) ||
      !read_prompts(descriptor, params.negative_prompts) ||
      !read_prompts(descriptor, params.negative_prompts_2) ||
      !read_sources(descriptor, arena, params.media_sources.entries()) ||
      !read_sources(descriptor, arena, params.tensor_sources.entries())) {
    return false;
  }
  const bool valid = std::apply(
      [&descriptor](auto&... values) {
        return (descriptor.read(values) && ...);
      },
      generation_fields(params.generation_params));
  if (!valid || !descriptor.empty() || !arena.empty()) {
    return false;
  }
  input = std::move(decoded);
  return true;
}

RawInputLayoutHeader calculate_dit_input_layout(const DiTForwardInput& input) {
  RawInputSerializeContext context;
  write_dit_forward_input(context, input);
  return make_input_layout(
      context, PackedInputDomain::DIT, kDiTInputSchemaVersion);
}

void serialize_dit_input(const DiTForwardInput& input,
                         const RawInputLayoutHeader& layout,
                         char* buffer) {
  char* arena = buffer + layout.tensor_arena_offset;
  write_input_layout(buffer, layout);
  RawInputSerializeContext context{{buffer}, {arena}};
  write_dit_forward_input(context, input);
  CHECK_EQ(context.descriptor.size, layout.descriptor_bytes);
  CHECK_EQ(context.tensor_arena.size, layout.tensor_arena_bytes);
}

}  // namespace

bool DiTForwardInput::to_packed_proto(
    xllm::proto::PackedForwardInput* packed_forward_input) const {
  CHECK(packed_forward_input != nullptr);
  const RawInputLayoutHeader layout = calculate_dit_input_layout(*this);
  std::string payload(get_input_layout_size(layout), '\0');
  serialize_dit_input(*this, layout, payload.data());
  packed_forward_input->mutable_payload()->swap(payload);
  packed_forward_input->clear_sample_count();
  return true;
}

bool DiTForwardInput::from_packed_proto(
    const xllm::proto::PackedForwardInput& packed_forward_input) {
  const std::string& payload = packed_forward_input.payload();
  return deserialize_dit_input_payload(payload.data(), payload.size(), *this);
}

bool DiTPackedForwardCodec::can_write_input(const DiTForwardInput& input,
                                            size_t segment_size) {
  return input_layout_fits(calculate_dit_input_layout(input), segment_size);
}

bool DiTPackedForwardCodec::input_write(const DiTForwardInput& input) {
  const RawInputLayoutHeader layout = calculate_dit_input_layout(input);
  const uint64_t payload_size = get_input_layout_size(layout);
  if (!input_layout_fits(layout, static_cast<size_t>(size()))) {
    LOG(ERROR) << "DiT input exceeds shared memory segment size";
    return false;
  }
  char* cursor = static_cast<char*>(base_address());
  write_data(cursor, payload_size);
  serialize_dit_input(input, layout, cursor);
  return true;
}

bool DiTPackedForwardCodec::input_read(DiTForwardInput& input) {
  constexpr int64_t kPrefixSize = sizeof(uint64_t);
  if (size() < kPrefixSize) {
    return false;
  }
  const char* cursor = static_cast<const char*>(base_address());
  uint64_t payload_size = 0;
  std::memcpy(&payload_size, cursor, sizeof(payload_size));
  cursor += kPrefixSize;
  if (payload_size > static_cast<uint64_t>(size() - kPrefixSize)) {
    return false;
  }
  return deserialize_dit_input_payload(cursor, payload_size, input);
}

bool DiTPackedForwardCodec::dit_output_write(const DiTForwardOutput& output) {
  if (!std::all_of(output.tensors.begin(),
                   output.tensors.end(),
                   xllm::packed::valid_dense_output_tensor) ||
      !std::all_of(output.audio_tensors.begin(),
                   output.audio_tensors.end(),
                   xllm::packed::valid_dense_output_tensor)) {
    LOG(ERROR) << "Invalid DiT shared-memory output tensor";
    return false;
  }
  const bool has_output =
      !output.tensors.empty() || !output.audio_tensors.empty();
  // Preserve the existing RAW_OUTPUT framing while writing only DiT data.
  uint64_t payload_bytes =
      3 * sizeof(uint64_t) + sizeof(int64_t) + sizeof(bool);
  if (has_output) {
    payload_bytes += xllm::packed::get_vector_tensor_size(output.tensors) +
                     xllm::packed::get_vector_tensor_size(output.audio_tensors);
  }
  if (payload_bytes > static_cast<uint64_t>(size())) {
    LOG(ERROR) << "DiT shared-memory output size exceeds segment capacity";
    return false;
  }
  char* cursor = static_cast<char*>(base_address());
  const char* payload_begin = cursor;
  write_data(cursor, uint64_t{0});  // token rows
  write_data(cursor, uint64_t{0});  // JSON errors
  write_data(cursor, uint64_t{0});  // expert loads
  write_data(cursor, int64_t{-1});  // EPLB prepare token
  write_data(cursor, has_output);
  if (has_output) {
    xllm::packed::write_vector_tensor(cursor, output.tensors);
    xllm::packed::write_vector_tensor(cursor, output.audio_tensors);
  }
  CHECK_EQ(static_cast<uint64_t>(cursor - payload_begin), payload_bytes);
  return true;
}

void DiTPackedForwardCodec::write_output_error() {
  // A shorter segment cannot hold a valid first field and already fails read.
  if (size() >= static_cast<int64_t>(sizeof(kDiTOutputError))) {
    std::memcpy(base_address(), &kDiTOutputError, sizeof(kDiTOutputError));
  }
}

bool DiTPackedForwardCodec::dit_output_read(DiTForwardOutput& output) {
  xllm::packed::Reader reader(static_cast<const char*>(base_address()),
                              static_cast<uint64_t>(size()));
  uint64_t token_rows = 0;
  uint64_t json_errors = 0;
  uint64_t expert_loads = 0;
  int64_t prepare_token = -1;
  bool has_output = false;
  if (!reader.read(token_rows)) {
    return false;
  }
  if (token_rows == kDiTOutputError) {
    LOG(ERROR) << "DiT worker could not write its shared-memory output";
    return false;
  }
  if (token_rows != 0 || !reader.read(json_errors) || json_errors != 0 ||
      !reader.read(expert_loads) || expert_loads != 0 ||
      !reader.read(prepare_token) || prepare_token != -1 ||
      !reader.read(has_output)) {
    LOG(ERROR) << "Invalid DiT shared-memory output fields";
    return false;
  }
  DiTForwardOutput decoded;
  if (has_output && (!reader.read_tensors(decoded.tensors) ||
                     !reader.read_tensors(decoded.audio_tensors))) {
    return false;
  }
  output = std::move(decoded);
  return true;
}

}  // namespace xllm_omni
