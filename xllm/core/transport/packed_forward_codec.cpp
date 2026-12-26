/* Copyright 2025-2026 The xLLM Authors.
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

#include "core/transport/packed_forward_codec.h"

#include <butil/iobuf.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <variant>

#include "core/common/global_flags.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/seq_lens.h"
#if defined(USE_MUSA)
#include "layers/common/attention_metadata.h"
#endif
#include "platform/platform.h"
#include "platform/stream.h"
#include "runtime/forward_params.h"
#if defined(USE_MUSA)
#include <musa_runtime.h>
#endif
#if defined(USE_CUDA)
#include <cuda_runtime_api.h>
#endif
#if defined(USE_NPU)
#include "platform/npu/device_capture_lock.h"
#elif defined(USE_CUDA) || defined(USE_MUSA)
#include "platform/cuda/device_capture_lock.h"
#endif
#include "core/common/types.h"
#include "core/util/net.h"
#include "core/util/tensor_helper.h"
#include "util/utils.h"
#include "worker.pb.h"

namespace xllm {

namespace {
template <typename T>
constexpr size_t type_size = sizeof(T);

constexpr std::uintptr_t kCudaZeroCopyAlignment = 16;
constexpr uint64_t kMinBorrowedTensorBytes = 64 * 1024;
constexpr uint64_t kRawInputTensorArenaAlignment =
    static_cast<uint64_t>(kCudaZeroCopyAlignment);

inline uint64_t get_aligned_tensor_arena_bytes(uint64_t data_bytes) {
  constexpr uint64_t alignment = kRawInputTensorArenaAlignment;
  return ((data_bytes + alignment - 1) / alignment) * alignment;
}

// Domain values are stable across the forward-input migrations.
enum class PackedInputDomain : uint8_t { LLM = 1, VLM = 2, DIT = 4 };

constexpr uint64_t kPackedInputMagic = 0x584c4c4d494e5032;
constexpr uint16_t packed_input_schema_version(PackedInputDomain domain) {
  return domain == PackedInputDomain::DIT ? 31 : 24;
}
constexpr uint32_t kPackedInputHeaderBytes = 40;

struct RawInputLayoutHeader final {
  uint64_t descriptor_bytes = 0;
  uint64_t tensor_arena_offset = 0;
  uint64_t tensor_arena_bytes = 0;
  PackedInputDomain domain = PackedInputDomain::LLM;
};

inline uint64_t get_input_layout_size(const RawInputLayoutHeader& layout) {
  return layout.tensor_arena_offset + layout.tensor_arena_bytes;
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
  uint64_t offset = 0;
  auto read = [&]<typename Value>(Value& value) {
    std::memcpy(&value, payload + offset, sizeof(value));
    offset += sizeof(value);
  };
  uint64_t magic = 0;
  read(magic);
  if (magic != kPackedInputMagic) {
    return false;
  }
  uint16_t version = 0;
  uint8_t flags = 0;
  uint32_t header_bytes = 0;
  read(version);
  read(layout.domain);
  read(flags);
  read(header_bytes);
  if (version != packed_input_schema_version(layout.domain) ||
      (layout.domain != PackedInputDomain::LLM &&
       layout.domain != PackedInputDomain::VLM &&
       layout.domain != PackedInputDomain::DIT) ||
      flags != 0 || header_bytes != kPackedInputHeaderBytes) {
    return false;
  }
  read(layout.descriptor_bytes);
  read(layout.tensor_arena_offset);
  read(layout.tensor_arena_bytes);
  if (layout.tensor_arena_offset < kPackedInputHeaderBytes ||
      layout.tensor_arena_offset > payload_size ||
      layout.descriptor_bytes >
          layout.tensor_arena_offset - kPackedInputHeaderBytes ||
      layout.tensor_arena_bytes != payload_size - layout.tensor_arena_offset ||
      layout.tensor_arena_offset % kRawInputTensorArenaAlignment != 0) {
    return false;
  }
  return true;
}

bool read_token_input_layout(const char* payload,
                             uint64_t payload_size,
                             RawInputLayoutHeader& layout) {
  return read_input_layout(payload, payload_size, layout) &&
         layout.domain != PackedInputDomain::DIT;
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

inline size_t get_string_size(const std::string& str) {
  return type_size<uint64_t> + str.size();
}

inline size_t get_tensor_size(const torch::Tensor& tensor) {
  uint64_t size = type_size<uint64_t>;  // ndim
  if (!tensor.defined()) {
    return size;
  }
  size += type_size<uint64_t> * tensor.dim();      // shape
  size += type_size<int8_t>;                       // dtype
  size += type_size<uint64_t>;                     // databytes
  size += tensor.numel() * tensor.element_size();  // data
  return size;
}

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

template <typename WriteData, typename WriteString>
void write_tensor_parameters_impl(const TensorParameters& parameters,
                                  WriteData&& write_data,
                                  WriteString&& write_string) {
  const uint64_t parameter_count = parameters.size();
  write_data(parameter_count);
  for (const auto& [name, value] : parameters) {
    write_string(name);
    std::visit(
        [&](const auto& typed_value) {
          using ValueType = std::decay_t<decltype(typed_value)>;
          const uint8_t type =
              static_cast<uint8_t>(raw_tensor_parameter_type<ValueType>());
          write_data(type);
          if constexpr (std::is_same_v<ValueType, std::string>) {
            write_string(typed_value);
          } else if constexpr (std::is_same_v<ValueType,
                                              std::vector<int64_t>>) {
            const uint64_t value_count = typed_value.size();
            write_data(value_count);
            for (const int64_t item : typed_value) {
              write_data(item);
            }
          } else {
            write_data(typed_value);
          }
        },
        value);
  }
}

inline size_t get_vector_tensor_size(
    const std::vector<torch::Tensor>& tensor_vec) {
  size_t size = type_size<int32_t>;  // vector size
  for (const auto& tensor : tensor_vec) {
    size += get_tensor_size(tensor);
  }
  return size;
}

inline size_t get_dit_forward_output_size(const DiTForwardOutput& output) {
  return get_vector_tensor_size(output.tensors) +
         get_vector_tensor_size(output.audio_tensors);
}

template <typename T>
inline void write_data(char*& buffer, const T& data) {
  std::memcpy(buffer, &data, sizeof(data));
  buffer += type_size<T>;
}

template <typename T>
inline void write_data(RawInputSectionCursor& cursor, const T& data) {
  if (cursor.ptr != nullptr) {
    std::memcpy(cursor.ptr, &data, sizeof(data));
    cursor.ptr += type_size<T>;
  }
  cursor.size += type_size<T>;
}

inline void write_bytes(RawInputSectionCursor& cursor,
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

inline void write_padding(RawInputSectionCursor& cursor, uint64_t bytes) {
  if (bytes == 0) {
    return;
  }
  if (cursor.attachment != nullptr) {
    static constexpr char kPadding[kRawInputTensorArenaAlignment] = {};
    CHECK_LT(bytes, sizeof(kPadding));
    cursor.write_ok &= cursor.attachment->append(kPadding, bytes) == 0;
  } else if (cursor.ptr != nullptr) {
    std::memset(cursor.ptr, 0, bytes);
    cursor.ptr += bytes;
  }
  cursor.size += bytes;
}

inline void write_string(char*& buffer, const std::string& str) {
  const uint64_t len = str.size();
  write_data(buffer, len);
  if (len > 0) {
    std::memcpy(buffer, str.data(), len);
    buffer += len;
  }
}

inline void write_string(RawInputSectionCursor& cursor,
                         const std::string& str) {
  const uint64_t len = str.size();
  write_data(cursor, len);
  if (len > 0) {
    write_bytes(cursor, str.data(), len);
  }
}

inline void write_string_vector(RawInputSectionCursor& cursor,
                                const std::vector<std::string>& vec) {
  const uint64_t size = vec.size();
  write_data(cursor, size);
  for (const auto& str : vec) {
    write_string(cursor, str);
  }
}

inline void write_tensor(char*& buffer, const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    uint64_t ndim = 0;
    write_data(buffer, ndim);
    return;
  }
  auto contig_tensor = to_cpu_contiguous(tensor);
  // write ndim
  const uint64_t tensor_ndim = contig_tensor.dim();
  write_data(buffer, tensor_ndim);
  // write shape
  for (int64_t i = 0; i < contig_tensor.dim(); ++i) {
    write_data(buffer, static_cast<uint64_t>(contig_tensor.size(i)));
  }
  // write dtype
  const int8_t tensor_dtype = static_cast<int8_t>(contig_tensor.scalar_type());
  write_data(buffer, tensor_dtype);
  // write data_bytes
  const uint64_t tensor_data_bytes =
      contig_tensor.numel() * contig_tensor.element_size();
  write_data(buffer, tensor_data_bytes);

  if (tensor_data_bytes > 0) {
    std::memcpy(buffer, contig_tensor.data_ptr(), tensor_data_bytes);
    buffer += tensor_data_bytes;
  }
}

inline void write_tensor(RawInputSerializeContext& context,
                         const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    uint64_t ndim = 0;
    write_data(context.descriptor, ndim);
    return;
  }

  const uint64_t tensor_ndim = tensor.dim();
  write_data(context.descriptor, tensor_ndim);
  for (int64_t i = 0; i < tensor.dim(); ++i) {
    write_data(context.descriptor, static_cast<uint64_t>(tensor.size(i)));
  }

  const int8_t tensor_dtype = static_cast<int8_t>(tensor.scalar_type());
  write_data(context.descriptor, tensor_dtype);

  const uint64_t tensor_data_bytes = tensor.numel() * tensor.element_size();
  write_data(context.descriptor, tensor_data_bytes);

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

template <typename T>
inline void write_vector(RawInputSectionCursor& cursor,
                         const std::vector<T>& vec) {
  const uint64_t size = vec.size();
  write_data(cursor, size);
  if (size > 0) {
    const uint64_t bytes = size * type_size<T>;
    write_bytes(cursor, vec.data(), bytes);
  }
}

void write_json_object_state_snapshots(
    RawInputSectionCursor& cursor,
    const std::vector<JsonObjectGrammarSnapshot>& snapshots) {
  write_data(cursor, static_cast<uint64_t>(snapshots.size()));
  for (const auto& snapshot : snapshots) {
    write_data(cursor, snapshot.enabled);
    write_data(cursor, snapshot.reasoning_enabled);
    write_vector(cursor, snapshot.token_ids);
  }
}

template <typename T>
void write_vector_to_tensor(RawInputSerializeContext& context,
                            const std::vector<T>& vec) {
  uint64_t ndim = 1;
  write_data(context.descriptor, ndim);
  write_data(context.descriptor, vec.size());

  const int8_t tensor_dtype = static_cast<int8_t>(get_scalar_type<T>());
  write_data(context.descriptor, tensor_dtype);

  const uint64_t data_bytes = vec.size() * type_size<T>;
  write_data(context.descriptor, data_bytes);
  write_bytes(context.tensor_arena, vec.data(), data_bytes);
  const uint64_t aligned_bytes = get_aligned_tensor_arena_bytes(data_bytes);
  write_padding(context.tensor_arena, aligned_bytes - data_bytes);
}

inline void write_instance_info(RawInputSerializeContext& context,
                                const InstanceInfo& info) {
  write_string(context.descriptor, info.name);
  write_string(context.descriptor, info.rpc_address);
  write_string(context.descriptor, info.type);

  write_vector(context.descriptor, info.cluster_ids);

  write_data(context.descriptor, static_cast<uint64_t>(info.addrs.size()));
  for (const auto& addr : info.addrs) {
    write_string(context.descriptor, addr);
  }

  write_data(context.descriptor, info.dp_size);
  write_data(context.descriptor, info.kv_split_size);

  const uint64_t prof_size = info.ttft_profiling_data.size();
  write_data(context.descriptor, prof_size);
  if (prof_size > 0) {
    write_bytes(context.descriptor,
                info.ttft_profiling_data.data(),
                prof_size * sizeof(std::pair<int32_t, int64_t>));
  }
}

inline void write_kv_transfer_mappings(
    RawInputSerializeContext& context,
    const std::vector<KVTransferMapping>& mappings) {
  write_data(context.descriptor, static_cast<uint64_t>(mappings.size()));
  for (const KVTransferMapping& mapping : mappings) {
    write_data(context.descriptor, mapping.group_id);
    write_vector(context.descriptor, mapping.local_ids);
    write_vector(context.descriptor, mapping.remote_ids);
  }
}

inline void write_virtual_kv_cache_layer_global_offsets(
    RawInputSerializeContext& context,
    const std::vector<VirtualKVCacheLayerGlobalOffsets>& offsets) {
  write_data(context.descriptor, static_cast<uint64_t>(offsets.size()));
  for (const auto& layer : offsets) {
    write_vector(context.descriptor, layer.k_offsets);
    write_vector(context.descriptor, layer.v_offsets);
    write_vector(context.descriptor, layer.index_offsets);
  }
}

inline void write_transfer_kv_info(RawInputSerializeContext& context,
                                   const TransferKVInfo& info) {
  write_string(context.descriptor, info.request_id);
  write_data(context.descriptor, info.rank_local_mapping);
  write_data(context.descriptor, info.dp_rank);
  write_instance_info(context, info.remote_instance_info);
  write_virtual_kv_cache_layer_global_offsets(
      context, info.dst_virtual_kv_cache_layer_global_offsets);
  write_kv_transfer_mappings(context, info.mappings);
}

inline void write_eplb_info(RawInputSerializeContext& context,
                            const EplbInfo& info) {
  write_data(context.descriptor, info.prepare_layer_id);
  write_data(context.descriptor, info.prepare_token);
  write_vector(context.descriptor, info.expert_ids);
  write_data(context.descriptor, info.update_layer_id);
  write_data(context.descriptor, info.activation_token);
}

inline void write_vector_tensor(char*& buffer,
                                const std::vector<torch::Tensor>& tensor_vec) {
  int32_t tensor_num = tensor_vec.size();
  write_data(buffer, tensor_num);
  for (const auto& tensor : tensor_vec) {
    write_tensor(buffer, tensor);
  }
}

inline void write_vector_tensor(RawInputSerializeContext& context,
                                const std::vector<torch::Tensor>& tensor_vec) {
  int32_t tensor_num = tensor_vec.size();
  write_data(context.descriptor, tensor_num);
  for (const auto& tensor : tensor_vec) {
    write_tensor(context, tensor);
  }
}

inline void write_mm_dict(RawInputSerializeContext& context,
                          const MMDict& mm_dict) {
  write_data(context.descriptor, mm_dict.size());
  for (const auto& [key, value] : mm_dict) {
    write_string(context.descriptor, key);
    if (const auto* tensor = std::get_if<torch::Tensor>(&value)) {
      write_data(context.descriptor, int32_t{1});
      write_tensor(context, *tensor);
    } else {
      write_vector_tensor(context, std::get<std::vector<torch::Tensor>>(value));
    }
  }
}

inline void write_mm_item(RawInputSerializeContext& context,
                          const MMDataItem& item) {
  write_data(context.descriptor, item.type());
  write_mm_dict(context, item.data());

  const auto& state = item.state();
  write_data(context.descriptor, state.seq_index());
  write_data(context.descriptor, state.token_pos().offset);
  write_data(context.descriptor, state.token_pos().length);
  write_data(context.descriptor, state.mm_token_num());
  write_tensor(context, state.mm_token_mask());
  write_bytes(context.descriptor,
              state.schedule_data().key.data,
              XXH3_128BITS_HASH_VALUE_LEN);
  write_data(context.descriptor, state.schedule_data().start_pos);
  write_data(context.descriptor, state.schedule_data().end_pos);
}

inline void write_mm_batch_data(RawInputSerializeContext& context,
                                const MMBatchData& mm_data) {
  const auto& batch = mm_data.mm_data_vec();
  write_data(context.descriptor, batch.size());
  const uint8_t has_mm_items = batch.empty() || batch.front().hold<MMItemVec>();
  write_data(context.descriptor, has_mm_items);
  for (const auto& data : batch) {
    write_data(context.descriptor, data.type());
    if (has_mm_items) {
      const auto& items = data.items<MMItemVec>();
      write_data(context.descriptor, items.size());
      for (const auto& item : items) {
        write_mm_item(context, item);
      }
    } else {
      write_mm_dict(context, data.items<MMDict>());
    }
  }
}

inline void write_dit_generation_params(RawInputSerializeContext& context,
                                        const DiTGenerationParams& params) {
  write_data(context.descriptor, params.width);
  write_data(context.descriptor, params.height);
  write_data(context.descriptor, params.num_inference_steps);
  write_data(context.descriptor, params.true_cfg_scale);
  write_data(context.descriptor, params.guidance_scale);
  write_data(context.descriptor, params.num_images_per_prompt);
  write_data(context.descriptor, params.seed);
  write_data(context.descriptor, params.max_sequence_length);
  write_data(context.descriptor, params.strength);
  write_data(context.descriptor, params.num_frames);
  write_data(context.descriptor, params.video_fps);
  write_data(context.descriptor, params.guidance_scale_2);
  write_data(context.descriptor, params.seconds);
  write_data(context.descriptor, params.boundary_ratio);
  write_data(context.descriptor, params.flow_shift);
  write_data(context.descriptor, params.num_videos_per_prompt);
  write_data(context.descriptor, params.seed_is_set);
  write_data(context.descriptor, params.audio_sampling_rate);
  write_data(context.descriptor, params.enable_cache_dit);
  write_data(context.descriptor, params.cache_dit_params.fn_compute_blocks);
  write_data(context.descriptor, params.cache_dit_params.bn_compute_blocks);
  write_data(context.descriptor, params.cache_dit_params.max_warmup_steps);
  write_data(context.descriptor,
             params.cache_dit_params.residual_diff_threshold);
  write_data(context.descriptor,
             params.cache_dit_params.max_continuous_cached_steps);
  write_data(context.descriptor, params.cache_dit_params.enable_taylorseer);
  write_data(context.descriptor, params.cache_dit_params.taylorseer_order);
  write_string(context.descriptor, params.cache_dit_params.static_step_mask);
  write_data(context.descriptor, params.use_exact_duration);
  write_data(context.descriptor, params.control_id);
}

inline void serialize_forward_input_sections(
    const DiTForwardInput& input,
    RawInputSerializeContext& context) {
  write_data(context.descriptor, input.model_params.batch_size);
  write_data(context.descriptor, input.model_params.stage);
  write_string_vector(context.descriptor,
                      input.model_params.conditioning_request_ids);

  write_string_vector(context.descriptor, input.model_params.prompts);
  write_string_vector(context.descriptor, input.model_params.prompts_2);
  write_string_vector(context.descriptor, input.model_params.negative_prompts);
  write_string_vector(context.descriptor,
                      input.model_params.negative_prompts_2);

  write_data(context.descriptor,
             static_cast<uint64_t>(input.model_params.media_sources.size()));
  for (const MediaNamedTensor& source :
       input.model_params.media_sources.entries()) {
    write_string(context.descriptor, source.name);
    write_string(context.descriptor, source.modality);
    write_tensor(context, source.tensor);
    write_tensor_parameters_impl(
        source.parameters,
        [&](const auto& value) { write_data(context.descriptor, value); },
        [&](const std::string& value) {
          write_string(context.descriptor, value);
        });
  }
  write_data(context.descriptor,
             static_cast<uint64_t>(input.model_params.tensor_sources.size()));
  for (const NamedTensor& tensor_input :
       input.model_params.tensor_sources.entries()) {
    write_string(context.descriptor, tensor_input.name);
    write_tensor(context, tensor_input.tensor);
    write_tensor_parameters_impl(
        tensor_input.parameters,
        [&](const auto& value) { write_data(context.descriptor, value); },
        [&](const std::string& value) {
          write_string(context.descriptor, value);
        });
  }

  write_dit_generation_params(context, input.model_params.generation_params);
}

inline void write_dit_forward_output(char*& buffer,
                                     const DiTForwardOutput& output) {
  write_vector_tensor(buffer, output.tensors);
  write_vector_tensor(buffer, output.audio_tensors);
}

struct TensorMeta final {
  std::vector<int64_t> shape;
  torch::ScalarType dtype = torch::kFloat;
  uint64_t data_bytes = 0;
};

struct DeviceBufferSession final {
  torch::Tensor owner_buffer;
  const char* device_cursor = nullptr;
#if defined(USE_NPU)
  std::optional<std::unique_lock<std::mutex>> capture_lock_guard;
#elif defined(USE_CUDA) || defined(USE_MUSA)
  std::optional<std::shared_lock<std::shared_mutex>> capture_lock_guard;
#endif
};

struct ReadContext final {
  const char* descriptor_cursor;
  const char* tensor_cursor;
  DeviceBufferSession* device_session = nullptr;
};

inline bool has_device_buffer(const ReadContext& context) {
  return context.device_session != nullptr &&
         context.device_session->device_cursor != nullptr;
}

inline void advance_tensor_cursors(ReadContext& context, size_t offset) {
  context.tensor_cursor += offset;
  if (has_device_buffer(context)) {
    context.device_session->device_cursor += offset;
  }
}

template <typename T>
inline void read_data(const char*& buffer, T& data) {
  std::memcpy(&data, buffer, sizeof(data));
  buffer += type_size<T>;
}

template <typename T>
inline void read_data(ReadContext& context, T& data) {
  std::memcpy(&data, context.descriptor_cursor, sizeof(data));
  context.descriptor_cursor += type_size<T>;
}

inline void read_string(ReadContext& context, std::string& str) {
  uint64_t len;
  read_data(context, len);
  if (len > 0) {
    str.assign(context.descriptor_cursor, len);
    context.descriptor_cursor += len;
  } else {
    str.clear();
  }
}

template <typename ReadData, typename ReadString>
void read_tensor_parameters_impl(TensorParameters& parameters,
                                 ReadData&& read_data,
                                 ReadString&& read_string) {
  uint64_t parameter_count = 0;
  read_data(parameter_count);
  parameters.reserve(static_cast<size_t>(parameter_count));
  for (uint64_t index = 0; index < parameter_count; ++index) {
    std::string name;
    read_string(name);
    uint8_t raw_type = 0;
    read_data(raw_type);
    switch (static_cast<RawTensorParameterType>(raw_type)) {
      case RawTensorParameterType::BOOL: {
        bool value = false;
        read_data(value);
        parameters.emplace(std::move(name), value);
        break;
      }
      case RawTensorParameterType::INT64: {
        int64_t value = 0;
        read_data(value);
        parameters.emplace(std::move(name), value);
        break;
      }
      case RawTensorParameterType::STRING: {
        std::string value;
        read_string(value);
        parameters.emplace(std::move(name), std::move(value));
        break;
      }
      case RawTensorParameterType::DOUBLE: {
        double value = 0.0;
        read_data(value);
        parameters.emplace(std::move(name), value);
        break;
      }
      case RawTensorParameterType::UINT64: {
        uint64_t value = 0;
        read_data(value);
        parameters.emplace(std::move(name), value);
        break;
      }
      case RawTensorParameterType::INT64_VECTOR: {
        uint64_t value_count = 0;
        read_data(value_count);
        std::vector<int64_t> value;
        value.resize(static_cast<size_t>(value_count));
        for (int64_t& item : value) {
          read_data(item);
        }
        parameters.emplace(std::move(name), std::move(value));
        break;
      }
      default:
        LOG(FATAL) << "Unsupported raw tensor parameter type: "
                   << static_cast<int32_t>(raw_type);
    }
  }
}

inline void read_string_vector(ReadContext& context,
                               std::vector<std::string>& vec) {
  uint64_t size;
  read_data(context, size);
  vec.resize(size);
  for (uint64_t i = 0; i < size; ++i) {
    read_string(context, vec[i]);
  }
}

inline TensorMeta read_tensor_meta(ReadContext& context) {
  TensorMeta meta;
  uint64_t ndim;
  read_data(context, ndim);
  if (ndim == 0) {
    return meta;
  }

  meta.shape.resize(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    int64_t dim_size;
    read_data(context, dim_size);
    meta.shape[i] = static_cast<int64_t>(dim_size);
  }

  int8_t tensor_dtype;
  read_data(context, tensor_dtype);
  meta.dtype = static_cast<torch::ScalarType>(tensor_dtype);
  read_data(context, meta.data_bytes);
  return meta;
}

inline torch::Tensor materialize_tensor_from_current_cursor(
    const TensorMeta& meta,
    DeviceBufferSession& session,
    Stream* stream) {
  if (meta.data_bytes == 0) {
    torch::Device device = session.owner_buffer.defined()
                               ? session.owner_buffer.device()
                               : torch::Device(torch::kCPU);
    return torch::empty(
        meta.shape, torch::TensorOptions().dtype(meta.dtype).device(device));
  }
  const char* device_buffer = session.device_cursor;
#if defined(USE_NPU)
  return get_tensor_from_blob(meta.shape, meta.dtype, device_buffer);
#elif defined(USE_CUDA) || defined(USE_MUSA)
  if (session.owner_buffer.defined() &&
      reinterpret_cast<std::uintptr_t>(device_buffer) %
              kCudaZeroCopyAlignment ==
          0) {
    return get_tensor_from_blob(
        meta.shape, meta.dtype, device_buffer, session.owner_buffer);
  }

  auto options = torch::TensorOptions()
                     .dtype(meta.dtype)
#if defined(USE_MUSA)
                     .device(torch::kPrivateUse1);
#else
                     .device(torch::kCUDA);
#endif
  auto tensor = torch::empty(meta.shape, options);
#if defined(USE_MUSA)
  musaError_t err;
  if (stream != nullptr) {
    err = musaMemcpyAsync(tensor.data_ptr(),
                          device_buffer,
                          meta.data_bytes,
                          musaMemcpyDeviceToDevice,
                          stream->get_stream()->stream());
  } else {
    err = musaMemcpy(tensor.data_ptr(),
                     device_buffer,
                     meta.data_bytes,
                     musaMemcpyDeviceToDevice);
  }
  CHECK_EQ(err, musaSuccess)
      << "MUSA device buffer copy failed: " << musaGetErrorString(err);
#else
  cudaError_t err;
  if (stream != nullptr) {
    err = cudaMemcpyAsync(tensor.data_ptr(),
                          device_buffer,
                          meta.data_bytes,
                          cudaMemcpyDeviceToDevice,
                          stream->get_stream()->stream());
  } else {
    err = cudaMemcpy(tensor.data_ptr(),
                     device_buffer,
                     meta.data_bytes,
                     cudaMemcpyDeviceToDevice);
  }
  CHECK_EQ(err, cudaSuccess)
      << "CUDA device buffer copy failed: " << cudaGetErrorString(err);
#endif
  return tensor;
#elif defined(USE_MLU)
  if (session.owner_buffer.defined()) {
    return get_tensor_from_blob(
        meta.shape, meta.dtype, device_buffer, session.owner_buffer);
  }
  return get_tensor_from_blob(meta.shape, meta.dtype, device_buffer);
#else
  LOG(FATAL) << "Unsupported device buffer backend";
#endif
}

inline void read_tensor(ReadContext& context,
                        torch::Tensor& tensor,
                        Stream* stream = nullptr,
                        bool force_host_materialize = false) {
  const TensorMeta meta = read_tensor_meta(context);
  if (meta.shape.empty()) {
    return;
  }

  if (!force_host_materialize && has_device_buffer(context)) {
    tensor = materialize_tensor_from_current_cursor(
        meta, *context.device_session, stream);
  } else {
    tensor = torch::from_blob(
        const_cast<void*>(static_cast<const void*>(context.tensor_cursor)),
        meta.shape,
        torch::TensorOptions()
            .dtype(meta.dtype)
            .device(torch::kCPU)
            .pinned_memory(true));
  }
  advance_tensor_cursors(context,
                         get_aligned_tensor_arena_bytes(meta.data_bytes));
}

inline void read_tensor_and_host(ReadContext& context,
                                 torch::Tensor& tensor,
                                 torch::Tensor& host_tensor,
                                 Stream* stream = nullptr) {
  const TensorMeta meta = read_tensor_meta(context);
  if (meta.shape.empty()) {
    return;
  }

  host_tensor = torch::from_blob(
      const_cast<void*>(static_cast<const void*>(context.tensor_cursor)),
      meta.shape,
      torch::TensorOptions()
          .dtype(meta.dtype)
          .device(torch::kCPU)
          .pinned_memory(true));
  if (has_device_buffer(context)) {
    tensor = materialize_tensor_from_current_cursor(
        meta, *context.device_session, stream);
  } else {
    tensor = host_tensor;
  }
  advance_tensor_cursors(context,
                         get_aligned_tensor_arena_bytes(meta.data_bytes));
}

template <typename T>
inline void read_vector(ReadContext& context, std::vector<T>& vec) {
  uint64_t size;
  read_data(context, size);
  vec.resize(size);
  if (size > 0) {
    const size_t bytes = size * type_size<T>;
    std::memcpy(vec.data(), context.descriptor_cursor, bytes);
    context.descriptor_cursor += bytes;
  }
}

void read_json_object_state_snapshots(
    ReadContext& context,
    std::vector<JsonObjectGrammarSnapshot>& snapshots) {
  uint64_t size;
  read_data(context, size);
  snapshots.resize(size);
  for (auto& snapshot : snapshots) {
    read_data(context, snapshot.enabled);
    read_data(context, snapshot.reasoning_enabled);
    read_vector(context, snapshot.token_ids);
  }
}

template <typename T>
inline void read_tensor_and_vector(ReadContext& context,
                                   torch::Tensor& tensor,
                                   std::vector<T>& vec,
                                   Stream* stream = nullptr) {
  const TensorMeta meta = read_tensor_meta(context);
  if (meta.shape.empty()) {
    return;
  }

  vec.resize(meta.shape[0]);
  if (has_device_buffer(context)) {
    tensor = materialize_tensor_from_current_cursor(
        meta, *context.device_session, stream);
  } else {
    tensor = torch::from_blob(
        const_cast<void*>(static_cast<const void*>(context.tensor_cursor)),
        meta.shape,
        torch::TensorOptions()
            .dtype(meta.dtype)
            .device(torch::kCPU)
            .pinned_memory(true));
  }
  if (meta.data_bytes > 0) {
    std::memcpy(vec.data(), context.tensor_cursor, meta.data_bytes);
  }
  advance_tensor_cursors(context,
                         get_aligned_tensor_arena_bytes(meta.data_bytes));
}

inline void read_instance_info(ReadContext& context, InstanceInfo& info) {
  read_string(context, info.name);
  read_string(context, info.rpc_address);
  read_string(context, info.type);

  read_vector(context, info.cluster_ids);

  uint64_t addr_count;
  read_data(context, addr_count);
  info.addrs.resize(addr_count);
  for (auto& addr : info.addrs) {
    read_string(context, addr);
  }

  read_data(context, info.dp_size);
  read_data(context, info.kv_split_size);

  uint64_t prof_size;
  read_data(context, prof_size);
  info.ttft_profiling_data.resize(prof_size);
  if (prof_size > 0) {
    const size_t bytes = prof_size * sizeof(std::pair<int32_t, int64_t>);
    std::memcpy(
        info.ttft_profiling_data.data(), context.descriptor_cursor, bytes);
    context.descriptor_cursor += bytes;
  }
}

inline void read_kv_transfer_mappings(
    ReadContext& context,
    std::vector<KVTransferMapping>& mappings) {
  uint64_t mapping_count;
  read_data(context, mapping_count);
  mappings.resize(mapping_count);
  for (KVTransferMapping& mapping : mappings) {
    read_data(context, mapping.group_id);
    read_vector(context, mapping.local_ids);
    read_vector(context, mapping.remote_ids);
  }
}

inline void read_virtual_kv_cache_layer_global_offsets(
    ReadContext& context,
    std::vector<VirtualKVCacheLayerGlobalOffsets>& offsets) {
  uint64_t num_layers;
  read_data(context, num_layers);
  offsets.resize(num_layers);
  for (auto& layer : offsets) {
    read_vector(context, layer.k_offsets);
    read_vector(context, layer.v_offsets);
    read_vector(context, layer.index_offsets);
  }
}

inline void read_transfer_kv_info(ReadContext& context, TransferKVInfo& info) {
  read_string(context, info.request_id);
  read_data(context, info.rank_local_mapping);
  read_data(context, info.dp_rank);
  read_instance_info(context, info.remote_instance_info);
  read_virtual_kv_cache_layer_global_offsets(
      context, info.dst_virtual_kv_cache_layer_global_offsets);
  read_kv_transfer_mappings(context, info.mappings);
}

inline void read_eplb_info(ReadContext& context, EplbInfo& info) {
  read_data(context, info.prepare_layer_id);
  read_data(context, info.prepare_token);
  read_vector(context, info.expert_ids);
  read_data(context, info.update_layer_id);
  read_data(context, info.activation_token);
}

inline void read_vector_tensor(ReadContext& context,
                               std::vector<torch::Tensor>& tensor_vec,
                               Stream* stream) {
  int32_t tensor_num;
  read_data(context, tensor_num);
  tensor_vec.resize(tensor_num);
  for (auto& tensor : tensor_vec) {
    read_tensor(context, tensor, stream);
  }
}

inline void read_mm_dict(ReadContext& context, MMDict& mm_dict) {
  size_t size;
  read_data(context, size);
  int32_t tensor_num;
  while (size--) {
    std::string mm_key;
    read_string(context, mm_key);
    read_data(context, tensor_num);
    if (tensor_num == 1) {
      torch::Tensor tensor;
      read_tensor(context, tensor);
      mm_dict[std::move(mm_key)] = std::move(tensor);
    } else {
      std::vector<torch::Tensor> tensor_vec(tensor_num);
      for (auto& tensor : tensor_vec) {
        read_tensor(context, tensor);
      }
      mm_dict[std::move(mm_key)] = std::move(tensor_vec);
    }
  }
}

inline MMDataItem read_mm_item(ReadContext& context) {
  uint32_t type;
  read_data(context, type);
  MMDict dict;
  read_mm_dict(context, dict);
  MMDataItem item(static_cast<MMType::Value>(type), std::move(dict));
  auto& state = item.mutable_state();
  read_data(context, state.mutable_seq_index());

  read_data(context, state.mutable_token_pos().offset);
  read_data(context, state.mutable_token_pos().length);
  read_data(context, state.mutable_mm_token_num());

  read_tensor(context,
              state.mutable_mm_token_mask(),
              /*stream=*/nullptr,
              /*force_host_materialize=*/true);

  std::memcpy(state.mutable_schedule_data().key.data,
              context.descriptor_cursor,
              XXH3_128BITS_HASH_VALUE_LEN);
  context.descriptor_cursor += XXH3_128BITS_HASH_VALUE_LEN;
  read_data(context, state.mutable_schedule_data().start_pos);
  read_data(context, state.mutable_schedule_data().end_pos);
  return item;
}

inline void read_mm_batch_data(ReadContext& context,
                               MMBatchData& batch_mm_data) {
  size_t batch_size;
  uint8_t has_mm_items;
  read_data(context, batch_size);
  read_data(context, has_mm_items);
  std::vector<MMData> batch;
  batch.reserve(batch_size);
  for (size_t index = 0; index < batch_size; ++index) {
    uint32_t type;
    read_data(context, type);
    if (has_mm_items) {
      size_t item_count;
      read_data(context, item_count);
      MMItemVec items;
      items.reserve(item_count);
      for (size_t item_index = 0; item_index < item_count; ++item_index) {
        items.emplace_back(read_mm_item(context));
      }
      batch.emplace_back(type, std::move(items));
    } else {
      MMDict dict;
      read_mm_dict(context, dict);
      batch.emplace_back(type, std::move(dict));
    }
  }
  batch_mm_data.batch(std::move(batch));
}

inline void read_dit_generation_params(ReadContext& context,
                                       DiTGenerationParams& params) {
  read_data(context, params.width);
  read_data(context, params.height);
  read_data(context, params.num_inference_steps);
  read_data(context, params.true_cfg_scale);
  read_data(context, params.guidance_scale);
  read_data(context, params.num_images_per_prompt);
  read_data(context, params.seed);
  read_data(context, params.max_sequence_length);
  read_data(context, params.strength);
  read_data(context, params.num_frames);
  read_data(context, params.video_fps);
  read_data(context, params.guidance_scale_2);
  read_data(context, params.seconds);
  read_data(context, params.boundary_ratio);
  read_data(context, params.flow_shift);
  read_data(context, params.num_videos_per_prompt);
  read_data(context, params.seed_is_set);
  read_data(context, params.audio_sampling_rate);
  read_data(context, params.enable_cache_dit);
  read_data(context, params.cache_dit_params.fn_compute_blocks);
  read_data(context, params.cache_dit_params.bn_compute_blocks);
  read_data(context, params.cache_dit_params.max_warmup_steps);
  read_data(context, params.cache_dit_params.residual_diff_threshold);
  read_data(context, params.cache_dit_params.max_continuous_cached_steps);
  read_data(context, params.cache_dit_params.enable_taylorseer);
  read_data(context, params.cache_dit_params.taylorseer_order);
  read_string(context, params.cache_dit_params.static_step_mask);
  read_data(context, params.use_exact_duration);
  read_data(context, params.control_id);
}

inline void clone_tensor_if_defined(torch::Tensor& tensor) {
  if (tensor.defined()) {
    tensor = tensor.clone();
  }
}

inline void stabilize_dit_forward_input_tensors(DiTForwardInput& input) {
  for (MediaNamedTensor& source : input.model_params.media_sources.entries()) {
    clone_tensor_if_defined(source.tensor);
  }
  for (NamedTensor& tensor_input :
       input.model_params.tensor_sources.entries()) {
    clone_tensor_if_defined(tensor_input.tensor);
  }
}

inline void read_dit_forward_input(ReadContext& context,
                                   DiTForwardInput& input,
                                   bool stabilize_host_tensors = false) {
  read_data(context, input.model_params.batch_size);
  read_data(context, input.model_params.stage);
  read_string_vector(context, input.model_params.conditioning_request_ids);

  read_string_vector(context, input.model_params.prompts);
  read_string_vector(context, input.model_params.prompts_2);
  read_string_vector(context, input.model_params.negative_prompts);
  read_string_vector(context, input.model_params.negative_prompts_2);

  uint64_t media_source_count = 0;
  read_data(context, media_source_count);
  for (size_t index = 0; index < media_source_count; ++index) {
    std::string name;
    std::string modality;
    torch::Tensor tensor;
    TensorParameters parameters;
    read_string(context, name);
    read_string(context, modality);
    read_tensor(context,
                tensor,
                /*stream=*/nullptr,
                /*force_host_materialize=*/true);
    read_tensor_parameters_impl(
        parameters,
        [&](auto& value) { read_data(context, value); },
        [&](std::string& value) { read_string(context, value); });
    input.model_params.media_sources.add(std::move(name),
                                         std::move(modality),
                                         std::move(tensor),
                                         std::move(parameters));
  }
  uint64_t tensor_input_count = 0;
  read_data(context, tensor_input_count);
  for (size_t index = 0; index < tensor_input_count; ++index) {
    std::string name;
    torch::Tensor tensor;
    TensorParameters parameters;
    read_string(context, name);
    read_tensor(context,
                tensor,
                /*stream=*/nullptr,
                /*force_host_materialize=*/true);
    read_tensor_parameters_impl(
        parameters,
        [&](auto& value) { read_data(context, value); },
        [&](std::string& value) { read_string(context, value); });
    input.model_params.tensor_sources.add(
        std::move(name), std::move(tensor), std::move(parameters));
  }

  read_dit_generation_params(context, input.model_params.generation_params);
  if (stabilize_host_tensors) {
    stabilize_dit_forward_input_tensors(input);
  }
}

// Descriptor validation performs no tensor allocation and never reads outside
// the advertised sections. Native DiT decoding only begins after it succeeds.
class DiTDescriptorValidator final {
 public:
  DiTDescriptorValidator(const char* descriptor,
                         uint64_t descriptor_bytes,
                         uint64_t arena_bytes)
      : descriptor_(descriptor),
        remaining_(descriptor_bytes),
        arena_remaining_(arena_bytes) {}

  bool validate() {
    int32_t batch_size = 0;
    uint8_t stage = 0;
    if (!read(batch_size) || batch_size < 0 || !read(stage) ||
        stage > static_cast<uint8_t>(DiTModelParams::Stage::RELEASE)) {
      return false;
    }
    for (uint32_t index = 0; index < 5; ++index) {
      if (!skip_strings()) {
        return false;
      }
    }
    if (!skip_named_tensors(/*has_modality=*/true) ||
        !skip_named_tensors(/*has_modality=*/false)) {
      return false;
    }
    return skip_generation_params() && remaining_ == 0 && arena_remaining_ == 0;
  }

 private:
  template <typename Value>
  bool read(Value& value) {
    if (sizeof(value) > remaining_) {
      return false;
    }
    std::memcpy(&value, descriptor_, sizeof(value));
    return skip(sizeof(value));
  }

  bool skip(uint64_t bytes) {
    if (bytes > remaining_) {
      return false;
    }
    descriptor_ += bytes;
    remaining_ -= bytes;
    return true;
  }

  bool skip_string() {
    uint64_t bytes = 0;
    return read(bytes) && skip(bytes);
  }

  bool skip_strings() {
    uint64_t count = 0;
    if (!read(count) || count > remaining_ / sizeof(uint64_t)) {
      return false;
    }
    for (uint64_t index = 0; index < count; ++index) {
      if (!skip_string()) {
        return false;
      }
    }
    return true;
  }

  bool skip_bool() {
    if (sizeof(bool) > remaining_) {
      return false;
    }
    const bool false_value = false;
    const bool true_value = true;
    if (std::memcmp(descriptor_, &false_value, sizeof(bool)) != 0 &&
        std::memcmp(descriptor_, &true_value, sizeof(bool)) != 0) {
      return false;
    }
    return skip(sizeof(bool));
  }

  bool skip_generation_params() {
    constexpr uint64_t before_seed_is_set_bytes =
        6 * sizeof(int32_t) + 6 * sizeof(float) + 2 * sizeof(uint32_t) +
        sizeof(int64_t) + sizeof(double);
    return skip(before_seed_is_set_bytes) && skip_bool() &&
           skip(sizeof(int32_t)) && skip_bool() &&
           skip(3 * sizeof(int32_t) + sizeof(double) + sizeof(int32_t)) &&
           skip_bool() && skip(sizeof(int32_t)) && skip_string() &&
           skip_bool() && skip(sizeof(uint64_t));
  }

  bool skip_named_tensors(bool has_modality) {
    uint64_t count = 0;
    if (!read(count) || count > remaining_ / (2 * sizeof(uint64_t))) {
      return false;
    }
    for (uint64_t index = 0; index < count; ++index) {
      if (!skip_string() || (has_modality && !skip_string()) ||
          !skip_tensor() || !skip_tensor_parameters()) {
        return false;
      }
    }
    return true;
  }

  bool skip_tensor() {
    uint64_t dimensions = 0;
    if (!read(dimensions) || dimensions > 64 ||
        dimensions > remaining_ / sizeof(int64_t)) {
      return false;
    }
    if (dimensions == 0) {
      return true;
    }
    uint64_t elements = 1;
    for (uint64_t index = 0; index < dimensions; ++index) {
      int64_t dimension = 0;
      if (!read(dimension) || dimension < 0 ||
          (elements != 0 &&
           static_cast<uint64_t>(dimension) >
               std::numeric_limits<uint64_t>::max() / elements)) {
        return false;
      }
      elements *= static_cast<uint64_t>(dimension);
    }
    int8_t dtype = 0;
    uint64_t bytes = 0;
    if (!read(dtype) || dtype < 0 ||
        dtype >= static_cast<int8_t>(torch::ScalarType::Undefined) ||
        !read(bytes)) {
      return false;
    }
    const torch::ScalarType scalar_type = static_cast<torch::ScalarType>(dtype);
    // Quantized and packed types require storage metadata absent from this
    // descriptor. Ordinary dense types follow the installed Torch type set.
    if (!torch::isIntegralType(scalar_type, /*includeBool=*/true) &&
        !torch::isFloatingType(scalar_type) &&
        !torch::isComplexType(scalar_type)) {
      return false;
    }
    const uint64_t element_bytes = torch::elementSize(scalar_type);
    if (elements > std::numeric_limits<uint64_t>::max() / element_bytes ||
        bytes != elements * element_bytes || bytes > arena_remaining_) {
      return false;
    }
    const uint64_t aligned_bytes = get_aligned_tensor_arena_bytes(bytes);
    if (aligned_bytes > arena_remaining_) {
      return false;
    }
    arena_remaining_ -= aligned_bytes;
    return true;
  }

  bool skip_tensor_parameters() {
    uint64_t parameter_count = 0;
    if (!read(parameter_count) ||
        parameter_count > remaining_ / (sizeof(uint64_t) + sizeof(uint8_t))) {
      return false;
    }
    for (uint64_t index = 0; index < parameter_count; ++index) {
      if (!skip_string()) {
        return false;
      }
      uint8_t raw_type = 0;
      if (!read(raw_type)) {
        return false;
      }
      switch (static_cast<RawTensorParameterType>(raw_type)) {
        case RawTensorParameterType::BOOL:
          if (!skip_bool()) {
            return false;
          }
          break;
        case RawTensorParameterType::INT64:
        case RawTensorParameterType::DOUBLE:
        case RawTensorParameterType::UINT64:
          if (!skip(sizeof(uint64_t))) {
            return false;
          }
          break;
        case RawTensorParameterType::STRING:
          if (!skip_string()) {
            return false;
          }
          break;
        case RawTensorParameterType::INT64_VECTOR: {
          uint64_t value_count = 0;
          if (!read(value_count) ||
              value_count > remaining_ / sizeof(int64_t) ||
              !skip(value_count * sizeof(int64_t))) {
            return false;
          }
          break;
        }
        default:
          return false;
      }
    }
    return true;
  }

  const char* descriptor_;
  uint64_t remaining_;
  uint64_t arena_remaining_;
};

bool deserialize_dit_input_payload(std::string_view payload,
                                   DiTForwardInput& input) {
  RawInputLayoutHeader layout;
  if (!read_input_layout(payload.data(), payload.size(), layout) ||
      layout.domain != PackedInputDomain::DIT) {
    return false;
  }
  DiTDescriptorValidator validator(payload.data() + kPackedInputHeaderBytes,
                                   layout.descriptor_bytes,
                                   layout.tensor_arena_bytes);
  if (!validator.validate()) {
    return false;
  }
  ReadContext context{payload.data() + kPackedInputHeaderBytes,
                      payload.data() + layout.tensor_arena_offset};
  DiTForwardInput decoded;
  // Source storage is independent of RPC protobuf and SHM segment lifetimes.
  read_dit_forward_input(context, decoded, /*stabilize_host_tensors=*/true);
  input = std::move(decoded);
  return true;
}

const char* prepare_device_buffer_session(DeviceBufferSession& session,
                                          ForwardRuntimeState& runtime,
                                          const torch::Device& device,
                                          const char* payload_base,
                                          const RawInputLayoutHeader& layout,
                                          Stream* stream) {
#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA) || \
    defined(USE_MLU)
  const uint64_t payload_size = get_input_layout_size(layout);
  auto& host_input_buffer = runtime.input_host_buffer;
  const bool reuse_pinned_owner =
      host_input_buffer.defined() && host_input_buffer.device().is_cpu() &&
      host_input_buffer.scalar_type() == torch::kUInt8 &&
      host_input_buffer.dim() == 1 && host_input_buffer.is_contiguous() &&
      static_cast<uint64_t>(host_input_buffer.numel()) == payload_size &&
      host_input_buffer.data_ptr() == payload_base &&
      host_input_buffer.is_pinned();
  if (!reuse_pinned_owner) {
    // Raw SHM and unpinned storage still need an owned pinned staging copy.
    // Keep the previous owner alive until the payload copy finishes.
    torch::Tensor staging_buffer =
        torch::empty({static_cast<int64_t>(payload_size)},
                     torch::TensorOptions()
                         .dtype(torch::kUInt8)
                         .device(torch::kCPU)
                         .pinned_memory(/*pinned_memory=*/true));
    std::memcpy(staging_buffer.data_ptr(), payload_base, payload_size);
    host_input_buffer = std::move(staging_buffer);
  }
  auto device_options =
      torch::TensorOptions().dtype(torch::kUInt8).device(device);

  if (stream != nullptr) {
#if defined(USE_NPU)
    auto& capture_lock =
        ::xllm::npu::DeviceCaptureLock::get_instance().get_lock(device.index());
    session.capture_lock_guard.emplace(capture_lock);
#elif defined(USE_CUDA) || defined(USE_MUSA)
    if (::xllm::ExecutionConfig::get_instance().enable_graph()) {
      auto& replay_lock =
          ::xllm::cuda::DeviceCaptureLock::get_instance().get_read_lock(
              device.index());
      session.capture_lock_guard.emplace(replay_lock);
    }
#endif
    c10::StreamGuard stream_guard = stream->set_stream_guard();
    runtime.device_input_buffer =
        safe_to(host_input_buffer, device_options, /*non_blocking=*/true);
  } else {
    // The NPU worker already guards the prepare stream. The input owns the
    // pinned storage, so enqueue the copy without draining that stream.
    runtime.device_input_buffer = safe_to(
        host_input_buffer, device_options, /*non_blocking=*/Platform::is_npu());
  }

  session.owner_buffer = runtime.device_input_buffer;
  session.device_cursor =
      static_cast<const char*>(runtime.device_input_buffer.data_ptr()) +
      layout.tensor_arena_offset;
  return static_cast<const char*>(host_input_buffer.data_ptr());
#else
  (void)session;
  (void)runtime;
  (void)device;
  (void)layout;
  (void)stream;
  return payload_base;
#endif
}

inline void deserialize_forward_input_payload(
    const char* payload_base,
    const RawInputLayoutHeader& layout,
    ForwardInput& forward_input,
    const torch::Device& device,
    Stream* stream,
    bool materialize_device_buffer) {
  DeviceBufferSession device_session;
  auto& runtime = forward_input.runtime;
  const char* host_payload =
      materialize_device_buffer
          ? prepare_device_buffer_session(
                device_session, runtime, device, payload_base, layout, stream)
          : payload_base;
  const char* descriptor_base = host_payload + kPackedInputHeaderBytes;
  const char* tensor_arena_read_base =
      host_payload + layout.tensor_arena_offset;
  ReadContext context{descriptor_base, tensor_arena_read_base, &device_session};

  read_tensor_and_host(
      context, forward_input.token_ids, forward_input.token_ids_host, stream);
  read_tensor_and_host(
      context, forward_input.positions, forward_input.positions_host, stream);

  // Presence identifies VLM even when this decode step has no visual payload.
  auto& input_params = forward_input.input_params;
  forward_input.set_multimodal(layout.domain == PackedInputDomain::VLM);
  int32_t batch_forward_type;
  read_data(context, batch_forward_type);
  input_params.meta.batch_forward_type = BatchForwardType(batch_forward_type);
  read_data(context, input_params.meta.num_sequences);
  read_data(context, input_params.meta.kv_max_seq_len);
  read_data(context, input_params.meta.batch_id);
  read_data(context, input_params.meta.requires_host_restore);
  uint64_t writeback_count;
  read_data(context, writeback_count);
  input_params.meta.host_writeback.resize(writeback_count);
  for (auto& block : input_params.meta.host_writeback) {
    read_data(context, block.device_block);
    read_data(context, block.host_block);
    read_data(context, block.type);
  }
  read_data(context, input_params.meta.is_graph_warmup);
  bool has_execution_batch;
  read_data(context, has_execution_batch);
  if (has_execution_batch) {
    read_vector(context, input_params.meta.is_prefilling_.emplace());
  }
  auto& swa_replay = input_params.meta.swa_replay;
  read_vector(context, swa_replay.encoder_starts);
  read_vector(context, swa_replay.encoder_ends);
  read_vector(context, swa_replay.engram_history);
  read_vector(context, swa_replay.decoder_starts);
  read_tensor_and_vector(context,
                         input_params.attention.device.q_cu_seq_lens,
                         input_params.attention.host.q_cu_seq_lens,
                         stream);
  CHECK(input_params.attention.device.q_cu_seq_lens.defined());
  CHECK_EQ(input_params.attention.host.q_cu_seq_lens.at(/*pos=*/0), 0);
  input_params.meta.q_max_seq_len =
      util::max_query_len(input_params.attention.host.q_cu_seq_lens);
  read_tensor_and_vector(context,
                         input_params.attention.device.kv_seq_lens,
                         input_params.attention.host.kv_seq_lens,
                         stream);
#if defined(USE_MUSA)
  torch::Tensor paged_kv_indptr_host;
  torch::Tensor paged_kv_indices_host;
  torch::Tensor paged_kv_last_page_len_host;
  read_tensor_and_host(context,
                       input_params.attention.device.paged_kv_indptr,
                       paged_kv_indptr_host,
                       stream);
  read_tensor_and_host(context,
                       input_params.attention.device.paged_kv_indices,
                       paged_kv_indices_host,
                       stream);
  read_tensor_and_host(context,
                       input_params.attention.device.paged_kv_last_page_len,
                       paged_kv_last_page_len_host,
                       stream);
  auto attn_metadata = std::make_shared<layer::AttentionMetadata>();
  attn_metadata->fa3_metadata.paged_kv_indptr_host = paged_kv_indptr_host;
  attn_metadata->fa3_metadata.paged_kv_indices_host = paged_kv_indices_host;
  attn_metadata->fa3_metadata.paged_kv_last_page_len_host =
      paged_kv_last_page_len_host;
  input_params.attn_metadata = std::move(attn_metadata);
#else
  read_tensor(context, input_params.attention.device.paged_kv_indptr, stream);
  read_tensor(context, input_params.attention.device.paged_kv_indices, stream);
  read_tensor(
      context, input_params.attention.device.paged_kv_last_page_len, stream);
#endif
  read_tensor(context, input_params.embedding.input_embedding, stream);
  read_vector(context, input_params.parallel.dp_global_token_nums);
  read_vector(context, input_params.parallel.dp_global_sequence_nums);
  read_vector(context, input_params.parallel.raw_dp_global_token_nums);
  read_vector(context, input_params.parallel.decoder_replay_dp_token_counts);
  read_vector(context, input_params.parallel.dp_global_kv_max_seq_lens);
  read_vector(context, input_params.parallel.dp_is_decode);
  read_vector(context, input_params.embedding.embedding_ids);
  auto& embedding = input_params.embedding;
  read_vector(context, embedding.linear_state_ids);
  read_vector(context, embedding.linear_state_read_ids);
  const int32_t num_sequences = input_params.meta.num_sequences;
  if (num_sequences <= 0) {
    embedding.linear_state_ids.clear();
    embedding.linear_state_read_ids.clear();
  } else if (embedding.linear_state_ids.empty()) {
    embedding.linear_state_ids.assign(num_sequences, /*value=*/-1);
  } else {
    CHECK_EQ(embedding.linear_state_ids.size(),
             static_cast<size_t>(num_sequences))
        << "linear_state_ids must align with packed sequence rows";
  }
  embedding.linear_state_indices = torch::Tensor();
  embedding.linear_state_read_indices = torch::Tensor();
  if (materialize_device_buffer) {
    std::tie(embedding.linear_state_indices,
             embedding.linear_state_read_indices) =
        embedding.materialize_linear_state_indices(device);
  }
  read_string_vector(context, input_params.embedding.request_ids);
  read_vector(context, input_params.embedding.linear_state_slot_rows);
  read_vector(context, input_params.embedding.full_block_slot_rows);
  read_vector(context, input_params.embedding.full_block_lease_epochs);
  read_vector(context, input_params.embedding.extra_token_ids);
  read_vector(context, input_params.embedding.mtp_bootstrap_row_idxes);
  read_tensor(context, input_params.embedding.mtp_bootstrap_embeddings, stream);
  if (forward_input.mm_data_) {
    read_mm_batch_data(context, *forward_input.mm_data_);
    read_vector_tensor(context, input_params.embedding.deep_stacks_, stream);
  }
  read_tensor_and_vector(context,
                         input_params.attention.device.kv_cache_tokens_nums,
                         input_params.attention.host.kv_cache_tokens_nums,
                         stream);

  // sampling_params
  uint64_t logits_indices_size;
  read_data(context, logits_indices_size);
  if (logits_indices_size > 0) {
    auto& sampling_params = forward_input.sampling_params;
    read_tensor(context, sampling_params.logits_indices(), stream);
    read_tensor(context, sampling_params.filter_bitmask(), stream);
    read_tensor(context, sampling_params.frequency_penalties(), stream);
    read_tensor(context, sampling_params.presence_penalties(), stream);
    read_tensor(context, sampling_params.repetition_penalties(), stream);
    read_tensor(context, sampling_params.temperatures(), stream);
    read_tensor(context, sampling_params.top_p(), stream);
    read_tensor(context, sampling_params.min_p(), stream);
    read_tensor(context, sampling_params.logits_bias(), stream);
    read_tensor(context, sampling_params.min_token_positions(), stream);
    read_tensor(context, sampling_params.min_tokens_remaining(), stream);
    read_tensor(context, sampling_params.min_token_ids(), stream);
    read_tensor(context, sampling_params.seeds(), stream);
    read_tensor(context, sampling_params.seed_offsets(), stream);
    read_tensor(context, sampling_params.bad_words(), stream);
    read_tensor(context, sampling_params.bad_word_suffix(), stream);
    read_tensor(context, sampling_params.prefix_tokens(), stream);

    read_tensor(context, sampling_params.top_k(), stream);
    read_tensor(context, sampling_params.unique_token_ids(), stream);
    read_tensor(context, sampling_params.unique_token_counts(), stream);
    read_tensor(context, sampling_params.unique_token_ids_lens(), stream);
    read_tensor(context, sampling_params.do_sample(), stream);
    read_data(context, sampling_params.sampling_mode());
    read_data(context, sampling_params.logprobs());
    read_data(context, sampling_params.is_embeddings());
    read_data(context, sampling_params.max_top_logprobs());
  } else {
    forward_input.sampling_params = SamplingParameters{};
  }
  const auto sample_count =
      static_cast<int32_t>(forward_input.sampling_params.num_sample_seqs());
  CHECK(forward_input.input_host_sample_count == kUnknownPackedSampleCount ||
        forward_input.input_host_sample_count == sample_count)
      << "Packed sample count does not match the sampling sequence count";
  forward_input.input_host_sample_count = sample_count;
  read_string_vector(context, forward_input.sample_sequence_ids);
  read_vector(context, forward_input.sample_prior_output_rows);
  read_json_object_state_snapshots(context,
                                   forward_input.json_object_state_snapshots);

  // Keep transfer/eplb host-materialized, but continue advancing the
  // device cursor when a contiguous device buffer is active.
  uint64_t transfer_count;
  read_data(context, transfer_count);
  forward_input.transfer_kv_infos.resize(transfer_count);
  for (auto& transfer : forward_input.transfer_kv_infos) {
    read_transfer_kv_info(context, transfer);
  }
  read_eplb_info(context, forward_input.input_params.expert.eplb_info);
  read_tensor(context,
              forward_input.input_params.expert.eplb_decode_token_mask,
              stream);

  read_tensor_and_vector(context,
                         input_params.attention.device.new_cache_slots,
                         input_params.attention.host.new_cache_slots,
                         stream);
  read_tensor_and_host(context,
                       input_params.attention.device.block_tables,
                       input_params.attention.host.block_tables,
                       stream);
  read_tensor_and_host(context,
                       input_params.attention.device.shared_full_block_table,
                       input_params.attention.host.shared_full_block_table,
                       stream);
  read_tensor_and_host(context,
                       input_params.attention.device.shared_full_slot_mapping,
                       input_params.attention.host.shared_full_slot_mapping,
                       stream);
  read_data(context, input_params.attention.host.shared_full_read_padding_page);
  int32_t manager_num = 0;
  read_data(context, manager_num);
  CHECK_GE(manager_num, 0) << "multi_block_tables manager num is invalid.";
  input_params.multi_block_tables.clear();
  input_params.multi_block_tables.reserve(static_cast<size_t>(manager_num));
  for (int32_t i = 0; i < manager_num; ++i) {
    torch::Tensor manager_table;
    read_tensor(context,
                manager_table,
                /*stream=*/nullptr,
                /*force_host_materialize=*/true);
    // Keep the table independent of the shared buffer across overlapping steps.
    // Graph replay uploads request tables directly. A pageable clone makes
    // even a non-blocking H2D copy wait for the preceding draft graph on NPU.
    const bool pin_table = device.is_privateuseone() &&
                           input_params.meta.is_prefilling_.has_value() &&
                           input_params.meta.num_sequences > 0;
    auto& table =
        input_params.multi_block_tables.emplace_back(torch::empty_like(
            manager_table, manager_table.options().pinned_memory(pin_table)));
    table.copy_(manager_table);
  }
  CHECK_EQ(context.descriptor_cursor, descriptor_base + layout.descriptor_bytes)
      << "forward input descriptor was not consumed exactly";
  CHECK_EQ(context.tensor_cursor,
           tensor_arena_read_base + layout.tensor_arena_bytes)
      << "forward input tensor arena was not consumed exactly";

  const bool device_tensors_ready = has_device_buffer(context);
  if (device_tensors_ready && stream != nullptr) {
    CHECK_EQ(stream->synchronize(), 0)
        << "failed to synchronize the packed input device copy";
  }
  runtime.input_host_buffer_has_layout = true;
  runtime.device_tensors_ready = device_tensors_ready;
}

bool input_layout_fits(const RawInputLayoutHeader& layout,
                       size_t segment_size) {
  constexpr uint64_t kOverhead = sizeof(uint64_t);
  return segment_size >= kOverhead &&
         layout.tensor_arena_offset <= segment_size - kOverhead &&
         layout.tensor_arena_bytes <=
             segment_size - kOverhead - layout.tensor_arena_offset;
}

bool packed_proto_to_forward_input_impl(
    const proto::PackedForwardInput& packed_forward_input,
    ForwardInput& forward_input,
    const butil::IOBuf* attachment = nullptr) {
  const std::string& payload = packed_forward_input.payload();
  if (attachment != nullptr && !payload.empty()) {
    return false;
  }
  // Validate the fixed header before allocating the final host owner.
  char header[kPackedInputHeaderBytes];
  const size_t payload_size =
      attachment != nullptr ? attachment->size() : payload.size();
  const char* header_data = payload.data();
  if (attachment != nullptr) {
    if (payload_size < sizeof(header) ||
        attachment->copy_to(header, sizeof(header)) != sizeof(header)) {
      return false;
    }
    header_data = header;
  }
  RawInputLayoutHeader layout;
  if (!read_token_input_layout(header_data, payload_size, layout)) {
    return false;
  }
  int32_t sample_count = kUnknownPackedSampleCount;
  if (packed_forward_input.has_sample_count()) {
    sample_count = packed_forward_input.sample_count();
    if (sample_count < 0 || static_cast<uint64_t>(sample_count) >
                                layout.tensor_arena_bytes / sizeof(int32_t)) {
      return false;
    }
  }

  bool use_pinned_memory = false;
#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA) || \
    defined(USE_MLU)
  use_pinned_memory =
      ExecutionConfig::get_instance().use_contiguous_input_buffer();
#endif
  auto host_buffer =
      torch::empty({static_cast<int64_t>(payload_size)},
                   torch::TensorOptions()
                       .dtype(torch::kUInt8)
                       .device(torch::kCPU)
                       // Contiguous device preparation reuses an owned pinned
                       // payload; ordinary host decoding stays pageable.
                       .pinned_memory(use_pinned_memory));
  void* destination = host_buffer.data_ptr();
  if (attachment != nullptr) {
    if (attachment->copy_to(destination, payload_size) != payload_size) {
      return false;
    }
  } else {
    std::memcpy(destination, payload.data(), payload_size);
  }
  forward_input.set_multimodal(layout.domain == PackedInputDomain::VLM);
  forward_input.runtime.input_host_buffer = std::move(host_buffer);
  forward_input.runtime.input_host_buffer_has_layout = true;
  forward_input.runtime.device_tensors_ready = false;
  forward_input.input_host_sample_count = sample_count;
  return true;
}

template <typename Value>
void write_output_values(char*& buffer, const Value* values, uint64_t count) {
  write_data(buffer, count);
  if (count > 0) {
    const uint64_t bytes = count * sizeof(Value);
    std::memcpy(buffer, values, bytes);
    buffer += bytes;
  }
}

void write_json_object_errors(
    char*& buffer,
    const std::vector<JsonObjectOutputError>& errors) {
  write_data(buffer, static_cast<uint64_t>(errors.size()));
  for (const JsonObjectOutputError& error : errors) {
    write_string(buffer, error.sample_sequence_id);
    write_string(buffer, error.message);
  }
}

const torch::Tensor& choose_host_or_device_tensor(
    const torch::Tensor& host_tensor,
    const torch::Tensor& device_tensor) {
  if (host_tensor.defined()) {
    return host_tensor;
  }
  return device_tensor;
}

#if defined(USE_MUSA)
const torch::Tensor& choose_paged_kv_host_or_device_tensor(
    const torch::Tensor& host_tensor,
    const torch::Tensor& device_tensor) {
  if (!host_tensor.defined() || !host_tensor.device().is_cpu() ||
      host_tensor.scalar_type() != torch::kInt32) {
    return device_tensor;
  }
  if (device_tensor.defined() &&
      (device_tensor.scalar_type() != torch::kInt32 ||
       device_tensor.sizes() != host_tensor.sizes())) {
    return device_tensor;
  }
  return host_tensor;
}
#endif

void write_host_vector_or_tensor(RawInputSerializeContext& context,
                                 const std::vector<int32_t>& host_values,
                                 const torch::Tensor& tensor) {
  if (!host_values.empty()) {
    write_vector_to_tensor(context, host_values);
    return;
  }
  write_tensor(context, tensor);
}

inline void serialize_forward_input_sections(
    const ForwardInput& input,
    RawInputSerializeContext& context) {
  write_tensor(context, input.host_token_ids());
  write_tensor(context, input.host_positions());

  const auto& input_params = input.input_params;
  write_data(context.descriptor, input_params.meta.batch_forward_type.value());
  write_data(context.descriptor, input_params.meta.num_sequences);
  write_data(context.descriptor, input_params.meta.kv_max_seq_len);
  write_data(context.descriptor, input_params.meta.batch_id);
  write_data(context.descriptor, input_params.meta.requires_host_restore);
  write_data(context.descriptor,
             static_cast<uint64_t>(input_params.meta.host_writeback.size()));
  for (const auto& block : input_params.meta.host_writeback) {
    write_data(context.descriptor, block.device_block);
    write_data(context.descriptor, block.host_block);
    write_data(context.descriptor, block.type);
  }
  write_data(context.descriptor, input_params.meta.is_graph_warmup);
  const auto& is_prefilling = input_params.meta.is_prefilling_;
  write_data(context.descriptor, is_prefilling.has_value());
  if (is_prefilling) {
    write_vector(context.descriptor, *is_prefilling);
  }
  const auto& swa_replay = input_params.meta.swa_replay;
  write_vector(context.descriptor, swa_replay.encoder_starts);
  write_vector(context.descriptor, swa_replay.encoder_ends);
  write_vector(context.descriptor, swa_replay.engram_history);
  write_vector(context.descriptor, swa_replay.decoder_starts);

  write_vector_to_tensor(context, input_params.attention.host.q_cu_seq_lens);
  write_host_vector_or_tensor(context,
                              input_params.attention.host.kv_seq_lens,
                              input_params.attention.device.kv_seq_lens);
#if defined(USE_MUSA)
  const layer::Fa3AttentionMetadata* fa3_metadata = nullptr;
  if (input_params.attn_metadata != nullptr) {
    fa3_metadata = &input_params.attn_metadata->fa3_metadata;
  }
  const torch::Tensor paged_kv_indptr_host =
      fa3_metadata == nullptr ? torch::Tensor()
                              : fa3_metadata->paged_kv_indptr_host;
  const torch::Tensor paged_kv_indices_host =
      fa3_metadata == nullptr ? torch::Tensor()
                              : fa3_metadata->paged_kv_indices_host;
  const torch::Tensor paged_kv_last_page_len_host =
      fa3_metadata == nullptr ? torch::Tensor()
                              : fa3_metadata->paged_kv_last_page_len_host;
  write_tensor(
      context,
      choose_paged_kv_host_or_device_tensor(
          paged_kv_indptr_host, input_params.attention.device.paged_kv_indptr));
  write_tensor(context,
               choose_paged_kv_host_or_device_tensor(
                   paged_kv_indices_host,
                   input_params.attention.device.paged_kv_indices));
  write_tensor(context,
               choose_paged_kv_host_or_device_tensor(
                   paged_kv_last_page_len_host,
                   input_params.attention.device.paged_kv_last_page_len));
#else
  write_tensor(context, input_params.attention.device.paged_kv_indptr);
  write_tensor(context, input_params.attention.device.paged_kv_indices);
  write_tensor(context, input_params.attention.device.paged_kv_last_page_len);
#endif
  write_tensor(context, input_params.embedding.input_embedding);
  write_vector(context.descriptor, input_params.parallel.dp_global_token_nums);
  write_vector(context.descriptor,
               input_params.parallel.dp_global_sequence_nums);
  write_vector(context.descriptor,
               input_params.parallel.raw_dp_global_token_nums);
  write_vector(context.descriptor,
               input_params.parallel.decoder_replay_dp_token_counts);
  write_vector(context.descriptor,
               input_params.parallel.dp_global_kv_max_seq_lens);
  write_vector(context.descriptor, input_params.parallel.dp_is_decode);
  write_vector(context.descriptor, input_params.embedding.embedding_ids);
  write_vector(context.descriptor, input_params.embedding.linear_state_ids);
  write_vector(context.descriptor,
               input_params.embedding.linear_state_read_ids);
  write_string_vector(context.descriptor, input_params.embedding.request_ids);
  write_vector(context.descriptor,
               input_params.embedding.linear_state_slot_rows);
  write_vector(context.descriptor, input_params.embedding.full_block_slot_rows);
  write_vector(context.descriptor,
               input_params.embedding.full_block_lease_epochs);
  write_vector(context.descriptor, input_params.embedding.extra_token_ids);
  write_vector(context.descriptor,
               input_params.embedding.mtp_bootstrap_row_idxes);
  write_tensor(context, input_params.embedding.mtp_bootstrap_embeddings);
  if (input.mm_data_) {
    write_mm_batch_data(context, *input.mm_data_);
    write_vector_tensor(context, input_params.embedding.deep_stacks_);
  }
  write_host_vector_or_tensor(
      context,
      input_params.attention.host.kv_cache_tokens_nums,
      input_params.attention.device.kv_cache_tokens_nums);

  const SamplingParameters& sampling_params = input.sampling_params;
  const uint64_t logits_indices_size =
      static_cast<uint64_t>(sampling_params.num_sample_seqs());
  write_data(context.descriptor, logits_indices_size);
  if (logits_indices_size > 0) {
    write_tensor(context, sampling_params.logits_indices());
    write_tensor(context, sampling_params.filter_bitmask());
    write_tensor(context, sampling_params.frequency_penalties());
    write_tensor(context, sampling_params.presence_penalties());
    write_tensor(context, sampling_params.repetition_penalties());
    write_tensor(context, sampling_params.temperatures());
    write_tensor(context, sampling_params.top_p());
    write_tensor(context, sampling_params.min_p());
    write_tensor(context, sampling_params.logits_bias());
    write_tensor(context, sampling_params.min_token_positions());
    write_tensor(context, sampling_params.min_tokens_remaining());
    write_tensor(context, sampling_params.min_token_ids());
    write_tensor(context, sampling_params.seeds());
    write_tensor(context, sampling_params.seed_offsets());
    write_tensor(context, sampling_params.bad_words());
    write_tensor(context, sampling_params.bad_word_suffix());
    write_tensor(context, sampling_params.prefix_tokens());

    write_tensor(context, sampling_params.top_k());
    write_tensor(context, sampling_params.unique_token_ids());
    write_tensor(context, sampling_params.unique_token_counts());
    write_tensor(context, sampling_params.unique_token_ids_lens());
    write_tensor(context, sampling_params.do_sample());
    write_data(context.descriptor, sampling_params.sampling_mode());
    write_data(context.descriptor, sampling_params.logprobs());
    write_data(context.descriptor, sampling_params.is_embeddings());
    write_data(context.descriptor, sampling_params.max_top_logprobs());
  }

  write_string_vector(context.descriptor, input.sample_sequence_ids);
  write_vector(context.descriptor, input.sample_prior_output_rows);
  write_json_object_state_snapshots(context.descriptor,
                                    input.json_object_state_snapshots);

  write_data(context.descriptor,
             static_cast<uint64_t>(input.transfer_kv_infos.size()));
  for (const auto& transfer : input.transfer_kv_infos) {
    write_transfer_kv_info(context, transfer);
  }
  write_eplb_info(context, input_params.expert.eplb_info);
  write_tensor(context, input_params.expert.eplb_decode_token_mask);

  write_host_vector_or_tensor(context,
                              input_params.attention.host.new_cache_slots,
                              input_params.attention.device.new_cache_slots);
  write_tensor(
      context,
      choose_host_or_device_tensor(input_params.attention.host.block_tables,
                                   input_params.attention.device.block_tables));
  write_tensor(context,
               choose_host_or_device_tensor(
                   input_params.attention.host.shared_full_block_table,
                   input_params.attention.device.shared_full_block_table));
  write_tensor(context,
               choose_host_or_device_tensor(
                   input_params.attention.host.shared_full_slot_mapping,
                   input_params.attention.device.shared_full_slot_mapping));
  write_data(context.descriptor,
             input_params.attention.host.shared_full_read_padding_page);
  write_data(context.descriptor,
             static_cast<int32_t>(input_params.multi_block_tables.size()));
  for (const auto& manager_table : input_params.multi_block_tables) {
    write_tensor(context, manager_table);
  }
}

inline void write_input_layout(char*& buffer,
                               const RawInputLayoutHeader& layout) {
  write_data(buffer, kPackedInputMagic);
  write_data(buffer, packed_input_schema_version(layout.domain));
  write_data(buffer, static_cast<uint8_t>(layout.domain));
  write_data(buffer, static_cast<uint8_t>(0));
  write_data(buffer, kPackedInputHeaderBytes);
  write_data(buffer, layout.descriptor_bytes);
  write_data(buffer, layout.tensor_arena_offset);
  write_data(buffer, layout.tensor_arena_bytes);
}

template <typename Input>
RawInputLayoutHeader calculate_input_layout(const Input& input) {
  RawInputSerializeContext context;
  serialize_forward_input_sections(input, context);
  auto domain = PackedInputDomain::DIT;
  if constexpr (std::is_same_v<Input, ForwardInput>) {
    domain = input.uses_vlm_transport() ? PackedInputDomain::VLM
                                        : PackedInputDomain::LLM;
  }
  return RawInputLayoutHeader{
      context.descriptor.size,
      get_aligned_tensor_arena_bytes(kPackedInputHeaderBytes +
                                     context.descriptor.size),
      context.tensor_arena.size,
      domain};
}

template <typename Input>
void serialize_forward_input(const Input& input,
                             const RawInputLayoutHeader& layout,
                             char* payload) {
  char* descriptor = payload;
  write_input_layout(descriptor, layout);
  char* arena = payload + layout.tensor_arena_offset;
  RawInputSerializeContext context{{descriptor, 0}, {arena, 0}};
  serialize_forward_input_sections(input, context);
  CHECK_EQ(context.descriptor.size, layout.descriptor_bytes)
      << "forward input descriptor size mismatch";
  CHECK_EQ(context.tensor_arena.size, layout.tensor_arena_bytes)
      << "forward input tensor arena size mismatch";

  char* descriptor_end = descriptor + layout.descriptor_bytes;
  std::fill(descriptor_end, arena, /*value=*/'\0');
}

bool valid_host_output_tensor(const torch::Tensor& tensor,
                              torch::ScalarType dtype) {
  return !tensor.defined() ||
         (tensor.device().is_cpu() && tensor.is_contiguous() &&
          tensor.scalar_type() == dtype);
}

bool valid_dense_output_tensor(const torch::Tensor& tensor) {
  if (!tensor.defined() || !tensor.device().is_cpu() ||
      !tensor.is_contiguous() || tensor.dim() == 0 || tensor.dim() > 64) {
    return false;
  }
  const torch::ScalarType dtype = tensor.scalar_type();
  return torch::isIntegralType(dtype, /*includeBool=*/true) ||
         torch::isFloatingType(dtype) || torch::isComplexType(dtype);
}

// Bounds and ownership are transport concerns shared by the independent output
// readers. Tensor payloads must outlive reuse or destruction of the SHM
// segment.
class PackedOutputReader final {
 public:
  PackedOutputReader(const char* cursor, uint64_t remaining)
      : cursor_(cursor), remaining_(remaining) {}

  template <typename T>
  bool read(T& value) {
    if (sizeof(T) > remaining_) {
      return false;
    }
    std::memcpy(&value, cursor_, sizeof(T));
    advance(sizeof(T));
    return true;
  }

  bool read_bool(bool& value) {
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

  bool read_string(std::string& value) {
    uint64_t bytes = 0;
    if (!read(bytes) || bytes > remaining_) {
      return false;
    }
    value.assign(cursor_, bytes);
    advance(bytes);
    return true;
  }

  bool read_tensor(torch::Tensor& tensor) {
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
          (elements != 0 &&
           static_cast<uint64_t>(dimension) >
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
    const torch::ScalarType dtype =
        static_cast<torch::ScalarType>(encoded_dtype);
    if (!torch::isIntegralType(dtype, /*includeBool=*/true) &&
        !torch::isFloatingType(dtype) && !torch::isComplexType(dtype)) {
      return false;
    }
    const uint64_t element_bytes = torch::elementSize(dtype);
    if (elements > std::numeric_limits<uint64_t>::max() / element_bytes ||
        bytes != elements * element_bytes || bytes > remaining_) {
      return false;
    }
    tensor = torch::empty(
        shape, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
    if (bytes > 0) {
      std::memcpy(tensor.data_ptr(), cursor_, bytes);
      advance(bytes);
    }
    return true;
  }

  bool read_tensors(std::vector<torch::Tensor>& tensors) {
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

 private:
  void advance(uint64_t bytes) {
    cursor_ += bytes;
    remaining_ -= bytes;
  }

  const char* cursor_;
  uint64_t remaining_;
};

bool read_raw_token(PackedOutputReader& reader, RawToken& token) {
  bool has_logprob = false;
  if (!reader.read(token.id) || !reader.read_bool(has_logprob)) {
    return false;
  }
  if (has_logprob) {
    float logprob = 0;
    if (!reader.read(logprob)) {
      return false;
    }
    token.logprob = logprob;
  }
  return reader.read_vector(token.top_tokens) &&
         reader.read_vector(token.top_logprobs) &&
         token.top_tokens.size() == token.top_logprobs.size() &&
         reader.read_vector(token.embeddings);
}

bool read_embedding_output_metadata(PackedOutputReader& reader,
                                    EmbeddingOutputMetadata& metadata) {
  uint64_t count = 0;
  constexpr uint64_t kMinimumEntryBytes = 2 * sizeof(uint64_t);
  if (!reader.read_count(count, kMinimumEntryBytes)) {
    return false;
  }
  metadata.reserve(count);
  for (uint64_t index = 0; index < count; ++index) {
    std::string name;
    torch::Tensor tensor;
    if (!reader.read_string(name) || !reader.read_tensor(tensor)) {
      return false;
    }
    metadata.emplace(std::move(name), std::move(tensor));
  }
  return true;
}

bool read_raw_sample_output(PackedOutputReader& reader,
                            RawSampleOutput& sample) {
  uint64_t token_count = 0;
  constexpr uint64_t kMinimumTokenBytes =
      sizeof(int64_t) + sizeof(bool) + 3 * sizeof(uint64_t);
  if (!reader.read_count(token_count, kMinimumTokenBytes)) {
    return false;
  }
  sample.tokens.resize(token_count);
  for (RawToken& token : sample.tokens) {
    if (!read_raw_token(reader, token)) {
      return false;
    }
  }
  return reader.read_tensors(sample.mm_embeddings) &&
         read_embedding_output_metadata(reader,
                                        sample.mm_embeddings_metadata) &&
         reader.read(
             sample.speculative_token_stats.num_accepted_draft_tokens_) &&
         reader.read(sample.speculative_token_stats.proposed_tokens) &&
         reader.read(sample.speculative_token_stats.verified_rounds);
}

bool read_json_object_errors(PackedOutputReader& reader,
                             std::vector<JsonObjectOutputError>& errors) {
  uint64_t count = 0;
  if (!reader.read_count(count, 2 * sizeof(uint64_t))) {
    return false;
  }
  errors.resize(count);
  for (JsonObjectOutputError& error : errors) {
    if (!reader.read_string(error.sample_sequence_id) ||
        !reader.read_string(error.message)) {
      return false;
    }
  }
  return true;
}

}  // namespace

namespace detail {

bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   ForwardInput& output,
                                   const torch::Device& device,
                                   torch::ScalarType dtype) {
  if (!input.runtime.input_host_buffer.defined() ||
      !input.runtime.input_host_buffer.device().is_cpu() ||
      input.runtime.input_host_buffer.numel() == 0) {
    return false;
  }

  const auto& host_buffer = input.runtime.input_host_buffer;
  RawInputLayoutHeader layout;
  if (!read_token_input_layout(static_cast<const char*>(host_buffer.data_ptr()),
                               host_buffer.numel(),
                               layout)) {
    return false;
  }
  const bool materialize_device_buffer =
      supports_contiguous_input_buffer(device.type()) &&
      ExecutionConfig::get_instance().use_contiguous_input_buffer();
  output = input.clone();
  deserialize_forward_input_payload(
      static_cast<const char*>(output.runtime.input_host_buffer.data_ptr()),
      layout,
      output,
      device,
      /*stream=*/nullptr,
      materialize_device_buffer);
  auto normalize_float_param = [&](torch::Tensor& tensor) {
    if (tensor.defined() && tensor.scalar_type() != dtype) {
      tensor = tensor.to(torch::TensorOptions().device(device).dtype(dtype));
    }
  };
  if (materialize_device_buffer) {
    normalize_float_param(output.sampling_params.frequency_penalties());
    normalize_float_param(output.sampling_params.presence_penalties());
    normalize_float_param(output.sampling_params.repetition_penalties());
    normalize_float_param(output.sampling_params.temperatures());
    normalize_float_param(output.sampling_params.top_p());
    normalize_float_param(output.sampling_params.min_p());

    output.positions = detail::normalize_positions_for_device(output.positions);
    return output.runtime.device_tensors_ready;
  }

  // For devices without contiguous-input-buffer support, unpack to CPU tensors
  // first and fall back to the regular H2D path in ForwardInput::to().
  output.runtime.input_host_buffer_has_layout = false;
  return true;
}

}  // namespace detail

namespace {

bool token_input_to_packed_proto(
    const ForwardInput& input,
    proto::PackedForwardInput* packed_forward_input,
    butil::IOBuf* attachment = nullptr) {
  CHECK(packed_forward_input != nullptr);
  if (attachment != nullptr && !attachment->empty()) {
    return false;
  }

  const auto& sampling = input.sampling_params;
  // The packed layout stores the per-sequence fields as flat vectors;
  // anything else (e.g. a reshaped [1, N] view) would serialize with a
  // mismatched shape and corrupt the unpack-side sample count.
  if ((sampling.logits_indices().defined() &&
       sampling.logits_indices().dim() != 1) ||
      (sampling.do_sample().defined() && sampling.do_sample().dim() != 1)) {
    LOG(ERROR) << "Packed sampling fields must be 1-D vectors";
    return false;
  }
  const int64_t num_seqs = sampling.num_sample_seqs();
  if (num_seqs > std::numeric_limits<int32_t>::max()) {
    LOG(ERROR) << "Packed sample count exceeds int32 bounds";
    return false;
  }
  const int32_t sample_count = static_cast<int32_t>(num_seqs);
  const RawInputLayoutHeader layout = calculate_input_layout(input);
  const uint64_t payload_size = get_input_layout_size(layout);
  if (attachment != nullptr) {
    // IOBuf external blocks use a uint32 capacity with reserved overhead.
    if (payload_size > 0xFFFFFFFFULL - 100) {
      return false;
    }
    if (payload_size < kMinBorrowedTensorBytes) {
      auto payload =
          std::make_unique<char[]>(static_cast<size_t>(payload_size));
      serialize_forward_input(input, layout, payload.get());
      if (attachment->append_user_data(
              payload.get(), payload_size, [](void* data) {
                delete[] static_cast<char*>(data);
              }) != 0) {
        return false;
      }
      payload.release();
    } else {
      // Only metadata is contiguous on the sender. Tensor bytes keep their
      // existing storage until the final IOBuf reference is released.
      auto descriptor = std::make_unique<char[]>(
          static_cast<size_t>(layout.tensor_arena_offset));
      char* cursor = descriptor.get();
      write_input_layout(cursor, layout);
      butil::IOBuf encoded;
      if (encoded.append_user_data(
              descriptor.get(), layout.tensor_arena_offset, [](void* data) {
                delete[] static_cast<char*>(data);
              }) != 0) {
        return false;
      }
      descriptor.release();
      RawInputSerializeContext context{{cursor, 0}, {nullptr, 0, &encoded}};
      serialize_forward_input_sections(input, context);
      CHECK_EQ(context.descriptor.size, layout.descriptor_bytes);
      CHECK_EQ(context.tensor_arena.size, layout.tensor_arena_bytes);
      if (!context.tensor_arena.write_ok) {
        return false;
      }
      attachment->swap(encoded);
    }
    packed_forward_input->clear_payload();
  } else {
    std::string payload(static_cast<size_t>(payload_size), '\0');
    serialize_forward_input(input, layout, payload.data());
    packed_forward_input->mutable_payload()->swap(payload);
  }
  packed_forward_input->set_sample_count(sample_count);
  return true;
}

}  // namespace

bool ForwardInput::to_packed_proto(
    proto::PackedForwardInput* packed_forward_input) const {
  return token_input_to_packed_proto(*this, packed_forward_input);
}

bool ForwardInput::from_packed_proto(
    const proto::PackedForwardInput& packed_forward_input) {
  return packed_proto_to_forward_input_impl(packed_forward_input, *this);
}

bool ForwardInput::to_packed_attachment(proto::PackedForwardInput* metadata,
                                        butil::IOBuf& attachment) const {
  return token_input_to_packed_proto(*this, metadata, &attachment);
}

bool ForwardInput::from_packed_attachment(
    const proto::PackedForwardInput& metadata,
    const butil::IOBuf& attachment) {
  return packed_proto_to_forward_input_impl(metadata, *this, &attachment);
}

bool DiTForwardInput::to_packed_proto(
    proto::PackedForwardInput* packed_forward_input) const {
  CHECK(packed_forward_input != nullptr);
  const RawInputLayoutHeader layout = calculate_input_layout(*this);
  std::string payload(get_input_layout_size(layout), '\0');
  serialize_forward_input(*this, layout, payload.data());
  packed_forward_input->mutable_payload()->swap(payload);
  packed_forward_input->clear_sample_count();
  return true;
}

bool DiTForwardInput::from_packed_proto(
    const proto::PackedForwardInput& packed_forward_input) {
  return deserialize_dit_input_payload(packed_forward_input.payload(), *this);
}

bool PackedForwardCodec::can_write_input(const DiTForwardInput& input,
                                         size_t segment_size) {
  return input_layout_fits(calculate_input_layout(input), segment_size);
}

bool PackedForwardCodec::can_write_input(const ForwardInput& input,
                                         size_t segment_size) {
  return input_layout_fits(calculate_input_layout(input), segment_size);
}

template <typename Input>
  requires std::same_as<Input, ForwardInput> ||
           std::same_as<Input, DiTForwardInput>
bool PackedForwardCodec::input_write(const Input& input) {
  const RawInputLayoutHeader layout = calculate_input_layout(input);
  if (!input_layout_fits(layout, static_cast<size_t>(capacity_))) {
    LOG(ERROR) << "Packed input exceeds shared memory segment size, payload: "
               << get_input_layout_size(layout) << ", capacity: " << capacity_;
    [[unlikely]] return false;
  }
  char* cursor = static_cast<char*>(data_);
  write_data(cursor, get_input_layout_size(layout));
  serialize_forward_input(input, layout, cursor);
  return true;
}

template bool PackedForwardCodec::input_write(const ForwardInput&);
template bool PackedForwardCodec::input_write(const DiTForwardInput&);

std::optional<std::string_view> PackedForwardCodec::read_input_payload() const {
  constexpr size_t prefix_size = sizeof(uint64_t);
  const auto capacity = static_cast<size_t>(capacity_);
  if (capacity < prefix_size) {
    return std::nullopt;
  }
  const char* cursor = static_cast<const char*>(data_);
  uint64_t payload_size;
  read_data(cursor, payload_size);
  if (payload_size > capacity - prefix_size) {
    return std::nullopt;
  }
  return std::string_view(cursor, static_cast<size_t>(payload_size));
}

bool PackedForwardCodec::input_read(DiTForwardInput& input) {
  const auto payload = read_input_payload();
  return payload && deserialize_dit_input_payload(*payload, input);
}

bool PackedForwardCodec::input_read(ForwardInput& input,
                                    const torch::Device& device,
                                    InputDeviceMaterializationPolicy policy) {
  const auto payload = read_input_payload();
  if (!payload) {
    return false;
  }
  const char* data_ptr = payload->data();
  RawInputLayoutHeader layout;
  if (!read_token_input_layout(data_ptr, payload->size(), layout)) {
    return false;
  }
  const bool materialize_device_buffer =
      policy == InputDeviceMaterializationPolicy::MATERIALIZE_ON_READ &&
      detail::supports_contiguous_input_buffer(device.type()) &&
      ExecutionConfig::get_instance().use_contiguous_input_buffer();
  if (!materialize_device_buffer) {
    // Without a device-buffer session, tensor views need owned host storage
    // to outlive SHM reuse and unmapping.
    input.runtime.input_host_buffer =
        torch::empty({static_cast<int64_t>(payload->size())},
                     torch::TensorOptions()
                         .dtype(torch::kUInt8)
                         .device(torch::kCPU)
                         .pinned_memory(/*pinned_memory=*/!device.is_cpu()));
    std::memcpy(
        input.runtime.input_host_buffer.data_ptr(), data_ptr, payload->size());
    data_ptr =
        static_cast<const char*>(input.runtime.input_host_buffer.data_ptr());
  }
  input.input_host_sample_count = kUnknownPackedSampleCount;
  deserialize_forward_input_payload(
      data_ptr, layout, input, device, stream_, materialize_device_buffer);

  return true;
}

bool PackedForwardCodec::write_token_output(
    const ForwardOutput& output,
    const std::vector<SpeculativeTokenStats>& speculative_token_stats,
    const char* domain) {
  const SampleOutput& sampled = output.sample_output;
  const torch::Tensor& tokens = sampled.next_tokens;
  const torch::Tensor& embeddings = sampled.embeddings;
  if (!output.dit_forward_output.tensors.empty() ||
      !output.dit_forward_output.audio_tensors.empty() ||
      (tokens.defined() &&
       (!tokens.device().is_cpu() || !tokens.is_contiguous() ||
        (tokens.scalar_type() != torch::kInt32 &&
         tokens.scalar_type() != torch::kInt64) ||
        (tokens.dim() != 1 && tokens.dim() != 2))) ||
      !valid_host_output_tensor(sampled.logprobs, torch::kFloat32) ||
      !valid_host_output_tensor(sampled.top_tokens, torch::kInt64) ||
      !valid_host_output_tensor(sampled.top_logprobs, torch::kFloat32) ||
      !valid_host_output_tensor(embeddings, torch::kFloat32) ||
      !valid_host_output_tensor(output.expert_load_data, torch::kInt64)) {
    LOG(ERROR) << "Invalid " << domain << " shared-memory output tensor layout";
    return false;
  }
  if (sampled.top_tokens.defined() != sampled.top_logprobs.defined() ||
      (sampled.top_tokens.defined() && !sampled.logprobs.defined()) ||
      (sampled.logprobs.defined() &&
       (!tokens.defined() || sampled.logprobs.sizes() != tokens.sizes()))) {
    LOG(ERROR) << "Invalid " << domain << " sampled probability layout";
    return false;
  }
  if (sampled.top_tokens.defined() &&
      (sampled.top_tokens.dim() != tokens.dim() + 1 ||
       sampled.top_tokens.sizes() != sampled.top_logprobs.sizes() ||
       sampled.top_tokens.sizes().slice(/*N=*/0, tokens.dim()) !=
           tokens.sizes())) {
    LOG(ERROR) << "Invalid " << domain << " top-k output layout";
    return false;
  }
  const bool speculative = tokens.defined() && tokens.dim() == 2;
  const int64_t token_columns = speculative ? tokens.size(/*dim=*/1) : 1;
  if (embeddings.defined()) {
    const int64_t expected_rank = speculative ? 3 : 2;
    if (embeddings.dim() != expected_rank || embeddings.numel() == 0 ||
        (tokens.defined() && embeddings.size(0) != tokens.size(0)) ||
        (speculative && embeddings.size(/*dim=*/1) != token_columns)) {
      LOG(ERROR) << "Invalid " << domain << " embedding output layout";
      return false;
    }
  }
  int64_t row_count = tokens.defined() ? tokens.size(0) : 0;
  if (embeddings.defined()) {
    row_count = std::max(row_count, embeddings.size(0));
  }
  row_count =
      std::max(row_count, static_cast<int64_t>(sampled.mm_embeddings.size()));
  if ((tokens.defined() && (speculative || tokens.numel() > 0) &&
       tokens.size(0) != row_count) ||
      (embeddings.defined() && embeddings.size(0) != row_count) ||
      (!speculative_token_stats.empty() &&
       speculative_token_stats.size() != static_cast<size_t>(row_count))) {
    LOG(ERROR) << "Mismatched " << domain << " shared-memory output row counts";
    return false;
  }
  for (const auto& row : sampled.mm_embeddings) {
    for (const torch::Tensor& tensor : row) {
      if (!valid_dense_output_tensor(tensor)) {
        LOG(ERROR) << "Invalid " << domain << " multimodal embedding tensor";
        return false;
      }
    }
  }
  const bool has_tokens = tokens.defined() && tokens.numel() > 0;
  const int32_t* token_ids_i32 =
      has_tokens && tokens.scalar_type() == torch::kInt32
          ? tokens.const_data_ptr<int32_t>()
          : nullptr;
  const int64_t* token_ids_i64 =
      has_tokens && tokens.scalar_type() == torch::kInt64
          ? tokens.const_data_ptr<int64_t>()
          : nullptr;
  const auto token_id_at = [token_ids_i32,
                            token_ids_i64](int64_t offset) -> int64_t {
    if (token_ids_i32 != nullptr) {
      return token_ids_i32[offset];
    }
    return token_ids_i64 != nullptr ? token_ids_i64[offset] : -1;
  };
  const auto count_accepted_tokens = [&](int64_t row_index) {
    if (!speculative) {
      return int64_t{1};
    }
    const int64_t begin = row_index * token_columns;
    int64_t count = 0;
    while (count < token_columns && token_id_at(begin + count) >= 0) {
      ++count;
    }
    return count;
  };
  const bool has_logprobs = has_tokens && sampled.logprobs.defined();
  const uint64_t top_count =
      has_tokens && sampled.top_tokens.defined()
          ? static_cast<uint64_t>(sampled.top_tokens.size(-1))
          : 0;
  const uint64_t embedding_count =
      embeddings.defined() ? static_cast<uint64_t>(embeddings.size(-1)) : 0;
  const uint64_t expert_count =
      output.expert_load_data.defined()
          ? static_cast<uint64_t>(output.expert_load_data.numel())
          : 0;
  const uint64_t token_bytes =
      sizeof(int64_t) + sizeof(bool) + (has_logprobs ? sizeof(float) : 0) +
      3 * sizeof(uint64_t) + top_count * (sizeof(int64_t) + sizeof(float)) +
      embedding_count * sizeof(float);
  uint64_t payload_bytes = sizeof(uint64_t);
  for (int64_t row_index = 0; row_index < row_count; ++row_index) {
    const int64_t serialized_tokens = count_accepted_tokens(row_index);
    payload_bytes += sizeof(uint64_t) +
                     static_cast<uint64_t>(serialized_tokens) * token_bytes;
    payload_bytes +=
        row_index < static_cast<int64_t>(sampled.mm_embeddings.size())
            ? get_vector_tensor_size(sampled.mm_embeddings[row_index])
            : sizeof(int32_t);
    payload_bytes += sizeof(uint64_t) + 3 * sizeof(int64_t);
  }
  payload_bytes += type_size<uint64_t>;
  for (const JsonObjectOutputError& error : output.json_object_errors) {
    payload_bytes += get_string_size(error.sample_sequence_id);
    payload_bytes += get_string_size(error.message);
  }
  payload_bytes += sizeof(uint64_t) + expert_count * sizeof(int64_t);
  payload_bytes += sizeof(int64_t) + sizeof(bool);
  if (payload_bytes > static_cast<uint64_t>(capacity_)) {
    LOG(ERROR) << domain
               << " shared-memory output size exceeds segment capacity";
    return false;
  }

  const float* logprob_values =
      has_logprobs ? sampled.logprobs.const_data_ptr<float>() : nullptr;
  const int64_t* top_token_values =
      top_count > 0 ? sampled.top_tokens.const_data_ptr<int64_t>() : nullptr;
  const float* top_logprob_values =
      top_count > 0 ? sampled.top_logprobs.const_data_ptr<float>() : nullptr;
  const float* embedding_values =
      embedding_count > 0 ? embeddings.const_data_ptr<float>() : nullptr;
  char* cursor = static_cast<char*>(data_);
  const char* payload_begin = cursor;
  write_data(cursor, static_cast<uint64_t>(row_count));
  for (int64_t row_index = 0; row_index < row_count; ++row_index) {
    const int64_t accepted_tokens = count_accepted_tokens(row_index);
    write_data(cursor, static_cast<uint64_t>(accepted_tokens));
    for (int64_t token_index = 0; token_index < accepted_tokens;
         ++token_index) {
      const int64_t offset = row_index * token_columns + token_index;
      const int64_t token_id = token_id_at(offset);
      write_data(cursor, token_id);
      write_data(cursor, has_logprobs);
      if (has_logprobs) {
        write_data(cursor, logprob_values[offset]);
      }
      write_output_values(
          cursor,
          top_count > 0 ? top_token_values + offset * top_count : nullptr,
          top_count);
      write_output_values(
          cursor,
          top_count > 0 ? top_logprob_values + offset * top_count : nullptr,
          top_count);
      write_output_values(cursor,
                          embedding_count > 0
                              ? embedding_values + offset * embedding_count
                              : nullptr,
                          embedding_count);
    }
    if (row_index < static_cast<int64_t>(sampled.mm_embeddings.size())) {
      write_vector_tensor(cursor, sampled.mm_embeddings[row_index]);
    } else {
      write_data(cursor, int32_t{0});
    }
    // SampleOutput has no metadata; the engine attaches it after execution.
    write_data(cursor, uint64_t{0});
    const SpeculativeTokenStats stats =
        speculative_token_stats.empty() ? SpeculativeTokenStats()
                                        : speculative_token_stats[row_index];
    write_data(cursor, stats.num_accepted_draft_tokens_);
    write_data(cursor, stats.proposed_tokens);
    write_data(cursor, stats.verified_rounds);
  }
  write_json_object_errors(cursor, output.json_object_errors);
  write_output_values(cursor,
                      expert_count > 0
                          ? output.expert_load_data.const_data_ptr<int64_t>()
                          : nullptr,
                      expert_count);
  write_data(cursor, output.prepared_token);
  write_data(cursor, /*has_dit_output=*/false);
  CHECK_EQ(static_cast<uint64_t>(cursor - payload_begin), payload_bytes);
  return true;
}

bool PackedForwardCodec::read_token_output(RawForwardOutput& output,
                                           const char* domain) {
  PackedOutputReader reader(static_cast<const char*>(data_),
                            static_cast<uint64_t>(capacity_));
  RawForwardOutput decoded;
  uint64_t rows = 0;
  constexpr uint64_t kMinimumRowBytes =
      2 * sizeof(uint64_t) + sizeof(int32_t) + 3 * sizeof(int64_t);
  if (!reader.read_count(rows, kMinimumRowBytes)) {
    return false;
  }
  decoded.outputs.resize(rows);
  for (RawSampleOutput& row : decoded.outputs) {
    if (!read_raw_sample_output(reader, row)) {
      return false;
    }
  }
  bool has_dit_output = false;
  bool valid_fields =
      read_json_object_errors(reader, decoded.json_object_errors) &&
      reader.read_vector(decoded.expert_load_data) &&
      reader.read(decoded.prepared_token) && reader.read_bool(has_dit_output) &&
      !has_dit_output;
  if (!valid_fields) {
    LOG(ERROR) << "Invalid " << domain << " shared-memory output fields";
    return false;
  }
  output = std::move(decoded);
  return true;
}

bool PackedForwardCodec::dit_output_write(const DiTForwardOutput& output) {
  for (const torch::Tensor& tensor : output.tensors) {
    if (!valid_dense_output_tensor(tensor)) {
      LOG(ERROR) << "Invalid DiT shared-memory output tensor";
      return false;
    }
  }
  for (const torch::Tensor& tensor : output.audio_tensors) {
    if (!valid_dense_output_tensor(tensor)) {
      LOG(ERROR) << "Invalid DiT shared-memory audio output tensor";
      return false;
    }
  }
  const bool has_output =
      !output.tensors.empty() || !output.audio_tensors.empty();
  // Preserve the existing RAW_OUTPUT framing while writing only DiT data.
  uint64_t payload_bytes =
      3 * sizeof(uint64_t) + sizeof(int64_t) + sizeof(bool);
  if (has_output) {
    payload_bytes += get_dit_forward_output_size(output);
  }
  if (payload_bytes > static_cast<uint64_t>(capacity_)) {
    LOG(ERROR) << "DiT shared-memory output size exceeds segment capacity";
    return false;
  }
  char* cursor = static_cast<char*>(data_);
  const char* payload_begin = cursor;
  write_data(cursor, uint64_t{0});  // token rows
  write_data(cursor, uint64_t{0});  // JSON errors
  write_data(cursor, uint64_t{0});  // expert loads
  write_data(cursor, int64_t{-1});  // EPLB prepare token
  write_data(cursor, has_output);
  if (has_output) {
    write_dit_forward_output(cursor, output);
  }
  CHECK_EQ(static_cast<uint64_t>(cursor - payload_begin), payload_bytes);
  return true;
}

bool PackedForwardCodec::dit_output_read(RawForwardOutput& output) {
  PackedOutputReader reader(static_cast<const char*>(data_),
                            static_cast<uint64_t>(capacity_));
  uint64_t token_rows = 0;
  uint64_t json_errors = 0;
  uint64_t expert_loads = 0;
  int64_t prepare_token = -1;
  bool has_output = false;
  if (!reader.read(token_rows) || token_rows != 0 ||
      !reader.read(json_errors) || json_errors != 0 ||
      !reader.read(expert_loads) || expert_loads != 0 ||
      !reader.read(prepare_token) || prepare_token != -1 ||
      !reader.read_bool(has_output)) {
    LOG(ERROR) << "Invalid DiT shared-memory output fields";
    return false;
  }
  RawForwardOutput decoded;
  if (has_output) {
    if (!reader.read_tensors(decoded.dit_forward_output.tensors)) {
      return false;
    }
    if (!reader.read_tensors(decoded.dit_forward_output.audio_tensors)) {
      return false;
    }
  }
  output = std::move(decoded);
  return true;
}
}  // namespace xllm
