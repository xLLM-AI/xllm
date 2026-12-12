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
#include <type_traits>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/seq_lens.h"
#include "core/transport/packed_codec.h"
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

#if defined(__GNUC__)
static inline bool(likely)(bool x) { return __builtin_expect((x), true); }
static inline bool(unlikely)(bool x) { return __builtin_expect((x), false); }
#else
static inline bool(likely)(bool x) { return x; }
static inline bool(unlikely)(bool x) { return x; }
#endif

namespace xllm {

namespace {

using packed::get_aligned_tensor_arena_bytes;
using packed::get_vector_tensor_size;
using packed::kMinBorrowedTensorBytes;
using packed::kPackedInputHeaderBytes;
using packed::kTensorArenaAlignment;
using packed::PackedInputDomain;
using packed::RawInputLayoutHeader;
using packed::RawInputSectionCursor;
using packed::RawInputSerializeContext;
using packed::valid_dense_output_tensor;
using packed::write_data;
using packed::write_string;
using packed::write_tensor;
using packed::write_vector_tensor;

template <typename T>
constexpr size_t type_size = sizeof(T);

constexpr uint16_t kTokenInputSchemaVersion = 25;
constexpr uint8_t kEagleDraftTensorCount = 2;

PackedInputDomain packed_input_domain(const ForwardInput& input) {
  return input.uses_vlm_transport() ? PackedInputDomain::VLM
                                    : PackedInputDomain::LLM;
}

bool read_token_input_layout(const char* payload,
                             uint64_t payload_size,
                             RawInputLayoutHeader& layout) {
  return read_input_layout(payload, payload_size, layout) &&
         layout.schema_version == kTokenInputSchemaVersion &&
         (layout.domain == PackedInputDomain::LLM ||
          layout.domain == PackedInputDomain::VLM);
}

inline size_t get_string_size(const std::string& str) {
  return type_size<uint64_t> + str.size();
}

void normalize_linear_state_ids(std::vector<int32_t>& linear_state_ids,
                                int32_t num_sequences) {
  if (num_sequences <= 0) {
    linear_state_ids.clear();
    return;
  }
  if (linear_state_ids.empty()) {
    linear_state_ids.assign(num_sequences, -1);
    return;
  }
  CHECK_EQ(linear_state_ids.size(), static_cast<size_t>(num_sequences))
      << "linear_state_ids size (" << linear_state_ids.size()
      << ") must match num_sequences (" << num_sequences << ")";
}

inline void write_string(char*& buffer, const std::string& str) {
  const uint64_t len = str.size();
  write_data(buffer, len);
  if (len > 0) {
    std::memcpy(buffer, str.data(), len);
    buffer += len;
  }
}

template <typename T>
inline void write_vector(char*& buffer, const std::vector<T>& vec) {
  const uint64_t size = vec.size();
  write_data(buffer, size);
  if (size > 0) {
    const size_t bytes = size * type_size<T>;
    std::memcpy(buffer, vec.data(), bytes);
    buffer += bytes;
  }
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
void write_vector_to_tensor(char*& buffer, const std::vector<T>& vec) {
  // write ndim
  uint64_t ndim = 1;
  write_data(buffer, ndim);
  // write shape
  write_data(buffer, vec.size());
  // write dtype
  const int8_t tensor_dtype = static_cast<int8_t>(get_scalar_type<T>());
  write_data(buffer, tensor_dtype);
  // write data_bytes
  const uint64_t data_bytes = vec.size() * type_size<T>;
  write_data(buffer, data_bytes);
  // write vec data
  if (data_bytes > 0) {
    std::memcpy(buffer, vec.data(), data_bytes);
    buffer += data_bytes;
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

inline void write_instance_info(char*& buffer, const InstanceInfo& info) {
  write_string(buffer, info.name);
  write_string(buffer, info.rpc_address);
  write_string(buffer, info.type);

  write_vector(buffer, info.cluster_ids);

  write_data(buffer, (uint64_t)info.addrs.size());
  for (const auto& addr : info.addrs) {
    write_string(buffer, addr);
  }

  write_data(buffer, info.dp_size);
  write_data(buffer, info.kv_split_size);

  const uint64_t prof_size = info.ttft_profiling_data.size();
  write_data(buffer, prof_size);
  if (prof_size > 0) {
    std::memcpy(buffer,
                info.ttft_profiling_data.data(),
                prof_size * sizeof(std::pair<int32_t, int64_t>));
    buffer += prof_size * sizeof(std::pair<int32_t, int64_t>);
  }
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

inline void write_virtual_kv_cache_layer_global_offsets(
    char*& buffer,
    const std::vector<VirtualKVCacheLayerGlobalOffsets>& offsets) {
  write_data(buffer, (uint64_t)offsets.size());
  for (const auto& layer : offsets) {
    write_vector(buffer, layer.k_offsets);
    write_vector(buffer, layer.v_offsets);
    write_vector(buffer, layer.index_offsets);
  }
}

inline void write_kv_transfer_mappings(
    char*& buffer,
    const std::vector<KVTransferMapping>& mappings) {
  write_data(buffer, static_cast<uint64_t>(mappings.size()));
  for (const KVTransferMapping& mapping : mappings) {
    write_data(buffer, mapping.group_id);
    write_vector(buffer, mapping.local_ids);
    write_vector(buffer, mapping.remote_ids);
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

inline void write_transfer_kv_info(char*& buffer, const TransferKVInfo& info) {
  write_string(buffer, info.request_id);
  write_data(buffer, info.rank_local_mapping);
  write_data(buffer, info.dp_rank);
  write_instance_info(buffer, info.remote_instance_info);
  write_virtual_kv_cache_layer_global_offsets(
      buffer, info.dst_virtual_kv_cache_layer_global_offsets);
  write_kv_transfer_mappings(buffer, info.mappings);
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

inline void write_eplb_info(char*& buffer, const EplbInfo& info) {
  write_data(buffer, info.prepare_layer_id);
  write_data(buffer, info.prepare_token);
  write_vector(buffer, info.expert_ids);
  write_data(buffer, info.update_layer_id);
  write_data(buffer, info.activation_token);
}

inline void write_eplb_info(RawInputSerializeContext& context,
                            const EplbInfo& info) {
  write_data(context.descriptor, info.prepare_layer_id);
  write_data(context.descriptor, info.prepare_token);
  write_vector(context.descriptor, info.expert_ids);
  write_data(context.descriptor, info.update_layer_id);
  write_data(context.descriptor, info.activation_token);
}

inline void write_vector_tensor(RawInputSerializeContext& context,
                                const std::vector<torch::Tensor>& tensor_vec) {
  int32_t tensor_num = tensor_vec.size();
  write_data(context.descriptor, tensor_num);
  for (const auto& tensor : tensor_vec) {
    write_tensor(context, tensor);
  }
}

inline void write_mm_dict(char*& buffer, const MMDict& mm_dict) {
  // size
  size_t size = mm_dict.size();
  write_data(buffer, (size_t)size);
  // tensor num
  int32_t tensor_num = 1;
  for (auto& [mm_key, mm_value] : mm_dict) {
    write_string(buffer, mm_key);
    if (std::holds_alternative<torch::Tensor>(mm_value)) {
      tensor_num = 1;
      write_data(buffer, tensor_num);
      auto& tensor = std::get<torch::Tensor>(mm_value);
      write_tensor(buffer, tensor);
    } else if (std::holds_alternative<std::vector<torch::Tensor>>(mm_value)) {
      auto& tensor_vec = std::get<std::vector<torch::Tensor>>(mm_value);
      tensor_num = tensor_vec.size();
      write_data(buffer, tensor_num);
      for (const auto& tensor : tensor_vec) {
        write_tensor(buffer, tensor);
      }
    }
  }
}

inline void write_mm_dict(RawInputSerializeContext& context,
                          const MMDict& mm_dict) {
  size_t size = mm_dict.size();
  write_data(context.descriptor, size);
  int32_t tensor_num = 1;
  for (auto& [mm_key, mm_value] : mm_dict) {
    write_string(context.descriptor, mm_key);
    if (std::holds_alternative<torch::Tensor>(mm_value)) {
      tensor_num = 1;
      write_data(context.descriptor, tensor_num);
      write_tensor(context, std::get<torch::Tensor>(mm_value));
    } else if (std::holds_alternative<std::vector<torch::Tensor>>(mm_value)) {
      auto& tensor_vec = std::get<std::vector<torch::Tensor>>(mm_value);
      tensor_num = tensor_vec.size();
      write_data(context.descriptor, tensor_num);
      for (const auto& tensor : tensor_vec) {
        write_tensor(context, tensor);
      }
    }
  }
}

inline void write_mm_item(char*& buffer, const MMDataItem& item) {
  write_data(buffer, item.type());
  write_mm_dict(buffer, item.data());

  const auto& state = item.state();
  write_data(buffer, state.seq_index());
  // write token_pos
  write_data(buffer, state.token_pos().offset);
  write_data(buffer, state.token_pos().length);
  write_data(buffer, state.mm_token_num());

  // write mm_token_mask
  write_tensor(buffer, state.mm_token_mask());

  // write schedule_data
  memcpy(buffer, state.schedule_data().key.data, XXH3_128BITS_HASH_VALUE_LEN);
  buffer += XXH3_128BITS_HASH_VALUE_LEN;
  write_data(buffer, state.schedule_data().start_pos);
  write_data(buffer, state.schedule_data().end_pos);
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

inline void write_mm_data_items(char*& buffer, const MMData& mm_data) {
  const auto& mm_items = mm_data.items<MMItemVec>();
  write_data(buffer, mm_data.type());
  write_data(buffer, mm_items.size());
  for (const auto& mm_item : mm_items) {
    write_mm_item(buffer, mm_item);
  }
}

inline void write_mm_data_items(RawInputSerializeContext& context,
                                const MMData& mm_data) {
  const auto& mm_items = mm_data.items<MMItemVec>();
  write_data(context.descriptor, mm_data.type());
  write_data(context.descriptor, mm_items.size());
  for (const auto& mm_item : mm_items) {
    write_mm_item(context, mm_item);
  }
}

inline void write_mm_data_dict(char*& buffer, const MMData& mm_data) {
  const auto& mm_dict = mm_data.items<MMDict>();
  write_data(buffer, mm_data.type());
  write_mm_dict(buffer, mm_dict);
}

inline void write_mm_data_dict(RawInputSerializeContext& context,
                               const MMData& mm_data) {
  write_data(context.descriptor, mm_data.type());
  write_mm_dict(context, mm_data.items<MMDict>());
}

inline void write_mm_batch_data(char*& buffer, const MMBatchData& mm_data) {
  const auto& vec = mm_data.mm_data_vec();
  write_data(buffer, vec.size());

  uint8_t is_mm_item =
      vec.size() ? static_cast<uint8_t>(vec[0].hold<MMItemVec>()) : 1;
  write_data(buffer, is_mm_item);
  std::function<void(char*&, const MMData&)> write_mm_data =
      is_mm_item
          ? static_cast<void (*)(char*&, const MMData&)>(&write_mm_data_items)
          : static_cast<void (*)(char*&, const MMData&)>(&write_mm_data_dict);
  for (const auto& mm_data : vec) {
    write_mm_data(buffer, mm_data);
  }
}

inline void write_mm_batch_data(RawInputSerializeContext& context,
                                const MMBatchData& mm_data) {
  const auto& vec = mm_data.mm_data_vec();
  write_data(context.descriptor, vec.size());

  uint8_t is_mm_item =
      vec.empty() ? 1 : static_cast<uint8_t>(vec[0].hold<MMItemVec>());
  write_data(context.descriptor, is_mm_item);
  std::function<void(RawInputSerializeContext&, const MMData&)> write_mm_data =
      is_mm_item
          ? static_cast<void (*)(RawInputSerializeContext&, const MMData&)>(
                &write_mm_data_items)
          : static_cast<void (*)(RawInputSerializeContext&, const MMData&)>(
                &write_mm_data_dict);
  for (const auto& current_mm_data : vec) {
    write_mm_data(context, current_mm_data);
  }
}

inline void safe_advance_buffer(const char*& buffer, size_t offset) {
  if (buffer != nullptr) {
    buffer += offset;
  }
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

template <typename T>
inline void read_data(const char*& buffer,
                      T& data,
                      const char*& device_buffer) {
  std::memcpy(&data, buffer, sizeof(data));
  buffer += type_size<T>;
  safe_advance_buffer(device_buffer, type_size<T>);
}

inline void read_string(const char*& buffer, std::string& str) {
  uint64_t len;
  read_data(buffer, len);
  if (len > 0) {
    str.assign(buffer, len);
    buffer += len;
  } else {
    str.clear();
  }
}

inline void read_string(const char*& buffer,
                        std::string& str,
                        const char*& device_buffer) {
  uint64_t len;
  read_data(buffer, len, device_buffer);
  if (len > 0) {
    str.assign(buffer, len);
    buffer += len;
    safe_advance_buffer(device_buffer, len);
  } else {
    str.clear();
  }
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

inline void read_string_vector(const char*& buffer,
                               std::vector<std::string>& vec) {
  uint64_t size;
  read_data(buffer, size);
  vec.resize(size);
  for (uint64_t i = 0; i < size; ++i) {
    read_string(buffer, vec[i]);
  }
}

inline void read_string_vector(const char*& buffer,
                               std::vector<std::string>& vec,
                               const char*& device_buffer) {
  uint64_t size;
  read_data(buffer, size, device_buffer);
  vec.resize(size);
  for (uint64_t i = 0; i < size; ++i) {
    read_string(buffer, vec[i], device_buffer);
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

inline void read_tensor(const char*& buffer, torch::Tensor& tensor) {
  // read ndim
  uint64_t ndim;
  read_data(buffer, ndim);
  if (ndim == 0) {
    return;
  }
  // read shape
  std::vector<int64_t> shape(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    int64_t dim_size;
    read_data(buffer, dim_size);
    shape[i] = static_cast<int64_t>(dim_size);
  }
  // read dtype
  int8_t tensor_dtype;
  read_data(buffer, tensor_dtype);
  auto dtype = static_cast<torch::ScalarType>(tensor_dtype);
  // read data_bytes
  uint64_t data_bytes;
  read_data(buffer, data_bytes);

  tensor = torch::from_blob(const_cast<void*>(static_cast<const void*>(buffer)),
                            shape,
                            torch::TensorOptions()
                                .dtype(dtype)
                                .device(torch::kCPU)
                                .pinned_memory(true));
  buffer += data_bytes;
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
      reinterpret_cast<std::uintptr_t>(device_buffer) % kTensorArenaAlignment ==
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

inline void read_tensor(const char*& buffer,
                        torch::Tensor& tensor,
                        const char*& device_buffer,
                        Stream* stream = nullptr) {
  TensorMeta meta;
  uint64_t ndim;
  read_data(buffer, ndim, device_buffer);
  if (ndim == 0) {
    return;
  }

  meta.shape.resize(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    int64_t dim_size;
    read_data(buffer, dim_size, device_buffer);
    meta.shape[i] = static_cast<int64_t>(dim_size);
  }

  int8_t tensor_dtype;
  read_data(buffer, tensor_dtype, device_buffer);
  meta.dtype = static_cast<torch::ScalarType>(tensor_dtype);
  read_data(buffer, meta.data_bytes, device_buffer);

  if (device_buffer != nullptr) {
    DeviceBufferSession device_session;
    device_session.device_cursor = device_buffer;
    tensor =
        materialize_tensor_from_current_cursor(meta, device_session, stream);
    safe_advance_buffer(device_buffer, meta.data_bytes);
  } else {
    tensor =
        torch::from_blob(const_cast<void*>(static_cast<const void*>(buffer)),
                         meta.shape,
                         torch::TensorOptions()
                             .dtype(meta.dtype)
                             .device(torch::kCPU)
                             .pinned_memory(true));
  }
  buffer += meta.data_bytes;
}

template <typename T>
inline void read_vector(const char*& buffer, std::vector<T>& vec) {
  uint64_t size;
  read_data(buffer, size);
  vec.resize(size);
  if (size > 0) {
    const size_t bytes = size * type_size<T>;
    std::memcpy(vec.data(), buffer, bytes);
    buffer += bytes;
  }
}

template <typename T>
inline void read_vector(const char*& buffer,
                        std::vector<T>& vec,
                        const char*& device_buffer) {
  uint64_t size;
  read_data(buffer, size, device_buffer);
  vec.resize(size);
  if (size > 0) {
    const size_t bytes = size * type_size<T>;
    std::memcpy(vec.data(), buffer, bytes);
    buffer += bytes;
    safe_advance_buffer(device_buffer, bytes);
  }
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

inline void read_instance_info(const char*& buffer, InstanceInfo& info) {
  read_string(buffer, info.name);
  read_string(buffer, info.rpc_address);
  read_string(buffer, info.type);

  read_vector(buffer, info.cluster_ids);

  uint64_t addr_count;
  read_data(buffer, addr_count);
  info.addrs.resize(addr_count);
  for (auto& addr : info.addrs) {
    read_string(buffer, addr);
  }

  read_data(buffer, info.dp_size);
  read_data(buffer, info.kv_split_size);

  uint64_t prof_size;
  read_data(buffer, prof_size);
  info.ttft_profiling_data.resize(prof_size);
  if (prof_size > 0) {
    std::memcpy(info.ttft_profiling_data.data(),
                buffer,
                prof_size * sizeof(std::pair<int32_t, int64_t>));
    buffer += prof_size * sizeof(std::pair<int32_t, int64_t>);
  }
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

inline void read_virtual_kv_cache_layer_global_offsets(
    const char*& buffer,
    std::vector<VirtualKVCacheLayerGlobalOffsets>& offsets) {
  uint64_t num_layers;
  read_data(buffer, num_layers);
  offsets.resize(num_layers);
  for (auto& layer : offsets) {
    read_vector(buffer, layer.k_offsets);
    read_vector(buffer, layer.v_offsets);
    read_vector(buffer, layer.index_offsets);
  }
}

inline void read_kv_transfer_mappings(
    const char*& buffer,
    std::vector<KVTransferMapping>& mappings) {
  uint64_t mapping_count;
  read_data(buffer, mapping_count);
  mappings.resize(mapping_count);
  for (KVTransferMapping& mapping : mappings) {
    read_data(buffer, mapping.group_id);
    read_vector(buffer, mapping.local_ids);
    read_vector(buffer, mapping.remote_ids);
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

inline void read_transfer_kv_info(const char*& buffer, TransferKVInfo& info) {
  read_string(buffer, info.request_id);
  read_data(buffer, info.rank_local_mapping);
  read_data(buffer, info.dp_rank);
  read_instance_info(buffer, info.remote_instance_info);
  read_virtual_kv_cache_layer_global_offsets(
      buffer, info.dst_virtual_kv_cache_layer_global_offsets);
  read_kv_transfer_mappings(buffer, info.mappings);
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

inline void read_eplb_info(const char*& buffer, EplbInfo& info) {
  read_data(buffer, info.prepare_layer_id);
  read_data(buffer, info.prepare_token);
  read_vector(buffer, info.expert_ids);
  read_data(buffer, info.update_layer_id);
  read_data(buffer, info.activation_token);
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
                               Stream* stream = nullptr,
                               bool force_host_materialize = false) {
  int32_t tensor_num;
  read_data(context, tensor_num);
  tensor_vec.resize(tensor_num);
  for (size_t i = 0; i < tensor_num; ++i) {
    read_tensor(context, tensor_vec[i], stream, force_host_materialize);
  }
}

inline void read_mm_dict(const char*& buffer,
                         MMDict& mm_dict,
                         const char*& device_buffer) {
  size_t size;
  read_data(buffer, size, device_buffer);
  int32_t tensor_num;
  while (size--) {
    std::string mm_key;
    read_string(buffer, mm_key, device_buffer);
    read_data(buffer, tensor_num, device_buffer);
    if (tensor_num == 1) {
      torch::Tensor tensor;
      read_tensor(buffer, tensor, device_buffer);
      mm_dict[mm_key] = tensor;
    } else {
      std::vector<torch::Tensor> tensor_vec(tensor_num);
      for (size_t i = 0; i < tensor_num; ++i) {
        read_tensor(buffer, tensor_vec[i], device_buffer);
      }
      mm_dict[mm_key] = tensor_vec;
    }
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
      mm_dict[mm_key] = tensor;
    } else {
      std::vector<torch::Tensor> tensor_vec(tensor_num);
      for (int32_t i = 0; i < tensor_num; ++i) {
        read_tensor(context, tensor_vec[i]);
      }
      mm_dict[mm_key] = tensor_vec;
    }
  }
}

inline void read_mm_item(const char*& buffer,
                         MMDataItem& item,
                         const char*& device_buffer) {
  uint32_t type;
  read_data(buffer, type, device_buffer);
  MMDict dict;
  read_mm_dict(buffer, dict, device_buffer);
  auto mm_type_value = static_cast<MMType::Value>(type);
  item = std::move(MMDataItem(mm_type_value, dict));
  auto& state = item.mutable_state();
  read_data(buffer, state.mutable_seq_index(), device_buffer);

  // read token_pos
  read_data(buffer, state.mutable_token_pos().offset, device_buffer);
  read_data(buffer, state.mutable_token_pos().length, device_buffer);
  read_data(buffer, state.mutable_mm_token_num(), device_buffer);

  // read mm_token_mask
  read_tensor(buffer, state.mutable_mm_token_mask(), device_buffer);

  // read schedule_data
  std::memcpy(state.mutable_schedule_data().key.data,
              buffer,
              XXH3_128BITS_HASH_VALUE_LEN);
  buffer += XXH3_128BITS_HASH_VALUE_LEN;
  safe_advance_buffer(device_buffer, XXH3_128BITS_HASH_VALUE_LEN);
  read_data(buffer, state.mutable_schedule_data().start_pos, device_buffer);
  read_data(buffer, state.mutable_schedule_data().end_pos, device_buffer);
}

inline void read_mm_item(ReadContext& context, MMDataItem& item) {
  uint32_t type;
  read_data(context, type);
  MMDict dict;
  read_mm_dict(context, dict);
  auto mm_type_value = static_cast<MMType::Value>(type);
  item = std::move(MMDataItem(mm_type_value, dict));
  auto& state = item.mutable_state();
  read_data(context, state.mutable_seq_index());

  read_data(context, state.mutable_token_pos().offset);
  read_data(context, state.mutable_token_pos().length);
  read_data(context, state.mutable_mm_token_num());

  read_tensor(context, state.mutable_mm_token_mask());

  std::memcpy(state.mutable_schedule_data().key.data,
              context.descriptor_cursor,
              XXH3_128BITS_HASH_VALUE_LEN);
  context.descriptor_cursor += XXH3_128BITS_HASH_VALUE_LEN;
  read_data(context, state.mutable_schedule_data().start_pos);
  read_data(context, state.mutable_schedule_data().end_pos);
}

inline void read_mm_data_dict(const char*& buffer,
                              MMData& mm_data,
                              const char*& device_buffer) {
  uint32_t mm_type;
  read_data(buffer, mm_type, device_buffer);
  MMDict mm_dict;
  read_mm_dict(buffer, mm_dict, device_buffer);
  MMType ty{static_cast<MMType::Value>(mm_type)};
  mm_data = MMData(ty, mm_dict);
}

inline void read_mm_data_dict(ReadContext& context, MMData& mm_data) {
  uint32_t mm_type;
  read_data(context, mm_type);
  MMDict mm_dict;
  read_mm_dict(context, mm_dict);
  MMType ty{static_cast<MMType::Value>(mm_type)};
  mm_data = MMData(ty, mm_dict);
}

inline void read_mm_data_items(const char*& buffer,
                               MMData& mm_data,
                               const char*& device_buffer) {
  uint32_t mm_type;
  read_data(buffer, mm_type, device_buffer);
  size_t mm_items_num;
  read_data(buffer, mm_items_num, device_buffer);
  MMItemVec mm_items;
  mm_items.reserve(mm_items_num);
  for (size_t idx = 0; idx < mm_items_num; ++idx) {
    mm_items.emplace_back(MMType::NONE);
    read_mm_item(buffer, mm_items.back(), device_buffer);
  }
  MMType ty{static_cast<MMType::Value>(mm_type)};
  mm_data = MMData(ty, std::move(mm_items));
}

inline void read_mm_data_items(ReadContext& context, MMData& mm_data) {
  uint32_t mm_type;
  read_data(context, mm_type);
  size_t mm_items_num;
  read_data(context, mm_items_num);
  MMItemVec mm_items;
  mm_items.reserve(mm_items_num);
  for (size_t idx = 0; idx < mm_items_num; ++idx) {
    mm_items.emplace_back(MMType::NONE);
    read_mm_item(context, mm_items.back());
  }
  MMType ty{static_cast<MMType::Value>(mm_type)};
  mm_data = MMData(ty, std::move(mm_items));
}

inline void read_mm_batch_data(const char*& buffer,
                               MMBatchData& batch_mm_data,
                               const char*& device_buffer) {
  using ReadMmDataFn = void (*)(const char*&, MMData&, const char*&);

  std::vector<MMData> vec;

  size_t mm_data_num;
  read_data(buffer, mm_data_num, device_buffer);
  uint8_t is_mm_item;
  read_data(buffer, is_mm_item, device_buffer);
  vec.reserve(mm_data_num);
  ReadMmDataFn read_mm_data =
      is_mm_item ? static_cast<ReadMmDataFn>(&read_mm_data_items)
                 : static_cast<ReadMmDataFn>(&read_mm_data_dict);
  for (size_t i = 0; i < mm_data_num; ++i) {
    vec.emplace_back();
    read_mm_data(buffer, vec.back(), device_buffer);
  }

  batch_mm_data.batch(std::move(vec));
}

inline void read_mm_batch_data(ReadContext& context,
                               MMBatchData& batch_mm_data) {
  using ReadMmDataFn = void (*)(ReadContext&, MMData&);

  std::vector<MMData> vec;

  size_t mm_data_num;
  read_data(context, mm_data_num);
  uint8_t is_mm_item;
  read_data(context, is_mm_item);
  vec.reserve(mm_data_num);
  ReadMmDataFn read_mm_data =
      is_mm_item ? static_cast<ReadMmDataFn>(&read_mm_data_items)
                 : static_cast<ReadMmDataFn>(&read_mm_data_dict);
  for (size_t i = 0; i < mm_data_num; ++i) {
    vec.emplace_back();
    read_mm_data(context, vec.back());
  }

  batch_mm_data.batch(std::move(vec));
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

inline bool deserialize_forward_input_payload(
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
  if (layout.domain == PackedInputDomain::VLM) {
    input_params.multimodal.emplace();
  } else {
    input_params.multimodal.reset();
  }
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
  read_vector(context, input_params.embedding.linear_state_ids);
  read_vector(context, input_params.embedding.linear_state_read_ids);
  normalize_linear_state_ids(input_params.embedding.linear_state_ids,
                             input_params.meta.num_sequences);
  if (materialize_device_buffer &&
      !input_params.embedding.linear_state_ids.empty()) {
    input_params.embedding.linear_state_indices =
        async_h2d_tensor(input_params.embedding.linear_state_ids, device);
    if (!input_params.embedding.linear_state_read_ids.empty()) {
      input_params.embedding.linear_state_read_indices = async_h2d_tensor(
          input_params.embedding.linear_state_read_ids, device);
    }
  }
  read_string_vector(context, input_params.embedding.request_ids);
  read_vector(context, input_params.embedding.linear_state_slot_rows);
  read_vector(context, input_params.embedding.full_block_slot_rows);
  read_vector(context, input_params.embedding.full_block_lease_epochs);
  read_vector(context, input_params.embedding.extra_token_ids);
  auto& embedding = input_params.embedding;
  read_vector(context, embedding.released_embedding_ids_);
  auto& draft_indices = embedding.eagle_draft_input_indices_;
  read_vector(context, draft_indices);
  EagleDraftInput draft_input;
  if (!draft_indices.empty()) {
    read_tensor(context, draft_input.token_ids_, stream);
    read_tensor(context, draft_input.hidden_states_, stream);
    if (draft_indices.front() < 0 ||
        static_cast<size_t>(draft_indices.back()) >=
            embedding.embedding_ids.size() ||
        std::ranges::adjacent_find(draft_indices, std::greater_equal<>()) !=
            draft_indices.end() ||
        !draft_input.has_sequences(draft_indices.size())) {
      if (has_device_buffer(context) && stream != nullptr) {
        CHECK_EQ(stream->synchronize(), 0);
      }
      LOG(ERROR) << "Invalid packed Eagle draft input";
      return false;
    }
  }
  embedding.eagle_draft_input_ = std::move(draft_input);
  if (input_params.multimodal.has_value()) {
    read_mm_batch_data(context, input_params.multimodal->mm_data);
    read_vector_tensor(context, input_params.multimodal->deep_stacks, stream);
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
  }
  forward_input.input_host_sample_count =
      static_cast<int32_t>(forward_input.sampling_params.num_sample_seqs());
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
  return true;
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
  if (packed_forward_input.has_sample_count() &&
      (packed_forward_input.sample_count() < 0 ||
       static_cast<uint64_t>(packed_forward_input.sample_count()) >
           layout.tensor_arena_bytes / sizeof(int32_t))) {
    return false;
  }

  if (layout.domain == PackedInputDomain::VLM) {
    forward_input.input_params.multimodal.emplace();
  } else {
    forward_input.input_params.multimodal.reset();
  }
  bool use_pinned_memory = false;
#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA) || \
    defined(USE_MLU)
  use_pinned_memory =
      ExecutionConfig::get_instance().use_contiguous_input_buffer();
#endif
  forward_input.runtime.input_host_buffer =
      torch::empty({static_cast<int64_t>(payload_size)},
                   torch::TensorOptions()
                       .dtype(torch::kUInt8)
                       .device(torch::kCPU)
                       // Contiguous device preparation reuses an owned pinned
                       // payload; ordinary host decoding stays pageable.
                       .pinned_memory(use_pinned_memory));
  void* destination = forward_input.runtime.input_host_buffer.data_ptr();
  if (attachment != nullptr) {
    if (attachment->copy_to(destination, payload_size) != payload_size) {
      return false;
    }
  } else {
    std::memcpy(destination, payload.data(), payload_size);
  }
  forward_input.runtime.input_host_buffer_has_layout = true;
  forward_input.runtime.device_tensors_ready = false;
  forward_input.input_host_sample_count =
      packed_forward_input.has_sample_count()
          ? packed_forward_input.sample_count()
          : kUnknownPackedSampleCount;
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
  const auto& write_embedding = input_params.embedding;
  write_vector(context.descriptor, write_embedding.released_embedding_ids_);
  write_vector(context.descriptor, write_embedding.eagle_draft_input_indices_);
  const auto& draft_input = write_embedding.eagle_draft_input_;
  if (!write_embedding.eagle_draft_input_indices_.empty()) {
    write_tensor(context, draft_input.token_ids_);
    write_tensor(context, draft_input.hidden_states_);
  }
  if (input_params.multimodal.has_value()) {
    write_mm_batch_data(context, input_params.multimodal->mm_data);
    write_vector_tensor(context, input_params.multimodal->deep_stacks);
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

inline RawInputLayoutHeader calculate_forward_input_layout(
    const ForwardInput& input) {
  RawInputSerializeContext context;
  serialize_forward_input_sections(input, context);
  return make_input_layout(
      context, packed_input_domain(input), kTokenInputSchemaVersion);
}

inline void serialize_forward_input(const ForwardInput& input,
                                    const RawInputLayoutHeader& layout,
                                    char*& buffer) {
  char* payload_base = buffer;
  write_input_layout(buffer, layout);

  RawInputSerializeContext context{
      {buffer, 0}, {payload_base + layout.tensor_arena_offset, 0}};
  serialize_forward_input_sections(input, context);

  CHECK_EQ(context.descriptor.size, layout.descriptor_bytes)
      << "forward input descriptor size mismatch";
  CHECK_EQ(context.tensor_arena.size, layout.tensor_arena_bytes)
      << "forward input tensor arena size mismatch";
  buffer = payload_base + get_input_layout_size(layout);
}

bool valid_host_output_tensor(const torch::Tensor& tensor,
                              torch::ScalarType dtype) {
  return !tensor.defined() ||
         (tensor.device().is_cpu() && tensor.is_contiguous() &&
          tensor.scalar_type() == dtype);
}

bool read_raw_token(packed::Reader& reader, RawToken& token) {
  bool has_logprob = false;
  if (!reader.read(token.id) || !reader.read(has_logprob)) {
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

bool read_embedding_output_metadata(packed::Reader& reader,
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
    if (!reader.read(name) || !reader.read_tensor(tensor)) {
      return false;
    }
    metadata.emplace(std::move(name), std::move(tensor));
  }
  return true;
}

bool read_raw_sample_output(packed::Reader& reader, RawSampleOutput& sample) {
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

bool read_json_object_errors(packed::Reader& reader,
                             std::vector<JsonObjectOutputError>& errors) {
  uint64_t count = 0;
  if (!reader.read_count(count, 2 * sizeof(uint64_t))) {
    return false;
  }
  errors.resize(count);
  for (JsonObjectOutputError& error : errors) {
    if (!reader.read(error.sample_sequence_id) || !reader.read(error.message)) {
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
  if (!deserialize_forward_input_payload(
          static_cast<const char*>(output.runtime.input_host_buffer.data_ptr()),
          layout,
          output,
          device,
          /*stream=*/nullptr,
          materialize_device_buffer)) {
    return false;
  }
  CHECK(input.input_host_sample_count == kUnknownPackedSampleCount ||
        input.input_host_sample_count == output.input_host_sample_count)
      << "Packed sample count does not match the sampling sequence count";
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
  const RawInputLayoutHeader layout = calculate_forward_input_layout(input);
  const uint64_t payload_size = get_input_layout_size(layout);
  if (attachment != nullptr) {
    // IOBuf external blocks use a uint32 capacity with reserved overhead.
    if (!attachment->empty() || payload_size > 0xFFFFFFFFULL - 100) {
      return false;
    }
    if (payload_size < kMinBorrowedTensorBytes) {
      auto payload =
          std::make_unique<char[]>(static_cast<size_t>(payload_size));
      char* cursor = payload.get();
      serialize_forward_input(input, layout, cursor);
      CHECK_EQ(cursor, payload.get() + payload_size);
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
    char* cursor = payload.data();
    serialize_forward_input(input, layout, cursor);
    CHECK_EQ(cursor, payload.data() + payload.size());
    packed_forward_input->mutable_payload()->swap(payload);
  }
  packed_forward_input->set_sample_count(sample_count);
  return true;
}

template <typename TokenIdAt>
int64_t num_accepted_tokens(const TokenIdAt& token_id_at,
                            int64_t row_index,
                            int64_t token_columns,
                            bool speculative) {
  int64_t count = 0;
  for (; count < token_columns; ++count) {
    if (speculative && token_id_at(row_index * token_columns + count) < 0) {
      break;
    }
  }
  return count;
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

bool PackedForwardCodec::can_write_input(const ForwardInput& input,
                                         size_t segment_size) {
  return input_layout_fits(calculate_forward_input_layout(input), segment_size);
}

bool PackedForwardCodec::write_token_input(const ForwardInput& input) {
  const RawInputLayoutHeader layout = calculate_forward_input_layout(input);
  const uint64_t payload_size = get_input_layout_size(layout);
  const uint64_t total_size = type_size<uint64_t> + payload_size;
  if (unlikely(!input_layout_fits(layout, static_cast<size_t>(size())))) {
    LOG(ERROR) << "forward input size overflow, total_size: " << total_size
               << ", shm size: " << size();
    return false;
  }

  char* data_ptr = static_cast<char*>(base_address());
  write_data(data_ptr, payload_size);
  serialize_forward_input(input, layout, data_ptr);

  const uint64_t real_size =
      static_cast<uint64_t>(data_ptr - static_cast<char*>(base_address()));
  CHECK_EQ(total_size, real_size) << "total_size != real_size.";
  return true;
}

bool PackedForwardCodec::read_token_input(
    ForwardInput& input,
    const torch::Device& device,
    InputDeviceMaterializationPolicy policy) {
  constexpr int64_t kPrefixSize = sizeof(uint64_t);
  if (size() < kPrefixSize) {
    return false;
  }
  const char* data_ptr = static_cast<char*>(base_address());
  uint64_t total_size;
  read_data(data_ptr, total_size);
  if (total_size > static_cast<uint64_t>(size() - kPrefixSize)) {
    return false;
  }
  RawInputLayoutHeader layout;
  if (!read_token_input_layout(data_ptr, total_size, layout)) {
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
        torch::empty({static_cast<int64_t>(total_size)},
                     torch::TensorOptions()
                         .dtype(torch::kUInt8)
                         .device(torch::kCPU)
                         .pinned_memory(/*pinned_memory=*/!device.is_cpu()));
    std::memcpy(
        input.runtime.input_host_buffer.data_ptr(), data_ptr, total_size);
    data_ptr =
        static_cast<const char*>(input.runtime.input_host_buffer.data_ptr());
  }
  return deserialize_forward_input_payload(
      data_ptr, layout, input, device, stream_, materialize_device_buffer);
}

bool PackedForwardCodec::input_write(const ForwardInput& input) {
  return write_token_input(input);
}

bool PackedForwardCodec::input_read(ForwardInput& input,
                                    const torch::Device& device,
                                    InputDeviceMaterializationPolicy policy) {
  return read_token_input(input, device, policy);
}

bool PackedForwardCodec::write_token_output(
    const ForwardOutput& output,
    const std::vector<SpeculativeTokenStats>& speculative_token_stats,
    const char* domain) {
  const SampleOutput& sampled = output.sample_output;
  const torch::Tensor& tokens = sampled.next_tokens;
  const torch::Tensor& embeddings = sampled.embeddings;
  if ((tokens.defined() &&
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
  if (sampled.top_tokens.defined()) {
    if (!tokens.defined() || sampled.top_tokens.dim() != tokens.dim() + 1 ||
        sampled.top_tokens.sizes() != sampled.top_logprobs.sizes() ||
        sampled.top_tokens.sizes().slice(0, tokens.dim()) != tokens.sizes()) {
      LOG(ERROR) << "Invalid " << domain << " top-k output layout";
      return false;
    }
  }
  if (embeddings.defined()) {
    const int64_t expected_rank = tokens.defined() && tokens.dim() == 2 ? 3 : 2;
    if (embeddings.dim() != expected_rank || embeddings.numel() == 0 ||
        (tokens.defined() && embeddings.size(0) != tokens.size(0)) ||
        (tokens.defined() && tokens.dim() == 2 &&
         embeddings.size(1) != tokens.size(1))) {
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
  if ((tokens.defined() && (tokens.dim() == 2 || tokens.numel() > 0) &&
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
  const bool speculative = tokens.defined() && tokens.dim() == 2;
  const int64_t token_columns = speculative ? tokens.size(1) : 1;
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
    const int64_t serialized_tokens =
        num_accepted_tokens(token_id_at, row_index, token_columns, speculative);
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
  const auto& draft_input = sampled.eagle_draft_input_;
  const bool has_eagle_draft_input = draft_input.defined();
  payload_bytes += sizeof(int64_t) + sizeof(uint8_t);
  if (has_eagle_draft_input) {
    if (!draft_input.has_sequences(row_count) ||
        !valid_dense_output_tensor(draft_input.token_ids_) ||
        !valid_dense_output_tensor(draft_input.hidden_states_)) {
      return false;
    }
    payload_bytes += packed::get_tensor_size(draft_input.token_ids_) +
                     packed::get_tensor_size(draft_input.hidden_states_);
  }

  if (size() < 0 || payload_bytes > static_cast<uint64_t>(size())) {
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
  char* cursor = static_cast<char*>(base_address());
  const char* payload_begin = cursor;
  write_data(cursor, static_cast<uint64_t>(row_count));
  for (int64_t row_index = 0; row_index < row_count; ++row_index) {
    const int64_t accepted_tokens =
        num_accepted_tokens(token_id_at, row_index, token_columns, speculative);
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
  write_data(cursor,
             has_eagle_draft_input ? kEagleDraftTensorCount : uint8_t{0});
  if (has_eagle_draft_input) {
    write_tensor(cursor, draft_input.token_ids_);
    write_tensor(cursor, draft_input.hidden_states_);
  }

  CHECK_EQ(static_cast<uint64_t>(cursor - payload_begin), payload_bytes);
  return true;
}

bool PackedForwardCodec::read_token_output(RawForwardOutput& output,
                                           const char* domain) {
  if (size() < 0) {
    return false;
  }
  packed::Reader reader(static_cast<const char*>(base_address()),
                        static_cast<uint64_t>(size()));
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
  uint8_t draft_input_flag = 0;
  const bool valid_fields =
      read_json_object_errors(reader, decoded.json_object_errors) &&
      reader.read_vector(decoded.expert_load_data) &&
      reader.read(decoded.prepared_token) && reader.read(draft_input_flag) &&
      (draft_input_flag == 0 || draft_input_flag == kEagleDraftTensorCount);
  if (!valid_fields) {
    LOG(ERROR) << "Invalid shared-memory output fields";
    return false;
  }
  if (draft_input_flag != 0) {
    EagleDraftInput draft_input;
    if (!reader.read_tensor(draft_input.token_ids_) ||
        !reader.read_tensor(draft_input.hidden_states_) ||
        !draft_input.has_sequences(rows)) {
      LOG(ERROR) << "Invalid shared-memory Eagle draft input";
      return false;
    }
    for (uint64_t sequence_index = 0; sequence_index < rows; ++sequence_index) {
      decoded.outputs[sequence_index].eagle_draft_input_ =
          draft_input.select(sequence_index);
    }
  }
  output = std::move(decoded);
  return true;
}

}  // namespace xllm
