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

#include <absl/base/optimization.h>
#include <butil/iobuf.h>
#include <glog/logging.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string_view>
#include <variant>

#include "core/framework/config/execution_config.h"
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
#include "core/runtime/forward_input_encoding.h"
#include "core/transport/packed_codec.h"
#include "core/transport/token_output_validation.h"
#include "core/util/tensor_helper.h"
#include "util/utils.h"
#include "worker.pb.h"

namespace xllm {

namespace {
using packed::get_aligned_tensor_arena_bytes;
using packed::kMinBorrowedTensorBytes;
using packed::kPackedInputHeaderBytes;
using packed::PackedInputDomain;
using packed::RawInputLayoutHeader;

bool supports_packed_tensor_dtype(torch::ScalarType dtype) {
  return torch::isIntegralType(dtype, /*includeBool=*/true) ||
         torch::isFloatingType(dtype) || torch::isComplexType(dtype);
}

constexpr uint16_t kTokenInputSchemaVersion = 24;

std::string_view read_shm_input_payload(const char* data, size_t capacity) {
  constexpr size_t kPrefixSize = sizeof(uint64_t);
  if (capacity < kPrefixSize) {
    return {};
  }
  uint64_t payload_size;
  std::memcpy(&payload_size, data, kPrefixSize);
  if (payload_size > capacity - kPrefixSize) {
    return {};
  }
  return {data + kPrefixSize, static_cast<size_t>(payload_size)};
}

bool read_token_layout(const char* payload,
                       uint64_t payload_size,
                       RawInputLayoutHeader& layout) {
  return packed::read_input_layout(payload, payload_size, layout) &&
         layout.schema_version == kTokenInputSchemaVersion &&
         (layout.domain == PackedInputDomain::LLM ||
          layout.domain == PackedInputDomain::VLM);
}

using packed::RawInputSectionCursor;
using packed::RawInputSerializeContext;
using packed::write_bytes;
using packed::write_data;
using packed::write_string;
using packed::write_string_vector;
using packed::write_tensor;
using packed::write_vector_tensor;

inline void write_string(char*& buffer, const std::string& str) {
  const uint64_t len = str.size();
  write_data(buffer, len);
  if (len > 0) {
    std::memcpy(buffer, str.data(), len);
    buffer += len;
  }
}

template <typename T>
inline void write_vector(RawInputSectionCursor& cursor,
                         const std::vector<T>& vec) {
  static_assert(std::is_trivially_copyable_v<T>);
  write_data(cursor, static_cast<uint64_t>(vec.size()));
  write_bytes(cursor, vec.data(), vec.size() * sizeof(T));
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
  static_assert(std::is_trivially_copyable_v<T>);
  write_data(context.descriptor, uint64_t{1});
  write_data(context.descriptor, vec.size());

  const int8_t tensor_dtype = static_cast<int8_t>(get_scalar_type<T>());
  write_data(context.descriptor, tensor_dtype);

  const uint64_t data_bytes = vec.size() * sizeof(T);
  write_data(context.descriptor, data_bytes);
  write_bytes(context.tensor_arena, vec.data(), data_bytes);
  packed::write_padding(
      context.tensor_arena,
      get_aligned_tensor_arena_bytes(data_bytes) - data_bytes);
}

inline void write_transfer_kv_info(RawInputSectionCursor& cursor,
                                   const TransferKVInfo& info) {
  write_string(cursor, info.request_id);
  write_data(cursor, info.rank_local_mapping);
  write_data(cursor, info.dp_rank);
  const auto& remote = info.remote_instance_info;
  write_string(cursor, remote.name);
  write_string(cursor, remote.rpc_address);
  write_string(cursor, remote.type);
  write_vector(cursor, remote.cluster_ids);
  write_string_vector(cursor, remote.addrs);
  write_data(cursor, remote.dp_size);
  write_data(cursor, remote.kv_split_size);
  write_data(cursor, static_cast<uint64_t>(remote.ttft_profiling_data.size()));
  for (const auto& [stage, timestamp] : remote.ttft_profiling_data) {
    write_data(cursor, stage);
    write_data(cursor, timestamp);
  }
  const auto& offsets = info.dst_virtual_kv_cache_layer_global_offsets;
  write_data(cursor, static_cast<uint64_t>(offsets.size()));
  for (const auto& layer : offsets) {
    write_vector(cursor, layer.k_offsets);
    write_vector(cursor, layer.v_offsets);
    write_vector(cursor, layer.index_offsets);
  }
  write_data(cursor, static_cast<uint64_t>(info.mappings.size()));
  for (const auto& mapping : info.mappings) {
    write_data(cursor, mapping.group_id);
    write_vector(cursor, mapping.local_ids);
    write_vector(cursor, mapping.remote_ids);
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

inline void write_mm_batch_data(RawInputSerializeContext& context,
                                const MMBatchData& mm_data) {
  const auto& vec = mm_data.mm_data_vec();
  write_data(context.descriptor, vec.size());
  const uint8_t is_mm_item = vec.empty() || vec.front().hold<MMItemVec>();
  write_data(context.descriptor, is_mm_item);
  for (const auto& data : vec) {
    write_data(context.descriptor, data.type());
    if (!is_mm_item) {
      write_mm_dict(context, data.items<MMDict>());
      continue;
    }
    const auto& items = data.items<MMItemVec>();
    write_data(context.descriptor, items.size());
    for (const auto& item : items) {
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
  }
}

struct TensorMeta final {
  std::vector<int64_t> shape;
  torch::ScalarType dtype = torch::kFloat;
  uint64_t data_bytes = 0;
};

struct DeviceBufferSession final {
  torch::Tensor owner_buffer;
  Stream* stream_ = nullptr;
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

inline void advance_tensor_cursors(ReadContext& context, size_t offset) {
  context.tensor_cursor += offset;
  if (context.device_session) {
    context.device_session->device_cursor += offset;
  }
}

template <typename T>
inline void read_data(ReadContext& context, T& data) {
  std::memcpy(&data, context.descriptor_cursor, sizeof(data));
  context.descriptor_cursor += sizeof(T);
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

template <typename T>
inline void read_vector(ReadContext& context, std::vector<T>& vec) {
  uint64_t size;
  read_data(context, size);
  vec.resize(size);
  if (size > 0) {
    const size_t bytes = size * sizeof(T);
    std::memcpy(vec.data(), context.descriptor_cursor, bytes);
    context.descriptor_cursor += bytes;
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
  read_vector(context, meta.shape);
  if (meta.shape.empty()) {
    return meta;
  }

  int8_t tensor_dtype;
  read_data(context, tensor_dtype);
  meta.dtype = static_cast<torch::ScalarType>(tensor_dtype);
  read_data(context, meta.data_bytes);
  return meta;
}

inline torch::Tensor materialize_tensor_from_current_cursor(
    const TensorMeta& meta,
    const DeviceBufferSession& session) {
  if (meta.data_bytes == 0) {
    return torch::empty(meta.shape,
                        session.owner_buffer.options().dtype(meta.dtype));
  }
  const char* device_buffer = session.device_cursor;
#if defined(USE_NPU)
  return get_tensor_from_blob(meta.shape, meta.dtype, device_buffer);
#elif defined(USE_CUDA) || defined(USE_MUSA)
  if (reinterpret_cast<std::uintptr_t>(device_buffer) %
          packed::kTensorArenaAlignment ==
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
  if (session.stream_) {
    err = musaMemcpyAsync(tensor.data_ptr(),
                          device_buffer,
                          meta.data_bytes,
                          musaMemcpyDeviceToDevice,
                          session.stream_->get_stream()->stream());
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
  if (session.stream_) {
    err = cudaMemcpyAsync(tensor.data_ptr(),
                          device_buffer,
                          meta.data_bytes,
                          cudaMemcpyDeviceToDevice,
                          session.stream_->get_stream()->stream());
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
  return get_tensor_from_blob(
      meta.shape, meta.dtype, device_buffer, session.owner_buffer);
#else
  LOG(FATAL) << "Unsupported device buffer backend";
#endif
}

inline torch::Tensor host_tensor_view(const ReadContext& context,
                                      const TensorMeta& meta) {
  return torch::from_blob(const_cast<char*>(context.tensor_cursor),
                          meta.shape,
                          torch::TensorOptions()
                              .dtype(meta.dtype)
                              .device(/*device=*/torch::kCPU)
                              .pinned_memory(/*pinned_memory=*/true));
}

inline void read_tensor(ReadContext& context,
                        torch::Tensor& tensor,
                        bool force_host_materialize = false) {
  const TensorMeta meta = read_tensor_meta(context);
  if (meta.shape.empty()) {
    return;
  }

  if (!force_host_materialize && context.device_session) {
    tensor =
        materialize_tensor_from_current_cursor(meta, *context.device_session);
  } else {
    tensor = host_tensor_view(context, meta);
  }
  advance_tensor_cursors(context,
                         get_aligned_tensor_arena_bytes(meta.data_bytes));
}

inline void read_tensor_and_host(ReadContext& context,
                                 torch::Tensor& tensor,
                                 torch::Tensor& host_tensor) {
  const TensorMeta meta = read_tensor_meta(context);
  if (meta.shape.empty()) {
    return;
  }

  host_tensor = host_tensor_view(context, meta);
  if (context.device_session) {
    tensor =
        materialize_tensor_from_current_cursor(meta, *context.device_session);
  } else {
    tensor = host_tensor;
  }
  advance_tensor_cursors(context,
                         get_aligned_tensor_arena_bytes(meta.data_bytes));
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
inline bool read_tensor_and_vector(ReadContext& context,
                                   torch::Tensor& tensor,
                                   std::vector<T>& vec) {
  const TensorMeta meta = read_tensor_meta(context);
  if (meta.shape.empty()) {
    tensor = torch::Tensor();
    vec.clear();
    return true;
  }

  if (meta.shape.size() != 1 || meta.dtype != torch::kInt32 ||
      meta.shape[0] < 0 || meta.data_bytes % sizeof(T) != 0 ||
      meta.data_bytes / sizeof(T) != static_cast<uint64_t>(meta.shape[0])) {
    return false;
  }
  vec.resize(meta.shape[0]);
  if (context.device_session) {
    tensor =
        materialize_tensor_from_current_cursor(meta, *context.device_session);
  } else {
    tensor = host_tensor_view(context, meta);
  }
  if (meta.data_bytes > 0) {
    std::memcpy(vec.data(), context.tensor_cursor, meta.data_bytes);
  }
  advance_tensor_cursors(context,
                         get_aligned_tensor_arena_bytes(meta.data_bytes));
  return true;
}

inline void read_transfer_kv_info(ReadContext& context, TransferKVInfo& info) {
  read_string(context, info.request_id);
  read_data(context, info.rank_local_mapping);
  read_data(context, info.dp_rank);
  auto& remote = info.remote_instance_info;
  read_string(context, remote.name);
  read_string(context, remote.rpc_address);
  read_string(context, remote.type);
  read_vector(context, remote.cluster_ids);
  read_string_vector(context, remote.addrs);
  read_data(context, remote.dp_size);
  read_data(context, remote.kv_split_size);
  uint64_t profile_count;
  read_data(context, profile_count);
  remote.ttft_profiling_data.resize(profile_count);
  for (auto& [stage, timestamp] : remote.ttft_profiling_data) {
    read_data(context, stage);
    read_data(context, timestamp);
  }
  auto& offsets = info.dst_virtual_kv_cache_layer_global_offsets;
  uint64_t count;
  read_data(context, count);
  offsets.resize(count);
  for (auto& layer : offsets) {
    read_vector(context, layer.k_offsets);
    read_vector(context, layer.v_offsets);
    read_vector(context, layer.index_offsets);
  }
  read_data(context, count);
  info.mappings.resize(count);
  for (auto& mapping : info.mappings) {
    read_data(context, mapping.group_id);
    read_vector(context, mapping.local_ids);
    read_vector(context, mapping.remote_ids);
  }
}

inline void read_vector_tensor(ReadContext& context,
                               std::vector<torch::Tensor>& tensors) {
  int32_t count;
  read_data(context, count);
  tensors.resize(count);
  for (auto& tensor : tensors) {
    read_tensor(context, tensor);
  }
}

inline MMDict read_mm_dict(ReadContext& context) {
  size_t size;
  read_data(context, size);
  MMDict dict;
  for (size_t i = 0; i < size; ++i) {
    std::string key;
    read_string(context, key);
    int32_t count;
    read_data(context, count);
    if (count == 1) {
      torch::Tensor tensor;
      read_tensor(context, tensor);
      dict.insert_or_assign(std::move(key), std::move(tensor));
    } else {
      std::vector<torch::Tensor> tensors(count);
      for (auto& tensor : tensors) {
        read_tensor(context, tensor);
      }
      dict.insert_or_assign(std::move(key), std::move(tensors));
    }
  }
  return dict;
}

inline void read_mm_batch_data(ReadContext& context,
                               MMBatchData& batch_mm_data) {
  size_t count;
  read_data(context, count);
  uint8_t is_mm_item;
  read_data(context, is_mm_item);
  std::vector<MMData> vec;
  vec.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    uint32_t type;
    read_data(context, type);
    if (!is_mm_item) {
      vec.emplace_back(type, read_mm_dict(context));
      continue;
    }
    size_t num_items;
    read_data(context, num_items);
    MMItemVec items;
    items.reserve(num_items);
    for (size_t j = 0; j < num_items; ++j) {
      uint32_t item_type;
      read_data(context, item_type);
      auto& item = items.emplace_back(static_cast<MMType::Value>(item_type),
                                      read_mm_dict(context));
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
    vec.emplace_back(type, std::move(items));
  }
  batch_mm_data.batch(std::move(vec));
}

torch::Tensor allocate_host_buffer(int64_t bytes, bool pinned) {
  return torch::empty({bytes},
                      torch::TensorOptions()
                          .dtype(/*dtype=*/torch::kUInt8)
                          .device(/*device=*/torch::kCPU)
                          .pinned_memory(pinned));
}

const char* prepare_device_buffer_session(DeviceBufferSession& session,
                                          ForwardRuntimeState& runtime,
                                          const torch::Device& device,
                                          const char* payload_base,
                                          const RawInputLayoutHeader& layout) {
#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA) || \
    defined(USE_MLU)
  const uint64_t payload_size = packed::get_input_layout_size(layout);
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
    auto staging_buffer = allocate_host_buffer(payload_size, /*pinned=*/true);
    std::memcpy(staging_buffer.data_ptr(), payload_base, payload_size);
    host_input_buffer = std::move(staging_buffer);
  }
  auto device_options =
      torch::TensorOptions().dtype(torch::kUInt8).device(device);

  if (auto* stream = session.stream_) {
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
  return payload_base;
#endif
}

inline bool deserialize_forward_input_payload(
    const char* payload_base,
    const RawInputLayoutHeader& layout,
    ForwardInput& forward_input,
    const torch::Device& device,
    DeviceBufferSession* device_session) {
  auto& runtime = forward_input.runtime;
  const char* host_payload =
      device_session
          ? prepare_device_buffer_session(
                *device_session, runtime, device, payload_base, layout)
          : payload_base;
  const char* descriptor_base = host_payload + kPackedInputHeaderBytes;
  const char* tensor_arena_read_base =
      host_payload + layout.tensor_arena_offset;
  ReadContext context{descriptor_base, tensor_arena_read_base, device_session};

  read_tensor_and_host(
      context, forward_input.token_ids, forward_input.token_ids_host);
  read_tensor_and_host(
      context, forward_input.positions, forward_input.positions_host);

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
  if (!read_tensor_and_vector(context,
                              input_params.attention.device.q_cu_seq_lens,
                              input_params.attention.host.q_cu_seq_lens)) {
    return false;
  }
  if (input_params.attention.host.q_cu_seq_lens.empty() ||
      input_params.attention.host.q_cu_seq_lens.front() != 0) {
    return false;
  }
  input_params.meta.q_max_seq_len =
      util::max_query_len(input_params.attention.host.q_cu_seq_lens);
  if (!read_tensor_and_vector(context,
                              input_params.attention.device.kv_seq_lens,
                              input_params.attention.host.kv_seq_lens)) {
    return false;
  }
#if defined(USE_MUSA)
  torch::Tensor paged_kv_indptr_host;
  torch::Tensor paged_kv_indices_host;
  torch::Tensor paged_kv_last_page_len_host;
  read_tensor_and_host(context,
                       input_params.attention.device.paged_kv_indptr,
                       paged_kv_indptr_host);
  read_tensor_and_host(context,
                       input_params.attention.device.paged_kv_indices,
                       paged_kv_indices_host);
  read_tensor_and_host(context,
                       input_params.attention.device.paged_kv_last_page_len,
                       paged_kv_last_page_len_host);
  auto attn_metadata = std::make_shared<layer::AttentionMetadata>();
  attn_metadata->fa3_metadata.paged_kv_indptr_host = paged_kv_indptr_host;
  attn_metadata->fa3_metadata.paged_kv_indices_host = paged_kv_indices_host;
  attn_metadata->fa3_metadata.paged_kv_last_page_len_host =
      paged_kv_last_page_len_host;
  input_params.attn_metadata = std::move(attn_metadata);
#else
  read_tensor(context, input_params.attention.device.paged_kv_indptr);
  read_tensor(context, input_params.attention.device.paged_kv_indices);
  read_tensor(context, input_params.attention.device.paged_kv_last_page_len);
#endif
  read_tensor(context, input_params.embedding.input_embedding);
  read_vector(context, input_params.parallel.dp_global_token_nums);
  read_vector(context, input_params.parallel.dp_global_sequence_nums);
  read_vector(context, input_params.parallel.raw_dp_global_token_nums);
  read_vector(context, input_params.parallel.decoder_replay_dp_token_counts);
  read_vector(context, input_params.parallel.dp_global_kv_max_seq_lens);
  read_vector(context, input_params.parallel.dp_is_decode);
  read_vector(context, input_params.embedding.embedding_ids);
  auto& linear_state_ids = input_params.embedding.linear_state_ids;
  const int32_t num_sequences = input_params.meta.num_sequences;
  read_vector(context, linear_state_ids);
  if (num_sequences <= 0) {
    linear_state_ids.clear();
  } else if (linear_state_ids.empty()) {
    linear_state_ids.assign(num_sequences, /*value=*/-1);
  } else {
    CHECK_EQ(linear_state_ids.size(), static_cast<size_t>(num_sequences));
  }
  read_vector(context, input_params.embedding.linear_state_read_ids);
  if (device_session && !linear_state_ids.empty()) {
    input_params.embedding.linear_state_indices =
        async_h2d_tensor(linear_state_ids, device);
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
  read_vector(context, input_params.embedding.mtp_bootstrap_row_idxes);
  read_tensor(context, input_params.embedding.mtp_bootstrap_embeddings);
  if (input_params.multimodal.has_value()) {
    read_mm_batch_data(context, input_params.multimodal->mm_data);
    read_vector_tensor(context, input_params.multimodal->deep_stacks);
  }
  if (!read_tensor_and_vector(
          context,
          input_params.attention.device.kv_cache_tokens_nums,
          input_params.attention.host.kv_cache_tokens_nums)) {
    return false;
  }

  uint64_t logits_indices_size;
  read_data(context, logits_indices_size);
  if (logits_indices_size > 0) {
    auto& sampling_params = forward_input.sampling_params;
    read_tensor(context, sampling_params.logits_indices());
    read_tensor(context, sampling_params.filter_bitmask());
    read_tensor(context, sampling_params.frequency_penalties());
    read_tensor(context, sampling_params.presence_penalties());
    read_tensor(context, sampling_params.repetition_penalties());
    read_tensor(context, sampling_params.temperatures());
    read_tensor(context, sampling_params.top_p());
    read_tensor(context, sampling_params.min_p());
    read_tensor(context, sampling_params.logits_bias());
    read_tensor(context, sampling_params.min_token_positions());
    read_tensor(context, sampling_params.min_tokens_remaining());
    read_tensor(context, sampling_params.min_token_ids());
    read_tensor(context, sampling_params.seeds());
    read_tensor(context, sampling_params.seed_offsets());
    read_tensor(context, sampling_params.bad_words());
    read_tensor(context, sampling_params.bad_word_suffix());
    read_tensor(context, sampling_params.prefix_tokens());

    read_tensor(context, sampling_params.top_k());
    read_tensor(context, sampling_params.unique_token_ids());
    read_tensor(context, sampling_params.unique_token_counts());
    read_tensor(context, sampling_params.unique_token_ids_lens());
    read_tensor(context, sampling_params.do_sample());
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

  uint64_t transfer_count;
  read_data(context, transfer_count);
  forward_input.transfer_kv_infos.resize(transfer_count);
  for (auto& transfer : forward_input.transfer_kv_infos) {
    read_transfer_kv_info(context, transfer);
  }
  auto& eplb = input_params.expert.eplb_info;
  read_data(context, eplb.prepare_layer_id);
  read_data(context, eplb.prepare_token);
  read_vector(context, eplb.expert_ids);
  read_data(context, eplb.update_layer_id);
  read_data(context, eplb.activation_token);
  read_tensor(context,
              forward_input.input_params.expert.eplb_decode_token_mask);

  if (!read_tensor_and_vector(context,
                              input_params.attention.device.new_cache_slots,
                              input_params.attention.host.new_cache_slots)) {
    return false;
  }
  read_tensor_and_host(context,
                       input_params.attention.device.block_tables,
                       input_params.attention.host.block_tables);
  read_tensor_and_host(context,
                       input_params.attention.device.shared_full_block_table,
                       input_params.attention.host.shared_full_block_table);
  read_tensor_and_host(context,
                       input_params.attention.device.shared_full_slot_mapping,
                       input_params.attention.host.shared_full_slot_mapping);
  read_data(context, input_params.attention.host.shared_full_read_padding_page);
  int32_t manager_num = 0;
  read_data(context, manager_num);
  CHECK_GE(manager_num, 0) << "multi_block_tables manager num is invalid.";
  input_params.multi_block_tables.clear();
  input_params.multi_block_tables.reserve(static_cast<size_t>(manager_num));
  const bool pin_table = device.is_privateuseone() &&
                         input_params.meta.is_prefilling_.has_value() &&
                         input_params.meta.num_sequences > 0;
  for (int32_t i = 0; i < manager_num; ++i) {
    torch::Tensor manager_table;
    read_tensor(context,
                manager_table,
                /*force_host_materialize=*/true);
    // Keep the table independent of the shared buffer across overlapping steps.
    // Graph replay uploads request tables directly. A pageable clone makes
    // even a non-blocking H2D copy wait for the preceding draft graph on NPU.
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

  runtime.input_host_buffer_has_layout = true;
  runtime.device_tensors_ready = device_session != nullptr;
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

bool valid_vector_fields(const ForwardInput& input) {
  const auto& attention = input.input_params.attention;
  const auto valid = [](const auto& host, const torch::Tensor& device) {
    return !host.empty() || !device.defined() ||
           (device.dim() == 1 && device.scalar_type() == torch::kInt32);
  };
  return !attention.host.q_cu_seq_lens.empty() &&
         attention.host.q_cu_seq_lens.front() == 0 &&
         valid(attention.host.kv_seq_lens, attention.device.kv_seq_lens) &&
         valid(attention.host.kv_cache_tokens_nums,
               attention.device.kv_cache_tokens_nums) &&
         valid(attention.host.new_cache_slots,
               attention.device.new_cache_slots);
}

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
    write_transfer_kv_info(context.descriptor, transfer);
  }
  const auto& eplb = input_params.expert.eplb_info;
  write_data(context.descriptor, eplb.prepare_layer_id);
  write_data(context.descriptor, eplb.prepare_token);
  write_vector(context.descriptor, eplb.expert_ids);
  write_data(context.descriptor, eplb.update_layer_id);
  write_data(context.descriptor, eplb.activation_token);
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

RawInputLayoutHeader calculate_forward_input_layout(const ForwardInput& input) {
  RawInputSerializeContext context;
  serialize_forward_input_sections(input, context);
  const auto domain = input.uses_vlm_transport() ? PackedInputDomain::VLM
                                                 : PackedInputDomain::LLM;
  return {context.descriptor.size,
          get_aligned_tensor_arena_bytes(kPackedInputHeaderBytes +
                                         context.descriptor.size),
          context.tensor_arena.size,
          domain,
          kTokenInputSchemaVersion};
}

bool serialize_forward_input(const ForwardInput& input,
                             const RawInputLayoutHeader& layout,
                             char* buffer,
                             butil::IOBuf* tensor_attachment = nullptr) {
  char* descriptor = buffer;
  write_input_layout(descriptor, layout);
  RawInputSerializeContext context{
      {descriptor, 0},
      {tensor_attachment ? nullptr : buffer + layout.tensor_arena_offset,
       0,
       tensor_attachment}};
  serialize_forward_input_sections(input, context);
  CHECK_EQ(context.descriptor.size, layout.descriptor_bytes);
  CHECK_EQ(context.tensor_arena.size, layout.tensor_arena_bytes);
  const auto padding = layout.tensor_arena_offset - kPackedInputHeaderBytes -
                       layout.descriptor_bytes;
  std::memset(descriptor + layout.descriptor_bytes, 0, padding);
  return context.tensor_arena.write_ok;
}

bool measure_output_tensors(const std::vector<torch::Tensor>& tensors,
                            uint64_t& payload_bytes) {
  if (tensors.size() > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  for (const auto& tensor : tensors) {
    if (!tensor.defined() || !tensor.device().is_cpu() ||
        !tensor.is_contiguous() || tensor.dim() == 0 || tensor.dim() > 64 ||
        !supports_packed_tensor_dtype(tensor.scalar_type())) {
      return false;
    }
    payload_bytes += 2 * sizeof(uint64_t) + tensor.dim() * sizeof(int64_t) +
                     sizeof(int8_t) + tensor.nbytes();
  }
  return true;
}

constexpr uint64_t kMinimumRowBytes =
    2 * sizeof(uint64_t) + sizeof(int32_t) + 3 * sizeof(int64_t);

// Bounds and ownership are transport concerns shared by the independent output
// readers. Tensor payloads must outlive reuse or destruction of the SHM
// segment.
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
  const auto& host_buffer = input.runtime.input_host_buffer;
  if (!host_buffer.defined() || !host_buffer.device().is_cpu()) {
    return false;
  }
  RawInputLayoutHeader layout;
  if (!read_token_layout(static_cast<const char*>(host_buffer.data_ptr()),
                         host_buffer.numel(),
                         layout)) {
    return false;
  }
  const bool materialize_device_buffer =
      detail::use_contiguous_input_buffer(device);
  output = input.clone();
  DeviceBufferSession session;
  if (!deserialize_forward_input_payload(
          static_cast<const char*>(output.runtime.input_host_buffer.data_ptr()),
          layout,
          output,
          device,
          materialize_device_buffer ? &session : nullptr)) {
    return false;
  }
  if (input.input_host_sample_count != kUnknownPackedSampleCount &&
      input.input_host_sample_count != output.input_host_sample_count) {
    return false;
  }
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
    return true;
  }

  // For devices without contiguous-input-buffer support, unpack to CPU tensors
  // first and fall back to the regular H2D path in ForwardInput::to().
  output.runtime.input_host_buffer_has_layout = false;
  return true;
}

}  // namespace detail

bool ForwardInputEncoding::encode(const ForwardInput& input,
                                  proto::PackedForwardInput* metadata,
                                  butil::IOBuf& attachment) {
  std::call_once(
      once_, [&] { valid_ = input.to_packed_proto(&metadata_, &attachment_); });
  if (!valid_) {
    return false;
  }
  *metadata = metadata_;
  attachment.append(attachment_);
  return true;
}

bool ForwardInput::to_packed_proto(
    proto::PackedForwardInput* packed_forward_input,
    butil::IOBuf* attachment) const {
  if (attachment != nullptr && !attachment->empty()) {
    return false;
  }

  if ((sampling_params.logits_indices().defined() &&
       sampling_params.logits_indices().dim() != 1) ||
      (sampling_params.do_sample().defined() &&
       sampling_params.do_sample().dim() != 1)) {
    LOG(ERROR) << "Packed sampling fields must be 1-D vectors";
    return false;
  }
  const int64_t num_seqs = sampling_params.num_sample_seqs();
  if (num_seqs > std::numeric_limits<int32_t>::max()) {
    LOG(ERROR) << "Packed sample count exceeds int32 bounds";
    return false;
  }
  if (!valid_vector_fields(*this)) {
    return false;
  }
  const auto layout = calculate_forward_input_layout(*this);
  if (!attachment) {
    auto& payload = *packed_forward_input->mutable_payload();
    payload.resize(packed::get_input_layout_size(layout));
    serialize_forward_input(*this, layout, payload.data());
  } else {
    // IOBuf external blocks use a uint32 capacity with reserved overhead.
    if (packed::get_input_layout_size(layout) > 0xFFFFFFFFULL - 100) {
      return false;
    }
    const bool borrow_tensors =
        packed::get_input_layout_size(layout) >= kMinBorrowedTensorBytes;
    const size_t block_size = borrow_tensors
                                  ? layout.tensor_arena_offset
                                  : packed::get_input_layout_size(layout);
    auto block = std::make_unique<char[]>(block_size);
    char* cursor = block.get();
    butil::IOBuf encoded;
    if (encoded.append_user_data(cursor, block_size, [](void* data) {
          delete[] static_cast<char*>(data);
        }) != 0) {
      return false;
    }
    block.release();
    if (!serialize_forward_input(
            *this, layout, cursor, borrow_tensors ? &encoded : nullptr)) {
      return false;
    }
    attachment->swap(encoded);
    packed_forward_input->clear_payload();
  }
  packed_forward_input->set_sample_count(static_cast<int32_t>(num_seqs));
  return true;
}

bool ForwardInput::from_packed_proto(
    const proto::PackedForwardInput& packed_forward_input,
    const butil::IOBuf* attachment,
    std::optional<bool> expected_vlm) {
  const std::string& payload = packed_forward_input.payload();
  if ((attachment && !payload.empty()) ||
      packed_forward_input.sample_count() < 0) {
    return false;
  }
  char header[kPackedInputHeaderBytes];
  const size_t payload_size =
      attachment != nullptr ? attachment->size() : payload.size();
  const char* header_data = payload.data();
  if (attachment != nullptr) {
    if (attachment->copy_to(header, sizeof(header)) != sizeof(header)) {
      return false;
    }
    header_data = header;
  }
  RawInputLayoutHeader layout;
  if (!read_token_layout(header_data, payload_size, layout)) {
    return false;
  }
  const bool is_vlm = layout.domain == PackedInputDomain::VLM;
  if ((expected_vlm && *expected_vlm != is_vlm) ||
      static_cast<uint64_t>(packed_forward_input.sample_count()) >
          layout.tensor_arena_bytes / sizeof(int32_t)) {
    return false;
  }

  bool use_pinned_memory = false;
#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA) || \
    defined(USE_MLU)
  use_pinned_memory =
      ExecutionConfig::get_instance().use_contiguous_input_buffer();
#endif
  auto host_buffer = allocate_host_buffer(payload_size, use_pinned_memory);
  void* destination = host_buffer.data_ptr();
  if (attachment != nullptr) {
    if (attachment->copy_to(destination, payload_size) != payload_size) {
      return false;
    }
  } else {
    std::memcpy(destination, payload.data(), payload_size);
  }
  if (is_vlm) {
    input_params.multimodal.emplace();
  } else {
    input_params.multimodal.reset();
  }
  runtime.input_host_buffer = std::move(host_buffer);
  runtime.input_host_buffer_has_layout = true;
  runtime.device_tensors_ready = false;
  input_host_sample_count = packed_forward_input.has_sample_count()
                                ? packed_forward_input.sample_count()
                                : kUnknownPackedSampleCount;
  return true;
}

bool PackedForwardCodec::can_write_input(const ForwardInput& input,
                                         size_t capacity) {
  return valid_vector_fields(input) &&
         input_layout_fits(calculate_forward_input_layout(input), capacity);
}

bool PackedForwardCodec::input_write(const ForwardInput& input) {
  if (!valid_vector_fields(input)) {
    return false;
  }
  const auto layout = calculate_forward_input_layout(input);
  if (ABSL_PREDICT_FALSE(!input_layout_fits(layout, capacity_))) {
    LOG(ERROR) << "Forward input exceeds shared memory capacity " << capacity_;
    return false;
  }
  char* data = data_;
  write_data(data, packed::get_input_layout_size(layout));
  serialize_forward_input(input, layout, data);
  return true;
}

bool PackedForwardCodec::input_read(ForwardInput& input,
                                    const torch::Device& device,
                                    Stream* input_copy_stream) {
  const auto payload = read_shm_input_payload(data_, capacity_);
  const char* data_ptr = payload.data();
  RawInputLayoutHeader layout;
  if (!read_token_layout(data_ptr, payload.size(), layout)) {
    return false;
  }
  if (!input_copy_stream) {
    // Without a device-buffer session, tensor views need owned host storage
    // to outlive SHM reuse and unmapping.
    input.runtime.input_host_buffer =
        allocate_host_buffer(payload.size(), !device.is_cpu());
    data_ptr = static_cast<const char*>(std::memcpy(
        input.runtime.input_host_buffer.data_ptr(), data_ptr, payload.size()));
  }
  DeviceBufferSession session;
  session.stream_ = input_copy_stream;
  const bool decoded = deserialize_forward_input_payload(
      data_ptr, layout, input, device, input_copy_stream ? &session : nullptr);
  if (input_copy_stream) {
    CHECK_EQ(input_copy_stream->synchronize(), 0)
        << "failed to synchronize the packed input device copy";
  }
  return decoded;
}

bool PackedForwardCodec::write_token_output(
    const ForwardOutput& output,
    const std::vector<SpeculativeTokenStats>& speculative_token_stats) {
  const SampleOutput& sampled = output.sample_output;
  const torch::Tensor& tokens = sampled.next_tokens;
  const torch::Tensor& embeddings = sampled.embeddings;
  const auto sequence_count =
      validated_token_sequence_count(output, speculative_token_stats);
  if (!sequence_count) {
    LOG(ERROR) << "Invalid token shared-memory output layout";
    return false;
  }
  const int64_t row_count = *sequence_count;
  uint64_t payload_bytes = sizeof(uint64_t) + row_count * kMinimumRowBytes;
  for (const auto& row : sampled.mm_embeddings) {
    if (!measure_output_tensors(row, payload_bytes)) {
      LOG(ERROR) << "Invalid multimodal embedding tensor";
      return false;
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
  if (speculative) {
    for (int64_t row_index = 0; row_index < row_count; ++row_index) {
      const int64_t offset = row_index * token_columns;
      for (int64_t col = 0;
           col < token_columns && token_id_at(offset + col) >= 0;
           ++col) {
        payload_bytes += token_bytes;
      }
    }
  } else {
    payload_bytes += row_count * token_bytes;
  }
  payload_bytes += sizeof(uint64_t);
  for (const JsonObjectOutputError& error : output.json_object_errors) {
    payload_bytes += 2 * sizeof(uint64_t) + error.sample_sequence_id.size() +
                     error.message.size();
  }
  payload_bytes += sizeof(uint64_t) + expert_count * sizeof(int64_t);
  payload_bytes += sizeof(int64_t) + sizeof(bool);
  if (payload_bytes > capacity_) {
    LOG(ERROR) << "Token shared-memory output size exceeds segment capacity";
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
  char* cursor = data_;
  write_data(cursor, static_cast<uint64_t>(row_count));
  for (int64_t row_index = 0; row_index < row_count; ++row_index) {
    char* count_position = cursor;
    cursor += sizeof(uint64_t);
    int64_t token_index = 0;
    for (; token_index < token_columns; ++token_index) {
      const int64_t offset = row_index * token_columns + token_index;
      const int64_t token_id = token_id_at(offset);
      if (speculative && token_id < 0) {
        break;
      }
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
    write_data(count_position, static_cast<uint64_t>(token_index));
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
  write_data(cursor, /*has_application_output=*/false);
  CHECK_EQ(static_cast<uint64_t>(cursor - data_), payload_bytes);
  return true;
}

bool PackedForwardCodec::read_token_output(RawForwardOutput& output) {
  packed::Reader reader(data_, capacity_);
  RawForwardOutput decoded;
  uint64_t rows = 0;
  if (!reader.read_count(rows, kMinimumRowBytes)) {
    return false;
  }
  decoded.outputs.resize(rows);
  for (RawSampleOutput& row : decoded.outputs) {
    if (!read_raw_sample_output(reader, row)) {
      return false;
    }
  }
  bool has_application_output = false;
  if (!read_json_object_errors(reader, decoded.json_object_errors) ||
      !reader.read_vector(decoded.expert_load_data) ||
      !reader.read(decoded.prepared_token) ||
      !reader.read(has_application_output) || has_application_output) {
    LOG(ERROR) << "Invalid shared-memory output fields";
    return false;
  }
  output = std::move(decoded);
  return true;
}

}  // namespace xllm
