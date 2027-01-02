/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/kv_cache/transfer/mooncake_kv_transfer.h"

#include <glog/logging.h>

#include <algorithm>
#include <iterator>
#include <limits>
#include <sstream>
#include <unordered_set>

#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/kv_cache/storage/cache_layout_builder.h"
#include "core/kv_cache/storage/kv_cache_tensors.h"
#include "core/kv_cache/transfer/push_route.h"
#include "core/util/tensor_helper.h"
#include "util/net.h"
#include "util/uuid.h"

namespace xllm {

namespace {

// Scratch storage has all roles. Omit its extra index buffers so buffer
// IDs stay aligned with prefill on layers that reuse an earlier indexer.
bool is_scratch_index(const std::optional<CacheRegistrationContext>& context,
                      int64_t layer_id,
                      KVCacheTensorRole role) {
  if (!context || (role != KVCacheTensorRole::INDEX &&
                   role != KVCacheTensorRole::INDEX_SCALE)) {
    return false;
  }
  const auto& partition = context->partition;
  return partition.layerwise_split_size > 1 &&
         !partition.layers.at(layer_id).owns_index;
}

std::string get_merge_key(const uint64_t dst_cluster_id,
                          const std::string& dst_addr) {
  return std::to_string(dst_cluster_id) + "_" + dst_addr;
}

std::vector<std::string> collect_failed_request_ids(
    const std::unordered_map<std::string, KVTransfer::KVCacheInfo>& kv_infos,
    const std::unordered_set<std::string>& failed_transfer_keys) {
  size_t count = 0;
  for (const std::string& key : failed_transfer_keys) {
    count += kv_infos.at(key).request_ids().size();
  }
  std::vector<std::string> request_ids;
  request_ids.reserve(count);
  for (const std::string& key : failed_transfer_keys) {
    const std::vector<std::string>& ids = kv_infos.at(key).request_ids();
    request_ids.insert(request_ids.end(), ids.begin(), ids.end());
  }
  return request_ids;
}

void validate_virtual_kv_cache_global_offsets(
    const VirtualKVCacheLayerGlobalOffsets& offsets) {
  CHECK_EQ(offsets.k_offsets.empty(), offsets.v_offsets.empty());
  if (offsets.k_offsets.empty()) {
    CHECK(offsets.index_offsets.empty());
    return;
  }
  CHECK_EQ(offsets.k_offsets.size(), offsets.v_offsets.size());
  CHECK(offsets.index_offsets.empty() ||
        offsets.index_offsets.size() == offsets.k_offsets.size());
}

void merge_virtual_kv_cache_global_offsets(
    std::vector<VirtualKVCacheLayerGlobalOffsets>& merged_layer_offsets,
    const std::vector<VirtualKVCacheLayerGlobalOffsets>& layer_offsets) {
  if (layer_offsets.empty()) {
    return;
  }
  for (const VirtualKVCacheLayerGlobalOffsets& offsets : layer_offsets) {
    validate_virtual_kv_cache_global_offsets(offsets);
  }
  if (merged_layer_offsets.empty()) {
    merged_layer_offsets = layer_offsets;
    return;
  }

  CHECK_EQ(merged_layer_offsets.size(), layer_offsets.size());
  for (size_t layer_id = 0; layer_id < layer_offsets.size(); ++layer_id) {
    validate_virtual_kv_cache_global_offsets(merged_layer_offsets[layer_id]);
    auto& index_target = merged_layer_offsets[layer_id].index_offsets;
    const auto& index_source = layer_offsets[layer_id].index_offsets;
    auto& k_target = merged_layer_offsets[layer_id].k_offsets;
    const auto& k_source = layer_offsets[layer_id].k_offsets;
    if (!k_target.empty() && !k_source.empty()) {
      CHECK_EQ(index_target.empty(), index_source.empty());
    }
    index_target.reserve(index_target.size() + index_source.size());
    index_target.insert(
        index_target.end(), index_source.begin(), index_source.end());
    k_target.reserve(k_target.size() + k_source.size());
    k_target.insert(k_target.end(), k_source.begin(), k_source.end());

    std::vector<uint64_t>& v_target = merged_layer_offsets[layer_id].v_offsets;
    const std::vector<uint64_t>& v_source = layer_offsets[layer_id].v_offsets;
    v_target.reserve(v_target.size() + v_source.size());
    v_target.insert(v_target.end(), v_source.begin(), v_source.end());
  }
}

void merge_kv_info(
    std::unordered_map<std::string, KVTransfer::KVCacheInfo>& merged_kv_infos,
    const TransferKVInfo& info,
    const int32_t dst_rank) {
  uint64_t dst_cluster_id = info.remote_instance_info.cluster_ids[dst_rank];
  const std::string& dst_addr = info.remote_instance_info.addrs[dst_rank];
  std::string key = get_merge_key(dst_cluster_id, dst_addr);
  auto [it, inserted] = merged_kv_infos.try_emplace(std::move(key));
  KVTransfer::KVCacheInfo& kv_info = it->second;
  if (inserted) {
    kv_info.dst_addr = dst_addr;
  }
  for (const KVTransferMapping& src_mapping : info.mappings) {
    auto it = std::find_if(kv_info.mappings.begin(),
                           kv_info.mappings.end(),
                           [&src_mapping](const KVTransferMapping& mapping) {
                             return mapping.group_id == src_mapping.group_id;
                           });
    if (it == kv_info.mappings.end()) {
      kv_info.mappings.emplace_back(src_mapping);
      continue;
    }
    it->local_ids.insert(it->local_ids.end(),
                         src_mapping.local_ids.begin(),
                         src_mapping.local_ids.end());
    it->remote_ids.insert(it->remote_ids.end(),
                          src_mapping.remote_ids.begin(),
                          src_mapping.remote_ids.end());
  }
  kv_info.append_unique_request_id(info.request_id);
  merge_virtual_kv_cache_global_offsets(
      kv_info.dst_virtual_kv_cache_layer_global_offsets,
      info.dst_virtual_kv_cache_layer_global_offsets);
}

}  // namespace

// ============================================================================
// MooncakeKVTransferBase
// ============================================================================

MooncakeKVTransferBase::MooncakeKVTransferBase(
    std::unique_ptr<MooncakeKVTransferEngine> engine)
    : mooncake_te_(std::move(engine)) {
  std::string instance_ip = net::get_local_ip_addr();
  cluster_id_ =
      net::convert_ip_port_to_uint64(instance_ip, mooncake_te_->listen_port());
  ShortUUID uuid;
  incarnation_id_ = uuid.random();
}

bool MooncakeKVTransferBase::initialize() {
  addr_ = mooncake_te_->initialize();
  return !addr_.empty();
}

void MooncakeKVTransferBase::configure_cache_layout(
    const ParallelArgs& parallel_args,
    const ModelCacheLayout& model_layout,
    std::string checkpoint_id) {
  CHECK_GT(parallel_args.dp_size(), 0);
  CHECK_GT(parallel_args.cp_size(), 0);
  CHECK_GT(parallel_args.world_size(), 0);
  const int64_t group_count =
      static_cast<int64_t>(parallel_args.dp_size()) * parallel_args.cp_size();
  CHECK_EQ(parallel_args.world_size() % group_count, 0);

  CacheRegistrationContext context;
  const int32_t tp_size = parallel_args.world_size() / group_count;
  const int32_t dp_group_size = parallel_args.cp_size() * tp_size;
  const int32_t rank_in_dp = parallel_args.rank() % dp_group_size;
  context.coordinates.dp_rank = parallel_args.rank() / dp_group_size;
  context.coordinates.dp_size = parallel_args.dp_size();
  context.coordinates.tp_rank = rank_in_dp % tp_size;
  context.coordinates.tp_size = tp_size;
  context.coordinates.cp_rank = rank_in_dp / tp_size;
  context.coordinates.cp_size = parallel_args.cp_size();
  context.coordinates.kv_split_rank = parallel_args.kv_split_rank();
  context.coordinates.kv_split_size = parallel_args.kv_split_size_effective();

  context.tensor_layout = model_layout.tensor_layout_context(
      context.coordinates.tp_rank, context.coordinates.tp_size);
  context.layout_family = context.tensor_layout.head_major_layout
                              ? "head_token_dim"
                              : "token_head_dim";

  if (model_layout.grouped_kv_reuse()) {
    context.layout_family = kSourcePartitionFamily;
  }
#if defined(USE_NPU)
  context.backend = "npu";
#elif defined(USE_MLU)
  context.backend = "mlu";
#elif defined(USE_DCU)
  context.backend = "dcu";
#else
  context.backend = "cpu";
#endif
  context.fingerprint = model_layout.fingerprint();
  context.partition = model_layout.partition_manifest(std::move(checkpoint_id));
  for (const auto& row : model_layout.allocation_rows()) {
    if (row.packing() != CachePacking::PLAIN) {
      context.packing.emplace(
          std::make_pair(
              cache_group_id(row.pool()),
              static_cast<int32_t>(
                  static_cast<KVCacheTensorRole::Value>(row.role()))),
          row.packing());
    }
  }
  pending_registration_context_ = std::move(context);
}

void MooncakeKVTransferBase::get_cache_info(uint64_t& cluster_id,
                                            std::string& addr) {
  cluster_id = cluster_id_;
  addr = addr_;

  LOG(INFO) << "get_cache_info success, cluster_id=" << cluster_id_
            << ", addr=" << addr_;
}

bool MooncakeKVTransferBase::link_clusters(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& remote_addrs,
    const std::vector<uint16_t>& ports) {
  if (cluster_ids.size() != ports.size()) {
    LOG(ERROR) << "MoonCake link endpoint and port counts differ.";
    return false;
  }
  return mooncake_te_->link_sessions(cluster_ids, remote_addrs);
}

bool MooncakeKVTransferBase::unlink_cluster(const uint64_t& cluster_id,
                                            const std::string& remote_addr,
                                            const uint16_t port,
                                            bool force_flag) {
  LOG(INFO) << "unlink_cluster, cluster_id=" << cluster_id
            << ", remote_addr=" << remote_addr;

  return mooncake_te_->close_session(cluster_id, remote_addr);
}

// ============================================================================
// MooncakeKVTransferDefault
// ============================================================================

MooncakeKVTransferDefault::MooncakeKVTransferDefault(
    std::unique_ptr<MooncakeKVTransferEngine> engine)
    : MooncakeKVTransferBase(std::move(engine)) {}

void MooncakeKVTransferDefault::register_kv_cache(
    const std::vector<KVCache>& kv_caches,
    const KVCacheShape& kv_cache_shape,
    torch::ScalarType,
    CacheNamespace cache_namespace) {
  CHECK(!kv_caches.empty()) << "KV cache registration requires caches.";
  BufLayout& registered_layout =
      cache_namespace == CacheNamespace::MAIN ? main_layout_ : spec_layout_;
  CHECK(registered_layout.empty())
      << "KV cache namespace is already registered.";
  if (cache_namespace == CacheNamespace::SPEC_DRAFT) {
    CHECK(!main_layout_.empty())
        << "Main KV cache must be registered before spec draft KV cache.";
    if (pending_registration_context_) {
      CHECK(!local_cache_layout_.tensors.empty())
          << "Main cache layout must be published before SPEC_DRAFT.";
      CHECK_EQ(local_cache_layout_.backend,
               pending_registration_context_->backend);
      CHECK_EQ(local_cache_layout_.layout_family,
               pending_registration_context_->layout_family);
    }
  }

  const int64_t num_layers = static_cast<int64_t>(kv_caches.size());
  const int64_t ssm_checkpoint_stride =
      kv_cache_shape.linear_ssm_checkpoint_stride();
  if (pending_registration_context_.has_value()) {
    CacheTensorLayoutContext& tensor_layout =
        pending_registration_context_->tensor_layout;
    tensor_layout.linear_ssm_checkpoint_stride = ssm_checkpoint_stride;
    // The shape carries the actual producer layout, including compressed KPool
    // and draft caches. K/V blocks still cover the original token capacity.
    tensor_layout.index_block_capacity = 0;
    if (kv_cache_shape.kpool_layout() ==
            KPoolCacheLayout::COMPRESSED_WITH_TAIL &&
        kv_cache_shape.has_index_cache_shape()) {
      const int64_t token_axis = tensor_layout.head_major_layout ? 2 : 1;
      tensor_layout.index_block_capacity =
          kv_cache_shape.index_cache_shape().at(token_axis);
    }
    if (cache_namespace == CacheNamespace::MAIN &&
        kv_cache_shape.has_kpool_tail_shape()) {
      const auto& tail_shape = kv_cache_shape.kpool_tail_shape();
      CHECK_GE(tail_shape.size(), 4U);
      pending_registration_context_->fingerprint +=
          "|compressed_kpool_tail:" + std::to_string(tail_shape.back()) + ":" +
          std::to_string(tail_shape[2]) + ":" +
          std::to_string(tensor_layout.block_token_capacity);
    }
  }

  const bool split_layers =
      cache_namespace == CacheNamespace::MAIN &&
      pending_registration_context_ &&
      pending_registration_context_->partition.layerwise_split_size > 1;
  std::unordered_map<void*, int64_t> shared_buffers;
  BufLayout layout(kv_caches.size());
  std::vector<void*> addrs;
  std::vector<size_t> lens;
  std::vector<uint64_t> buf_bytes;
  addrs.reserve(kv_caches.size() * 4);
  lens.reserve(kv_caches.size() * 4);
  buf_bytes.reserve(kv_caches.size() * 4);
  auto tensor_lifetime = std::make_shared<std::vector<torch::Tensor>>();
  tensor_lifetime->reserve(kv_caches.size() * 4);

  std::vector<CacheTensorManifest> tensor_manifests;
  for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
    const std::vector<KVCacheTensor> transfer_tensors =
        kv_caches[static_cast<size_t>(layer_id)].get_cache_tensors();
    std::vector<RegisteredBufferDesc>& layer_buffers =
        layout[static_cast<size_t>(layer_id)];
    layer_buffers.reserve(transfer_tensors.size());
    for (const KVCacheTensor& cache_tensor : transfer_tensors) {
      if (cache_namespace == CacheNamespace::MAIN &&
          is_scratch_index(
              pending_registration_context_, layer_id, cache_tensor.role)) {
        continue;
      }
      const torch::Tensor& tensor = cache_tensor.tensor;
      CHECK(tensor.defined() && tensor.numel() > 0)
          << "Mooncake cache tensor must be allocated, layer=" << layer_id
          << ", role=" << cache_tensor.role.to_string();
      CHECK_GT(tensor.dim(), 0);
      CHECK(tensor.is_contiguous())
          << "Mooncake registration requires a contiguous cache tensor";
      const int64_t physical_row_count = tensor.size(0);
      const int64_t rows_per_resource =
          cache_tensor.role == KVCacheTensorRole::SSM ? ssm_checkpoint_stride
                                                      : 1;
      CHECK_EQ(physical_row_count % rows_per_resource, 0)
          << "Cache tensor physical rows must be divisible by its logical "
             "resource geometry, role="
          << cache_tensor.role.to_string();
      const int64_t resource_count = physical_row_count / rows_per_resource;
      const size_t logical_bytes = tensor.nbytes();
      const size_t element_size = tensor.element_size();
      const int64_t storage_offset = tensor.storage_offset();
      const size_t storage_bytes = tensor.storage().nbytes();
      CHECK_GE(storage_bytes, logical_bytes)
          << "Mooncake registration exceeds tensor storage capacity";
      CHECK_LE(static_cast<uint64_t>(storage_offset),
               (storage_bytes - logical_bytes) / element_size)
          << "Mooncake registration exceeds tensor storage capacity";

      // Unowned layers alias one scratch allocation. Mooncake assigns a
      // single segment buffer ID to each distinct address.
      int64_t buffer_id = registered_buffers_;
      if (split_layers) {
        buffer_id = shared_buffers.try_emplace(tensor.data_ptr(), buffer_id)
                        .first->second;
      }
      if (buffer_id == registered_buffers_) {
        addrs.emplace_back(tensor.data_ptr());
        lens.emplace_back(logical_bytes);
        buf_bytes.emplace_back(logical_bytes / resource_count);
        tensor_lifetime->emplace_back(tensor);
        ++registered_buffers_;
      }
      layer_buffers.emplace_back(RegisteredBufferDesc{
          buffer_id, cache_tensor.role, cache_tensor.group_id});
      if (pending_registration_context_.has_value()) {
        KVCacheTensor described_tensor = cache_tensor;
        std::string descriptor_error;
        CHECK(
            describe_cache_tensor(pending_registration_context_->tensor_layout,
                                  &described_tensor,
                                  &descriptor_error))
            << "Failed to describe cache tensor, layer=" << layer_id
            << ", role=" << cache_tensor.role.to_string() << ": "
            << descriptor_error;
        CacheTensorManifest tensor_manifest;
        tensor_manifest.cache_namespace = cache_namespace;
        tensor_manifest.layer_id = layer_id;
        tensor_manifest.role = static_cast<int32_t>(
            static_cast<KVCacheTensorRole::Value>(cache_tensor.role));
        tensor_manifest.group_id = cache_tensor.group_id;
        tensor_manifest.mooncake_buffer_id = buffer_id;
        tensor_manifest.scalar_type =
            static_cast<int32_t>(tensor.scalar_type());
        tensor_manifest.element_bytes = element_size;
        tensor_manifest.shape = tensor.sizes().vec();
        tensor_manifest.stride = tensor.strides().vec();
        tensor_manifest.storage_offset_bytes = 0;
        tensor_manifest.contiguous = true;
        tensor_manifest.resource_count = static_cast<uint64_t>(resource_count);
        tensor_manifest.physical_rows_per_resource =
            static_cast<uint64_t>(rows_per_resource);
        tensor_manifest.resource_stride_bytes =
            static_cast<uint64_t>(tensor.stride(/*dim=*/0)) * element_size *
            static_cast<uint64_t>(rows_per_resource);
        tensor_manifest.buffer_bytes = logical_bytes;
        tensor_manifest.block_token_capacity =
            pending_registration_context_->tensor_layout.block_token_capacity;
        tensor_manifest.explicit_resource_offsets = false;
        tensor_manifest.shard =
            std::move(described_tensor.shard_descriptor.value());
        tensor_manifests.emplace_back(std::move(tensor_manifest));
      }
    }
    CHECK(!layer_buffers.empty())
        << "No Mooncake cache tensor registered at layer " << layer_id;
  }
  CHECK(mooncake_te_->register_memory(std::move(addrs),
                                      std::move(lens),
                                      std::move(buf_bytes),
                                      std::move(tensor_lifetime)))
      << "Mooncake KV cache registration failed";
  registered_layout = std::move(layout);
  if (pending_registration_context_.has_value()) {
    publish_cache_layout(std::move(tensor_manifests));
  }
}

void MooncakeKVTransferBase::publish_cache_layout(
    std::vector<CacheTensorManifest> tensor_manifests) {
  CHECK(!tensor_manifests.empty());
  auto& registration_context = pending_registration_context_.value();
  const auto ns = tensor_manifests.front().cache_namespace;
  for (auto& tensor : tensor_manifests) {
    const auto it =
        registration_context.packing.find({tensor.group_id, tensor.role});
    if (it != registration_context.packing.end()) {
      tensor.packing = it->second;
    }
  }
  if (ns == CacheNamespace::MAIN) {
    local_cache_layout_.partitions.clear();
    local_cache_layout_.tensors = std::move(tensor_manifests);
    local_cache_layout_.schema_version = kCacheLayoutSchemaVersion;
    local_cache_layout_.incarnation_id = incarnation_id_;
    local_cache_layout_.fingerprint = registration_context.fingerprint;
    local_cache_layout_.backend = registration_context.backend;
    local_cache_layout_.layout_family = registration_context.layout_family;
    local_cache_layout_.cluster_id = cluster_id_;
    local_cache_layout_.addr = addr_;
    local_cache_layout_.listen_port = mooncake_te_->listen_port();
    local_cache_layout_.coordinates = registration_context.coordinates;
  } else {
    local_cache_layout_.fingerprint.append("|spec:");
    local_cache_layout_.fingerprint.append(registration_context.fingerprint);
    local_cache_layout_.tensors.insert(
        local_cache_layout_.tensors.end(),
        std::make_move_iterator(tensor_manifests.begin()),
        std::make_move_iterator(tensor_manifests.end()));
  }
  local_cache_layout_.partitions.emplace(
      ns, std::move(registration_context.partition));
  pending_registration_context_.reset();
  local_cache_layout_.layout_generation = ++layout_generation_;
  const Status status =
      mooncake_te_->set_local_cache_layout(local_cache_layout_);
  CHECK(status.ok()) << "Failed to publish cache layout: " << status.message();
}

bool MooncakeKVTransferDefault::pull_kv_blocks(
    const uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings) {
  CHECK(!main_layout_.empty()) << "KV cache is not registered.";

  if (local_cache_layout_.uses_source_partitions()) {
    return mooncake_te_->pull_source_partitions(
        local_cache_layout_, src_cluster_id, src_addr, mappings);
  }

  std::unordered_map<int32_t, const KVTransferMapping*> mappings_by_group;
  mappings_by_group.reserve(mappings.size());
  for (const KVTransferMapping& mapping : mappings) {
    if (mapping.local_ids.size() != mapping.remote_ids.size()) {
      LOG(ERROR) << "KV cache mapping size mismatch, group_id="
                 << mapping.group_id << ", local=" << mapping.local_ids.size()
                 << ", remote=" << mapping.remote_ids.size();
      return false;
    }
    if (!mappings_by_group.emplace(mapping.group_id, &mapping).second) {
      LOG(ERROR) << "Duplicate KV cache transfer mapping, group_id="
                 << mapping.group_id;
      return false;
    }
  }

  std::vector<MooncakeTransferEngine::BufferTransferMapping> buffer_mappings;
  // Prefill registers each layer in full, including layers skipped here.
  uint64_t prefill_buffer_id = 0;
  for (const auto* layout : {&main_layout_, &spec_layout_}) {
    for (size_t layer_id = 0; layer_id < layout->size(); ++layer_id) {
      if (layout == &main_layout_ &&
          !local_cache_layout_.owns_layer(/*ns=*/CacheNamespace::MAIN,
                                          layer_id)) {
        prefill_buffer_id += (*layout)[layer_id].size();
        continue;
      }
      for (const auto& buffer : (*layout)[layer_id]) {
        const auto mapping_it = mappings_by_group.find(buffer.group_id);
        if (mapping_it == mappings_by_group.end()) {
          LOG(ERROR) << "Missing KV cache transfer mapping, layer=" << layer_id
                     << ", buf_id=" << buffer.buf_id
                     << ", role=" << buffer.role.to_string()
                     << ", group_id=" << buffer.group_id;
          return false;
        }
        const KVTransferMapping& mapping = *mapping_it->second;
        if (!mapping.local_ids.empty()) {
          buffer_mappings.push_back({buffer.buf_id,
                                     mapping.local_ids,
                                     mapping.remote_ids,
                                     prefill_buffer_id});
        }
        ++prefill_buffer_id;
      }
    }
  }
  const bool success = mooncake_te_->move_memory_groups(
      src_addr, buffer_mappings, MooncakeTransferEngine::MoveOpcode::READ);
  if (!success) {
    LOG(ERROR) << "Pull KV cache mappings failed.";
    return false;
  }
  VLOG(1) << "[Mooncake][PDTransfer] direction=pull, cluster_id="
          << src_cluster_id << ", remote=" << src_addr
          << ", mapping_groups=" << mappings.size()
          << ", buffers=" << buffer_mappings.size() << ", success=true";
  return true;
}

void MooncakeKVTransferBase::merge_kv_blocks(
    std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
    const std::vector<TransferKVInfo>& transfer_kv_infos) {
  for (const TransferKVInfo& info : transfer_kv_infos) {
    const int32_t dst_dp_size = info.remote_instance_info.dp_size;
    const int32_t dst_world_size =
        static_cast<int32_t>(info.remote_instance_info.cluster_ids.size());
    if (dst_dp_size <= 0 || dst_world_size <= 0 ||
        dst_world_size % dst_dp_size != 0 || info.dp_rank < 0 ||
        info.dp_rank >= dst_dp_size ||
        info.remote_instance_info.addrs.size() !=
            info.remote_instance_info.cluster_ids.size()) {
      LOG(ERROR) << "Invalid destination topology while merging KV regions.";
      continue;
    }
    const int32_t dst_tp_size = dst_world_size / dst_dp_size;
    const int32_t begin = info.dp_rank * dst_tp_size;
    const int32_t end = begin + dst_tp_size;
    for (int32_t dst_rank = begin; dst_rank < end; ++dst_rank) {
      merge_kv_info(merged_kv_infos, info, dst_rank);
    }
  }
}

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
std::vector<std::string> MooncakeKVTransferDefault::push_kv_blocks(
    std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
    std::shared_ptr<KVPushSynchronizerImpl>& layer_synchronizer,
    CacheNamespace cache_namespace,
    int32_t kv_split_rank,
    int32_t kv_split_size) {
  const BufLayout& layout =
      cache_namespace == CacheNamespace::MAIN ? main_layout_ : spec_layout_;
  CHECK(!layout.empty()) << "KV cache is not registered.";
  const int64_t num_layers = static_cast<int64_t>(layout.size());

  std::vector<std::string> keys;
  keys.reserve(merged_kv_infos.size());
  for (const auto& pair : merged_kv_infos) {
    keys.push_back(pair.first);
  }
  if (kv_split_size > 1) {
    keys = rotate_dst_rank(keys, kv_split_rank);
  }

  std::unordered_set<std::string> failed_transfer_keys;
  for (int64_t layer_index = 0; layer_index < num_layers; ++layer_index) {
    if (!layer_synchronizer->synchronize_layer(layer_index)) {
      LOG(ERROR) << "Synchronize KV cache layer failed, layer=" << layer_index;
      failed_transfer_keys.insert(keys.begin(), keys.end());
      continue;
    }
    for (const std::string& key : keys) {
      if (failed_transfer_keys.contains(key)) {
        continue;
      }
      const KVCacheInfo& kv_info = merged_kv_infos.at(key);
      std::vector<ByteRegion> regions;
      const Status bind_status =
          mooncake_te_->bind_outgoing_regions(kv_info.dst_addr,
                                              kv_info.mappings,
                                              cache_namespace,
                                              layer_index,
                                              &regions);
      if (!bind_status.ok()) {
        LOG(ERROR) << "Bind KV byte regions failed, layer=" << layer_index
                   << ", destination=" << kv_info.dst_addr << ": "
                   << bind_status.message();
        failed_transfer_keys.insert(key);
        continue;
      }
      if (regions.empty()) {
        continue;
      }
      const bool success = mooncake_te_->move_memory_regions(
          kv_info.dst_addr, regions, MooncakeTransferEngine::MoveOpcode::WRITE);
      if (!success) {
        LOG(ERROR) << "Push KV byte regions failed, layer=" << layer_index
                   << ", destination=" << kv_info.dst_addr;
        failed_transfer_keys.insert(key);
      }
    }
  }
  VLOG(1) << "[Mooncake][PDTransfer] direction=push, destinations="
          << keys.size() << ", layers=" << num_layers
          << ", failed_tasks=" << failed_transfer_keys.size();
  return collect_failed_request_ids(merged_kv_infos, failed_transfer_keys);
}
#endif

// ============================================================================
// MooncakeVmmKVTransfer
// ============================================================================

MooncakeVmmKVTransfer::MooncakeVmmKVTransfer(
    uint16_t listen_port,
    const torch::Device& device,
    std::string model_id,
    std::unique_ptr<VmmKVTransferProvider> memory_provider)
    : MooncakeKVTransferBase(
          std::make_unique<MooncakeKVTransferEngine>(listen_port, device)),
      model_id_(std::move(model_id)),
      memory_provider_(std::move(memory_provider)) {
  CHECK(!model_id_.empty());
  CHECK(memory_provider_ != nullptr);
}

void MooncakeVmmKVTransfer::register_kv_cache(
    const std::vector<KVCache>& kv_caches,
    const KVCacheShape& kv_cache_shape,
    torch::ScalarType dtype,
    CacheNamespace cache_namespace) {
  CHECK(cache_namespace == CacheNamespace::MAIN)
      << "VMM transfer requires the main cache namespace.";
  const int64_t num_layers = static_cast<int64_t>(kv_caches.size());
  const bool source_partitions =
      pending_registration_context_ &&
      pending_registration_context_->layout_family == kSourcePartitionFamily;
  const VmmKVTransferRegion memory_region = memory_provider_->memory_region();
  CHECK(memory_region.fully_resident || memory_region.elastic)
      << "Mooncake KV transfer requires a fully resident global arena; "
         "elastic providers must support pinned page ranges";
  CHECK(memory_region.base_address != nullptr);
  CHECK_GT(memory_region.size_bytes, 0);

  const bool page_ranges = memory_region.elastic || source_partitions;
  std::vector<CacheTensorManifest> tensor_manifests;
  if (pending_registration_context_) {
    const auto& tensor_layout = pending_registration_context_->tensor_layout;
    CHECK_GT(memory_region.page_size_bytes, 0);
    tensor_manifests.reserve(kv_caches.size() * 3);
    for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
      const std::vector<KVCacheTensor> transfer_tensors =
          kv_caches[static_cast<size_t>(layer_id)].get_cache_tensors();
      for (const KVCacheTensor& cache_tensor : transfer_tensors) {
        CHECK(source_partitions ||
              cache_tensor.role == KVCacheTensorRole::KEY ||
              cache_tensor.role == KVCacheTensorRole::VALUE ||
              cache_tensor.role == KVCacheTensorRole::INDEX)
            << "VirtualMemory MoonCake transfer supports only K/V/INDEX "
               "tensors, "
               "role="
            << cache_tensor.role.to_string();
        const torch::Tensor& tensor = cache_tensor.tensor;
        CHECK(tensor.defined() && tensor.numel() > 0);
        CHECK(tensor.is_contiguous());
        CHECK_GT(tensor.dim(), 0);
        const int64_t resource_count = tensor.size(0);
        CHECK_GT(resource_count, 0);
        const uint64_t tensor_bytes = static_cast<uint64_t>(tensor.nbytes());
        CHECK_EQ(tensor_bytes % static_cast<uint64_t>(resource_count), 0);
        const uint64_t resource_stride =
            tensor_bytes / static_cast<uint64_t>(resource_count);
        if (!page_ranges) {
          CHECK_LE(resource_stride, memory_region.page_size_bytes)
              << "VirtualMemory transfer tensor blocks must fit one page";
          CHECK_EQ(memory_region.page_size_bytes % resource_stride, 0)
              << "VirtualMemory transfer tensor blocks must divide the page "
                 "size";
        }

        KVCacheTensor described_tensor = cache_tensor;
        std::string descriptor_error;
        CHECK(describe_cache_tensor(
            tensor_layout, &described_tensor, &descriptor_error))
            << "Failed to describe VirtualMemory cache tensor, layer="
            << layer_id << ", role=" << cache_tensor.role.to_string() << ": "
            << descriptor_error;

        CacheTensorManifest manifest;
        manifest.cache_namespace = CacheNamespace::MAIN;
        manifest.layer_id = layer_id;
        manifest.role = static_cast<int32_t>(
            static_cast<KVCacheTensorRole::Value>(cache_tensor.role));
        manifest.group_id = cache_tensor.group_id;
        manifest.mooncake_buffer_id = 0;
        manifest.scalar_type = static_cast<int32_t>(tensor.scalar_type());
        manifest.element_bytes = tensor.element_size();
        manifest.shape = tensor.sizes().vec();
        manifest.stride = tensor.strides().vec();
        manifest.contiguous = true;
        manifest.resource_count = static_cast<uint64_t>(resource_count);
        manifest.resource_stride_bytes = resource_stride;
        manifest.buffer_bytes = static_cast<uint64_t>(memory_region.size_bytes);
        manifest.block_token_capacity = tensor_layout.block_token_capacity;
        manifest.explicit_resource_offsets = true;
        manifest.shard = std::move(described_tensor.shard_descriptor.value());
        tensor_manifests.emplace_back(std::move(manifest));
      }
    }
  }

  if (page_ranges) {
    CHECK(pending_registration_context_)
        << "Elastic transfer requires a negotiated cache layout";
  } else {
    const std::vector<int64_t>& key_cache_shape =
        kv_cache_shape.key_cache_shape();

    CHECK(!key_cache_shape.empty());
    const int64_t data_size =
        static_cast<int64_t>(torch::scalarTypeToTypeMeta(dtype).itemsize());
    int64_t count_per_block = 1;
    for (size_t i = 1; i < key_cache_shape.size(); ++i) {
      CHECK_GT(key_cache_shape[i], 0);
      CHECK_LE(count_per_block,
               std::numeric_limits<int64_t>::max() / key_cache_shape[i]);
      count_per_block *= key_cache_shape[i];
    }
    CHECK_LE(count_per_block, std::numeric_limits<int64_t>::max() / data_size);
    const auto size_per_block =
        static_cast<uint64_t>(count_per_block * data_size);

    std::vector<void*> addrs = {memory_region.base_address};
    std::vector<size_t> lens = {memory_region.size_bytes};
    std::vector<uint64_t> buf_bytes = {size_per_block};

    if (!mooncake_te_->register_memory(std::move(addrs),
                                       std::move(lens),
                                       std::move(buf_bytes),
                                       memory_region.lifetime)) {
      LOG(FATAL) << "register GlobalVirtualMemoryRegion failed";
    }

    LOG(INFO) << "Registered VMM KV cache, total_size="
              << memory_region.size_bytes
              << ", size_per_block=" << size_per_block;
  }
  num_layers_ = num_layers;
  if (pending_registration_context_) {
    pending_registration_context_->layout_family +=
        page_ranges ? kVirtualPageRangeSuffix : "_virtual_memory_v2";
    publish_cache_layout(std::move(tensor_manifests));
    const Status provider_status =
        mooncake_te_->set_vmm_provider(model_id_, memory_provider_);
    CHECK(provider_status.ok()) << provider_status.message();
  }
}

bool MooncakeVmmKVTransfer::pull_kv_blocks(
    const uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings) {
  const KVTransferMapping* kv_mapping = nullptr;
  if (!local_cache_layout_.uses_source_partitions()) {
    for (const KVTransferMapping& candidate : mappings) {
      if (candidate.group_id == cache_group_id(BlockType::KV)) {
        if (kv_mapping != nullptr ||
            candidate.local_ids.size() != candidate.remote_ids.size()) {
          LOG(ERROR) << "Invalid VirtualMemory PULL KV mapping";
          return false;
        }
        kv_mapping = &candidate;
        continue;
      }
      if (!candidate.local_ids.empty() || !candidate.remote_ids.empty()) {
        LOG(ERROR)
            << "VirtualMemory PULL only supports empty auxiliary mappings";
        return false;
      }
    }
    if (kv_mapping == nullptr) {
      LOG(ERROR) << "Invalid VirtualMemory PULL KV mapping";
      return false;
    }
    if (kv_mapping->local_ids.empty()) {
      return true;
    }
  }
  if (local_cache_layout_.uses_page_ranges()) {
    auto transfer = mooncake_te_->prepare_page_transfer(
        local_cache_layout_, src_addr, mappings, src_cluster_id);
    if (!transfer ||
        transfer->layers.size() != static_cast<size_t>(num_layers_)) {
      return false;
    }
    for (const auto& layer : transfer->layers) {
      if (layer.empty() || !mooncake_te_->move_page_ranges(
                               src_addr,
                               transfer->local_base,
                               transfer->remote_base,
                               layer,
                               MooncakeTransferEngine::MoveOpcode::READ)) {
        return false;
      }
    }
    return true;
  }

  const KVTransferMapping& mapping = *kv_mapping;

  // Each source worker resolves its own physical mapping. Matching logical
  // block IDs on the two instances do not imply matching physical pages.
  WorkerCacheLayoutManifest source_manifest;
  std::vector<VirtualKVCacheLayerGlobalOffsets> source_offsets;
  VmmKVPullSession pull_session;
  if (!mooncake_te_->get_remote_virtual_offsets(src_cluster_id,
                                                src_addr,
                                                mapping.remote_ids,
                                                &source_manifest,
                                                &source_offsets,
                                                &pull_session) ||
      source_offsets.size() != static_cast<size_t>(num_layers_)) {
    LOG(ERROR) << "Failed to resolve VirtualMemory PULL source offsets";
    return false;
  }

  ReshardPlanTemplate plan;
  const Status plan_status = ReshardPlanner().build_native_pull_plan(
      local_cache_layout_, source_manifest, &plan);
  if (!plan_status.ok()) {
    LOG(ERROR) << "Invalid VirtualMemory PULL layout: "
               << plan_status.message();
    return false;
  }

  // Validate all layers before writing any destination cache data.
  std::vector<std::vector<ByteRegion>> layer_regions;
  layer_regions.resize(static_cast<size_t>(num_layers_));
  RequestRegionBinder binder;
  for (int64_t layer_id = 0; layer_id < num_layers_; ++layer_id) {
    const size_t layer_index = static_cast<size_t>(layer_id);
    std::vector<ExplicitResourceMapping> explicit_mappings;
    if (!build_explicit_mappings(mapping,
                                 source_offsets[layer_index],
                                 layer_id,
                                 explicit_mappings)) {
      return false;
    }
    const Status bind_status =
        binder.bind_explicit(plan,
                             explicit_mappings,
                             CacheNamespace::MAIN,
                             layer_id,
                             &layer_regions[layer_index]);
    if (!bind_status.ok() || layer_regions[layer_index].empty()) {
      LOG(ERROR) << "Bind VirtualMemory PULL regions failed, layer=" << layer_id
                 << ": " << bind_status.message();
      return false;
    }
  }

  for (const std::vector<ByteRegion>& regions : layer_regions) {
    if (!mooncake_te_->move_memory_regions_with_session(
            src_addr,
            pull_session,
            regions,
            MooncakeTransferEngine::MoveOpcode::READ)) {
      LOG(ERROR) << "VirtualMemory PULL transfer failed, source=" << src_addr;
      return false;
    }
  }
  VLOG(1) << "[Mooncake][PDTransfer] direction=pull, virtual_memory=true, "
             "cluster_id="
          << src_cluster_id << ", remote=" << src_addr
          << ", blocks=" << mapping.local_ids.size() << ", success=true";
  return true;
}

bool MooncakeVmmKVTransfer::build_explicit_mappings(
    const KVTransferMapping& mapping,
    const VirtualKVCacheLayerGlobalOffsets& remote_offsets,
    int64_t layer_id,
    std::vector<ExplicitResourceMapping>& explicit_mappings) const {
  if (remote_offsets.k_offsets.size() != mapping.local_ids.size() ||
      remote_offsets.v_offsets.size() != mapping.local_ids.size() ||
      (!remote_offsets.index_offsets.empty() &&
       remote_offsets.index_offsets.size() != mapping.local_ids.size())) {
    LOG(ERROR) << "VirtualMemory remote offset count mismatch, layer="
               << layer_id;
    return false;
  }

  explicit_mappings.clear();
  explicit_mappings.reserve(remote_offsets.index_offsets.empty() ? 2 : 3);
  const auto append_mapping = [&](KVCacheTensorRole role,
                                  const std::vector<uint64_t>& offsets) {
    ExplicitResourceMapping explicit_mapping;
    explicit_mapping.group_id = mapping.group_id;
    explicit_mapping.role =
        static_cast<int32_t>(static_cast<KVCacheTensorRole::Value>(role));
    explicit_mapping.local_ids = mapping.local_ids;
    explicit_mapping.remote_ids = mapping.remote_ids;
    explicit_mapping.remote_offsets = offsets;
    explicit_mapping.local_offsets.reserve(mapping.local_ids.size());
    explicit_mappings.emplace_back(std::move(explicit_mapping));
  };
  append_mapping(KVCacheTensorRole::KEY, remote_offsets.k_offsets);
  append_mapping(KVCacheTensorRole::VALUE, remote_offsets.v_offsets);
  if (!remote_offsets.index_offsets.empty()) {
    append_mapping(KVCacheTensorRole::INDEX, remote_offsets.index_offsets);
  }
  for (uint64_t block_id : mapping.local_ids) {
    const auto local_offsets = memory_provider_->get_global_offsets_for_block(
        model_id_, layer_id, block_id);
    if (!local_offsets.has_value() ||
        local_offsets->index_offset.has_value() !=
            !remote_offsets.index_offsets.empty()) {
      LOG(ERROR) << "Invalid VirtualMemory local mapping or INDEX ownership, "
                    "layer="
                 << layer_id << ", block=" << block_id;
      return false;
    }
    explicit_mappings[0].local_offsets.emplace_back(local_offsets->k_offset);
    explicit_mappings[1].local_offsets.emplace_back(local_offsets->v_offset);
    if (local_offsets->index_offset.has_value()) {
      explicit_mappings[2].local_offsets.emplace_back(
          *local_offsets->index_offset);
    }
  }

  return true;
}

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
std::vector<std::string> MooncakeVmmKVTransfer::push_kv_blocks(
    std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
    std::shared_ptr<KVPushSynchronizerImpl>& layer_synchronizer,
    CacheNamespace,
    int32_t kv_split_rank,
    int32_t kv_split_size) {
  std::vector<std::string> keys;
  keys.reserve(merged_kv_infos.size());
  for (const auto& pair : merged_kv_infos) {
    keys.push_back(pair.first);
  }
  if (kv_split_size > 1) {
    keys = rotate_dst_rank(keys, kv_split_rank);
  }

  std::unordered_map<std::string, VirtualKVTransfer> page_transfers;
  std::unordered_set<std::string> failed_transfer_keys;
  for (int64_t layer_index = 0; layer_index < num_layers_; ++layer_index) {
    if (!layer_synchronizer->synchronize_layer(layer_index)) {
      LOG(ERROR) << "Synchronize VirtualMemory KV cache layer failed, layer="
                 << layer_index;
      failed_transfer_keys.insert(keys.begin(), keys.end());
      continue;
    }

    for (const std::string& key : keys) {
      if (failed_transfer_keys.find(key) != failed_transfer_keys.end()) {
        continue;
      }
      const KVCacheInfo& kv_info = merged_kv_infos.at(key);
      if (local_cache_layout_.uses_page_ranges()) {
        if (layer_index == 0) {
          auto transfer =
              mooncake_te_->prepare_page_transfer(local_cache_layout_,
                                                  kv_info.dst_addr,
                                                  kv_info.mappings,
                                                  std::nullopt);
          if (!transfer ||
              (!transfer->layers.empty() &&
               transfer->layers.size() != static_cast<size_t>(num_layers_))) {
            failed_transfer_keys.insert(key);
            continue;
          }
          page_transfers.emplace(key, std::move(*transfer));
        }
        const auto& transfer = page_transfers.at(key);
        if (!transfer.layers.empty() && !transfer.layers[layer_index].empty() &&
            !mooncake_te_->move_page_ranges(
                kv_info.dst_addr,
                transfer.local_base,
                transfer.remote_base,
                transfer.layers[layer_index],
                MooncakeTransferEngine::MoveOpcode::WRITE)) {
          failed_transfer_keys.insert(key);
        }
        continue;
      }

      const auto mapping_it = std::find_if(
          kv_info.mappings.begin(),
          kv_info.mappings.end(),
          [](const KVTransferMapping& mapping) {
            return mapping.group_id == cache_group_id(BlockType::KV);
          });
      if (mapping_it == kv_info.mappings.end()) {
        LOG(ERROR) << "Missing VirtualMemory KV transfer mapping.";
        failed_transfer_keys.insert(key);
        continue;
      }
      if (mapping_it->local_ids.size() != mapping_it->remote_ids.size()) {
        LOG(ERROR) << "VirtualMemory KV transfer mapping size mismatch, local="
                   << mapping_it->local_ids.size()
                   << ", remote=" << mapping_it->remote_ids.size();
        failed_transfer_keys.insert(key);
        continue;
      }
      const std::vector<uint64_t>& src_blocks = mapping_it->local_ids;
      if (src_blocks.empty()) {
        continue;
      }

      if (static_cast<size_t>(layer_index) >=
          kv_info.dst_virtual_kv_cache_layer_global_offsets.size()) {
        LOG(ERROR) << "Missing VirtualMemory destination offsets, layer="
                   << layer_index;
        failed_transfer_keys.insert(key);
        continue;
      }
      std::vector<ExplicitResourceMapping> explicit_mappings;
      if (!build_explicit_mappings(
              *mapping_it,
              kv_info.dst_virtual_kv_cache_layer_global_offsets[layer_index],
              layer_index,
              explicit_mappings)) {
        failed_transfer_keys.insert(key);
        continue;
      }

      std::vector<ByteRegion> regions;
      const Status bind_status =
          mooncake_te_->bind_outgoing_regions_explicit(kv_info.dst_addr,
                                                       explicit_mappings,
                                                       CacheNamespace::MAIN,
                                                       layer_index,
                                                       &regions);
      if (!bind_status.ok()) {
        LOG(ERROR) << "Bind VirtualMemory KV byte regions failed, layer="
                   << layer_index << ", destination=" << kv_info.dst_addr
                   << ": " << bind_status.message();
        failed_transfer_keys.insert(key);
        continue;
      }
      const bool ret =
          regions.empty() || mooncake_te_->move_memory_regions(
                                 kv_info.dst_addr,
                                 regions,
                                 MooncakeTransferEngine::MoveOpcode::WRITE);
      if (!ret) {
        LOG(ERROR) << "push_kv_blocks_impl failed at layer " << layer_index;
        failed_transfer_keys.insert(key);
      }
    }
  }

  VLOG(1) << "push_kv_blocks_impl completed, num_layers=" << num_layers_
          << ", failed_tasks=" << failed_transfer_keys.size();
  return collect_failed_request_ids(merged_kv_infos, failed_transfer_keys);
}
#endif

}  // namespace xllm
