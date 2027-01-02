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

#include "core/kv_cache/transfer/mooncake_kv_transfer_engine.h"

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <unordered_set>
#include <utility>

#include "core/kv_cache/layout/kv_cache_tensor_role.h"
#include "core/util/net.h"
#include "core/util/uuid.h"

namespace xllm {
namespace {

std::string control_endpoint(uint64_t cluster_id) {
  const auto [host, port] = net::convert_uint64_to_ip_port(cluster_id);
  return host + ":" + std::to_string(port);
}

bool set_remote_cache_peer(MooncakeTransferEngineCore* core,
                           uint64_t cluster_id,
                           const WorkerCacheLayoutManifest& manifest,
                           proto::CachePeerMode mode,
                           const std::string& endpoint) {
  const auto channel =
      core->get_or_create_channel(control_endpoint(cluster_id));
  if (channel == nullptr) {
    LOG(ERROR) << "Create cache peer RPC channel failed for " << endpoint;
    return false;
  }
  proto::MooncakeTransferEngineService_Stub stub(channel.get());

  proto::CachePeerRequest request;
  cache_layout_to_proto(manifest, request.mutable_destination_manifest());
  request.set_mode(mode);
  proto::Status response;
  brpc::Controller controller;
  stub.SetCachePeer(&controller, &request, &response, nullptr);
  if (controller.Failed() || !response.ok()) {
    LOG(ERROR) << "SetCachePeer failed for " << endpoint
               << ", rpc_error=" << controller.ErrorText()
               << ", peer_ok=" << response.ok();
    return false;
  }
  return true;
}

struct VirtualLayerManifest {
  const CacheTensorManifest* key = nullptr;
  const CacheTensorManifest* value = nullptr;
  const CacheTensorManifest* index = nullptr;
};

Status virtual_layer_manifests(const WorkerCacheLayoutManifest& manifest,
                               std::vector<VirtualLayerManifest>* layers) {
  if ((!manifest.layout_family.ends_with("_virtual_memory_v2") &&
       !manifest.uses_page_ranges()) ||
      manifest.tensors.empty()) {
    return Status(
        StatusCode::INVALID_ARGUMENT,
        "virtual offsets require a virtual-memory v2 layout or pinned ranges");
  }
  const int32_t group_id = manifest.tensors.front().group_id;
  size_t layer_count = 0;
  for (const CacheTensorManifest& tensor : manifest.tensors) {
    if (tensor.cache_namespace != CacheNamespace::MAIN ||
        !tensor.explicit_resource_offsets || tensor.group_id != group_id ||
        tensor.mooncake_buffer_id != 0 || tensor.storage_offset_bytes != 0 ||
        tensor.physical_rows_per_resource != 1 || !tensor.contiguous ||
        tensor.shard.resource_scope != CacheResourceScope::BLOCK ||
        tensor.layer_id < 0 ||
        static_cast<uint64_t>(tensor.layer_id) >= manifest.tensors.size()) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "virtual offsets require explicit MAIN K/V/INDEX blocks");
    }
    layer_count =
        std::max(layer_count, static_cast<size_t>(tensor.layer_id) + 1);
  }
  layers->resize(layer_count);
  for (const CacheTensorManifest& tensor : manifest.tensors) {
    VirtualLayerManifest& layer = (*layers)[tensor.layer_id];
    const CacheTensorManifest** role = nullptr;
    if (tensor.role == static_cast<int32_t>(KVCacheTensorRole::KEY)) {
      role = &layer.key;
    } else if (tensor.role == static_cast<int32_t>(KVCacheTensorRole::VALUE)) {
      role = &layer.value;
    } else if (tensor.role == static_cast<int32_t>(KVCacheTensorRole::INDEX)) {
      role = &layer.index;
    }
    if (role == nullptr || *role != nullptr) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "virtual layout has unsupported or duplicate roles");
    }
    *role = &tensor;
  }
  for (const VirtualLayerManifest& layer : *layers) {
    if (layer.key == nullptr || layer.value == nullptr) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "virtual layout must own K/V on each layer");
    }
  }
  return Status();
}

bool valid_virtual_geometry(const CacheTensorManifest& tensor,
                            uint64_t page_size_bytes) {
  return tensor.resource_stride_bytes > 0 &&
         tensor.resource_stride_bytes <= page_size_bytes &&
         page_size_bytes % tensor.resource_stride_bytes == 0 &&
         tensor.buffer_bytes >= tensor.resource_stride_bytes;
}

bool valid_virtual_offset(const CacheTensorManifest& tensor,
                          uint64_t page_size_bytes,
                          uint64_t block_id,
                          uint64_t offset) {
  return valid_virtual_geometry(tensor, page_size_bytes) &&
         block_id < tensor.resource_count &&
         offset <= tensor.buffer_bytes - tensor.resource_stride_bytes &&
         offset % tensor.resource_stride_bytes == 0 &&
         offset % page_size_bytes <=
             page_size_bytes - tensor.resource_stride_bytes;
}

Status validate_virtual_region(const WorkerCacheLayoutManifest& manifest,
                               const VmmKVTransferRegion& region) {
  if ((region.elastic || manifest.uses_source_partitions()) !=
      manifest.uses_page_ranges()) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "virtual page protocol mismatch");
  }
  if (!region.elastic && !region.fully_resident) {
    return Status(
        StatusCode::UNAVAILABLE,
        "Mooncake virtual offsets require a fully resident global arena; "
        "sparse elastic arenas need an extent-aware transfer protocol; use "
        "--vmm_elastic=false for legacy dense VMM transfer");
  }
  if (region.base_address == nullptr || region.size_bytes == 0 ||
      region.page_size_bytes == 0) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "virtual memory provider has no physical page region");
  }
  for (const CacheTensorManifest& tensor : manifest.tensors) {
    if (tensor.buffer_bytes != region.size_bytes ||
        (!manifest.uses_page_ranges() &&
         !valid_virtual_geometry(tensor, region.page_size_bytes))) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "virtual provider region does not match registered layout");
    }
  }
  return Status();
}

}  // namespace

MooncakeKVTransferState::MooncakeKVTransferState(
    MooncakeTransferEngineCore& transport)
    : transport_(transport) {}

std::shared_ptr<MooncakeKVTransferState>
MooncakeKVTransferState::shared_instance() {
  static const std::shared_ptr<MooncakeKVTransferState> instance = [] {
    auto& transport = MooncakeTransferEngineCore::get_instance();
    auto state = std::make_shared<MooncakeKVTransferState>(transport);
    // The RPC server retains state until it has stopped and joined callbacks.
    transport.register_rpc_service(
        std::make_shared<MooncakeKVTransferService>(state));
    return state;
  }();
  return instance;
}

MooncakeKVTransferState& MooncakeKVTransferState::get_instance() {
  return *shared_instance();
}

MooncakeKVTransferState::~MooncakeKVTransferState() {
  for (const auto& [addr, peer] : cache_peer_links_) {
    if (peer.holds_session) {
      transport_.close_session("", addr);
    }
  }
}

Status MooncakeKVTransferState::set_local_cache_layout(
    const WorkerCacheLayoutManifest& manifest) {
  const Status status = validate_worker_cache_layout(manifest);
  if (!status.ok()) {
    return status;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!cache_peer_links_.empty() || !remote_pages_.empty()) {
    return Status(StatusCode::UNAVAILABLE,
                  "cache layout cannot change while cache peers are linked");
  }
  if (local_cache_layout_.has_value() &&
      local_cache_layout_->incarnation_id == manifest.incarnation_id &&
      manifest.layout_generation <= local_cache_layout_->layout_generation) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "cache layout generation must increase monotonically");
  }
  local_cache_layout_ = manifest;
  vmm_model_id_.clear();
  vmm_provider_.reset();
  return Status();
}

Status MooncakeKVTransferState::set_vmm_provider(
    std::string model_id,
    std::shared_ptr<VmmKVTransferProvider> provider) {
  if (model_id.empty() || provider == nullptr) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "virtual offsets require a model and memory provider");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!local_cache_layout_.has_value()) {
    return Status(StatusCode::UNAVAILABLE,
                  "local cache layout is not registered");
  }
  if (!local_cache_layout_->uses_source_partitions()) {
    std::vector<VirtualLayerManifest> layers;
    const Status layout_status =
        virtual_layer_manifests(*local_cache_layout_, &layers);
    if (!layout_status.ok()) {
      return layout_status;
    }
  }
  const VmmKVTransferRegion region = provider->memory_region();
  const Status region_status =
      validate_virtual_region(*local_cache_layout_, region);
  if (!region_status.ok()) {
    return region_status;
  }
  if (vmm_provider_ != nullptr &&
      (vmm_provider_ != provider || vmm_model_id_ != model_id)) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "virtual memory provider requires a new layout generation");
  }
  vmm_model_id_ = std::move(model_id);
  vmm_provider_ = std::move(provider);
  return Status();
}

Status MooncakeKVTransferState::get_virtual_offsets(
    const std::string& incarnation_id,
    uint64_t layout_generation,
    const std::vector<uint64_t>& block_ids,
    WorkerCacheLayoutManifest* manifest,
    std::vector<VirtualKVCacheLayerGlobalOffsets>* layer_offsets,
    uint64_t* physical_page_size_bytes) const {
  if (manifest == nullptr || layer_offsets == nullptr ||
      physical_page_size_bytes == nullptr) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "virtual offsets output pointers must be present");
  }
  *manifest = WorkerCacheLayoutManifest();
  layer_offsets->clear();
  *physical_page_size_bytes = 0;
  if (block_ids.empty()) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "virtual offsets require at least one block");
  }
  WorkerCacheLayoutManifest registered_manifest;
  std::shared_ptr<VmmKVTransferProvider> provider;
  std::string model_id;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!local_cache_layout_.has_value() ||
        local_cache_layout_->uses_page_ranges() ||
        local_cache_layout_->incarnation_id != incarnation_id ||
        local_cache_layout_->layout_generation != layout_generation ||
        vmm_provider_ == nullptr) {
      return Status(StatusCode::UNAVAILABLE,
                    "virtual source layout identity is stale or unavailable");
    }
    registered_manifest = *local_cache_layout_;
    provider = vmm_provider_;
    model_id = vmm_model_id_;
  }
  std::vector<VirtualLayerManifest> layers;
  const Status layout_status =
      virtual_layer_manifests(registered_manifest, &layers);
  if (!layout_status.ok()) {
    return layout_status;
  }
  // Retain the provider and mapping while looking up offsets outside the state
  // lock. Re-registration may proceed, but its obsolete response is rejected.
  const VmmKVTransferRegion region = provider->memory_region();
  const Status region_status =
      validate_virtual_region(registered_manifest, region);
  if (!region_status.ok()) {
    return region_status;
  }
  std::vector<VirtualKVCacheLayerGlobalOffsets> offsets(layers.size());
  for (size_t layer_id = 0; layer_id < layers.size(); ++layer_id) {
    const VirtualLayerManifest& layer = layers[layer_id];
    VirtualKVCacheLayerGlobalOffsets& layer_output = offsets[layer_id];
    layer_output.k_offsets.reserve(block_ids.size());
    layer_output.v_offsets.reserve(block_ids.size());
    if (layer.index != nullptr) {
      layer_output.index_offsets.reserve(block_ids.size());
    }
    for (uint64_t block_id : block_ids) {
      if (block_id >= layer.key->resource_count ||
          block_id >= layer.value->resource_count ||
          (layer.index != nullptr && block_id >= layer.index->resource_count)) {
        return Status(StatusCode::INVALID_ARGUMENT,
                      "virtual source block is out of registered bounds");
      }
      const auto block = provider->get_global_offsets_for_block(
          model_id, static_cast<int64_t>(layer_id), block_id);
      if (!block.has_value() ||
          block->index_offset.has_value() != (layer.index != nullptr) ||
          !valid_virtual_offset(
              *layer.key, region.page_size_bytes, block_id, block->k_offset) ||
          !valid_virtual_offset(*layer.value,
                                region.page_size_bytes,
                                block_id,
                                block->v_offset) ||
          (layer.index != nullptr &&
           !valid_virtual_offset(*layer.index,
                                 region.page_size_bytes,
                                 block_id,
                                 *block->index_offset))) {
        return Status(StatusCode::INVALID_ARGUMENT,
                      "virtual source block is unmapped or has invalid roles");
      }
      layer_output.k_offsets.emplace_back(block->k_offset);
      layer_output.v_offsets.emplace_back(block->v_offset);
      if (layer.index != nullptr) {
        layer_output.index_offsets.emplace_back(*block->index_offset);
      }
    }
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!local_cache_layout_.has_value() ||
      local_cache_layout_->incarnation_id != incarnation_id ||
      local_cache_layout_->layout_generation != layout_generation ||
      vmm_provider_ != provider || vmm_model_id_ != model_id) {
    return Status(StatusCode::UNAVAILABLE,
                  "virtual source layout changed during offset lookup");
  }
  *manifest = std::move(registered_manifest);
  *layer_offsets = std::move(offsets);
  *physical_page_size_bytes = region.page_size_bytes;
  return Status();
}

std::optional<WorkerCacheLayoutManifest>
MooncakeKVTransferState::local_cache_layout() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return local_cache_layout_;
}

Status MooncakeKVTransferState::set_cache_peer(
    const WorkerCacheLayoutManifest& peer_manifest,
    CachePeerMode mode) {
  const Status manifest_status = validate_worker_cache_layout(peer_manifest);
  if (!manifest_status.ok()) {
    return manifest_status;
  }

  std::optional<WorkerCacheLayoutManifest> local_manifest;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto existing = cache_peer_links_.find(peer_manifest.addr);
    const bool identity_matches =
        existing != cache_peer_links_.end() &&
        existing->second.destination_incarnation ==
            peer_manifest.incarnation_id &&
        existing->second.destination_layout_generation ==
            peer_manifest.layout_generation;
    if (mode == CachePeerMode::ABSENT) {
      if (!identity_matches) {
        return Status();
      }
      if (existing->second.holds_session) {
        transport_.close_session("", peer_manifest.addr);
      }
      cache_peer_links_.erase(existing);
      return Status();
    }
    if (!local_cache_layout_) {
      return Status(StatusCode::UNAVAILABLE,
                    "local cache layout is not registered");
    }
    if (identity_matches || mode == CachePeerMode::PLAN_ONLY) {
      const Status status = local_cache_layout_->validate_peer(peer_manifest);
      if (!status.ok()) {
        return status;
      }
    }
    if (identity_matches) {
      if (existing->second.mode == mode) {
        return Status();
      }
      return Status(StatusCode::INVALID_ARGUMENT,
                    "cache peer mode change requires unlink");
    }
    if (existing != cache_peer_links_.end() &&
        existing->second.destination_incarnation ==
            peer_manifest.incarnation_id &&
        peer_manifest.layout_generation <
            existing->second.destination_layout_generation) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "peer cache layout generation is stale");
    }
    local_manifest = local_cache_layout_;
  }
  std::optional<ReshardPlanTemplate> plan;
  if (mode == CachePeerMode::ACTIVE) {
    ReshardPlanTemplate active_plan;
    const Status plan_status = ReshardPlanner().build_outgoing_plan(
        *local_manifest, peer_manifest, &active_plan);
    if (!plan_status.ok()) {
      return plan_status;
    }
    if (active_plan.regions.empty()) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "active cache peer requires a non-empty plan");
    }
    plan = std::move(active_plan);
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (!local_cache_layout_.has_value() ||
      local_cache_layout_->incarnation_id != local_manifest->incarnation_id ||
      local_cache_layout_->layout_generation !=
          local_manifest->layout_generation) {
    return Status(StatusCode::UNAVAILABLE,
                  "local cache layout changed during plan construction");
  }

  const auto existing = cache_peer_links_.find(peer_manifest.addr);
  if (existing != cache_peer_links_.end() &&
      existing->second.destination_incarnation ==
          peer_manifest.incarnation_id &&
      existing->second.destination_layout_generation ==
          peer_manifest.layout_generation) {
    if (existing->second.mode == mode) {
      return Status();
    }
    return Status(StatusCode::INVALID_ARGUMENT,
                  "cache peer mode change requires unlink");
  }
  if (existing != cache_peer_links_.end() &&
      existing->second.destination_incarnation ==
          peer_manifest.incarnation_id &&
      peer_manifest.layout_generation <
          existing->second.destination_layout_generation) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "peer cache layout generation is stale");
  }

  const bool holds_session = mode == CachePeerMode::ACTIVE;
  if (holds_session && !transport_.open_session("", peer_manifest.addr)) {
    return Status(StatusCode::UNAVAILABLE,
                  "failed to open cache peer data session");
  }

  CachePeerLink link;
  link.cluster_id = peer_manifest.cluster_id;
  link.destination_incarnation = peer_manifest.incarnation_id;
  link.destination_layout_generation = peer_manifest.layout_generation;
  link.mode = mode;
  link.plan = std::move(plan);
  link.holds_session = holds_session;
  if (existing != cache_peer_links_.end() && existing->second.holds_session) {
    transport_.close_session("", peer_manifest.addr);
  }
  cache_peer_links_[peer_manifest.addr] = std::move(link);
  return Status();
}

Status MooncakeKVTransferState::bind_outgoing_regions(
    const std::string& remote_addr,
    const std::vector<KVTransferMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  std::optional<ReshardPlanTemplate> plan;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto link_it = cache_peer_links_.find(remote_addr);
    if (link_it == cache_peer_links_.end()) {
      return Status(StatusCode::UNAVAILABLE,
                    "cache peer not negotiated: " + remote_addr);
    }
    if (link_it->second.mode == CachePeerMode::PLAN_ONLY) {
      regions->clear();
      return Status();
    }
    plan = link_it->second.plan;
  }
  if (!plan.has_value()) {
    return Status(StatusCode::UNAVAILABLE,
                  "active cache peer has no reshard plan");
  }
  RequestRegionBinder binder;
  return binder.bind(*plan, mappings, cache_namespace, layer_id, regions);
}

Status MooncakeKVTransferState::bind_outgoing_regions_explicit(
    const std::string& remote_addr,
    const std::vector<ExplicitResourceMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  std::optional<ReshardPlanTemplate> plan;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto link_it = cache_peer_links_.find(remote_addr);
    if (link_it == cache_peer_links_.end()) {
      return Status(StatusCode::UNAVAILABLE,
                    "cache peer not negotiated: " + remote_addr);
    }
    if (link_it->second.mode == CachePeerMode::PLAN_ONLY) {
      regions->clear();
      return Status();
    }
    plan = link_it->second.plan;
  }
  if (!plan.has_value()) {
    return Status(StatusCode::UNAVAILABLE,
                  "active cache peer has no reshard plan");
  }
  RequestRegionBinder binder;
  return binder.bind_explicit(
      *plan, mappings, cache_namespace, layer_id, regions);
}

MooncakeKVTransferEngine::MooncakeKVTransferEngine(uint16_t listen_port,
                                                   const torch::Device& device)
    : MooncakeKVTransferEngine(listen_port,
                               device,
                               MooncakeKVTransferState::get_instance()) {}

MooncakeKVTransferEngine::MooncakeKVTransferEngine(
    uint16_t listen_port,
    const torch::Device& device,
    MooncakeKVTransferState& state)
    : MooncakeTransferEngine(listen_port, device, state.transport()),
      cache_state_(state) {}

std::string MooncakeKVTransferEngine::initialize() {
  const char* tcp_protocol = std::getenv("MC_TCP_PROTO");
  if (tcp_protocol != nullptr && std::string(tcp_protocol) == "1") {
    LOG(ERROR) << "MC_TCP_PROTO=1 does not provide the remote visibility "
                  "semantics required by KV cache transfer.";
    return "";
  }
  return MooncakeTransferEngine::initialize();
}

bool MooncakeKVTransferEngine::fetch_cache_layout(
    const proto::CacheLayoutRequest& request,
    uint64_t cluster_id,
    const std::string& remote_addr,
    WorkerCacheLayoutManifest* manifest) {
  const auto channel =
      transport().get_or_create_channel(control_endpoint(cluster_id));
  if (channel == nullptr) {
    LOG(ERROR) << "Failed to create cache layout RPC channel, cluster_id="
               << cluster_id;
    return false;
  }
  proto::WorkerCacheLayoutManifest response;
  brpc::Controller controller;
  proto::MooncakeTransferEngineService_Stub stub(channel.get());
  stub.GetCacheLayoutManifest(&controller, &request, &response, nullptr);
  if (controller.Failed()) {
    LOG(ERROR) << "GetCacheLayoutManifest failed: " << controller.ErrorText();
    return false;
  }
  const Status status = cache_layout_from_proto(response, manifest);
  if (!status.ok()) {
    LOG(ERROR) << "Invalid remote cache layout from " << remote_addr << ": "
               << status.message();
    return false;
  }
  if (manifest->addr != remote_addr || manifest->cluster_id != cluster_id) {
    LOG(ERROR) << "Remote cache layout endpoint mismatch, expected="
               << cluster_id << "/" << remote_addr
               << ", manifest=" << manifest->cluster_id << "/"
               << manifest->addr;
    return false;
  }
  return true;
}

bool MooncakeKVTransferEngine::fetch_virtual_offsets(
    uint64_t cluster_id,
    const proto::VirtualKVCacheOffsetsRequest& request,
    proto::VirtualKVCacheOffsetsResponse* response) {
  const auto channel =
      transport().get_or_create_channel(control_endpoint(cluster_id));
  if (channel == nullptr) {
    LOG(ERROR) << "Failed to create virtual offsets RPC channel, cluster_id="
               << cluster_id;
    return false;
  }
  brpc::Controller controller;
  proto::MooncakeTransferEngineService_Stub stub(channel.get());
  stub.GetVirtualKVCacheOffsets(&controller, &request, response, nullptr);
  if (controller.Failed() || !response->ok()) {
    LOG(ERROR) << "GetVirtualKVCacheOffsets failed, cluster_id=" << cluster_id
               << ", rpc_error=" << controller.ErrorText();
    return false;
  }
  return true;
}

bool MooncakeKVTransferEngine::get_remote_virtual_offsets(
    uint64_t cluster_id,
    const std::string& remote_addr,
    const std::vector<uint64_t>& block_ids,
    WorkerCacheLayoutManifest* manifest,
    std::vector<VirtualKVCacheLayerGlobalOffsets>* layer_offsets,
    VmmKVPullSession* session) {
  if (session != nullptr) {
    *session = VmmKVPullSession();
  }
  if (manifest == nullptr || layer_offsets == nullptr) {
    return false;
  }
  *manifest = WorkerCacheLayoutManifest();
  layer_offsets->clear();
  if (block_ids.empty()) {
    return false;
  }
  std::optional<WorkerCacheLayoutManifest> local_manifest;
  LocalCachePeer peer_snapshot;
  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    local_manifest = cache_state_.local_cache_layout();
    const auto peer = cache_peers_.find(remote_addr);
    if (peer == cache_peers_.end() || !local_manifest.has_value() ||
        peer->second.source_manifest.incarnation_id.empty() ||
        peer->second.source_manifest.addr != remote_addr ||
        peer->second.source_manifest.tensors.empty() ||
        peer->second.source_manifest.cluster_id != cluster_id ||
        peer->second.destination_manifest.incarnation_id !=
            local_manifest->incarnation_id ||
        peer->second.destination_manifest.layout_generation !=
            local_manifest->layout_generation) {
      return false;
    }
    peer_snapshot = peer->second;
  }
  const WorkerCacheLayoutManifest& remote_manifest =
      peer_snapshot.source_manifest;
  if (remote_manifest.uses_page_ranges()) {
    return false;
  }
  std::vector<VirtualLayerManifest> layers;
  const Status layout_status =
      virtual_layer_manifests(remote_manifest, &layers);
  if (!layout_status.ok()) {
    LOG(ERROR) << "Invalid virtual source layout: " << layout_status.message();
    return false;
  }
  proto::VirtualKVCacheOffsetsRequest request;
  request.set_incarnation_id(remote_manifest.incarnation_id);
  request.set_layout_generation(remote_manifest.layout_generation);
  request.mutable_block_ids()->Assign(block_ids.begin(), block_ids.end());
  proto::VirtualKVCacheOffsetsResponse response;
  if (!fetch_virtual_offsets(cluster_id, request, &response) ||
      !response.ok() ||
      response.incarnation_id() != remote_manifest.incarnation_id ||
      response.layout_generation() != remote_manifest.layout_generation ||
      static_cast<size_t>(response.layer_offsets_size()) != layers.size()) {
    return false;
  }
  std::vector<VirtualKVCacheLayerGlobalOffsets> offsets(layers.size());
  std::vector<bool> seen(layers.size(), false);
  for (const proto::VirtualKVCacheLayerOffsets& wire_layer :
       response.layer_offsets()) {
    if (wire_layer.layer_id() < 0 ||
        static_cast<uint64_t>(wire_layer.layer_id()) >= layers.size()) {
      return false;
    }
    const size_t layer_id = static_cast<size_t>(wire_layer.layer_id());
    const VirtualLayerManifest& layer = layers[layer_id];
    if (seen[layer_id] ||
        static_cast<size_t>(wire_layer.k_offsets_size()) != block_ids.size() ||
        static_cast<size_t>(wire_layer.v_offsets_size()) != block_ids.size() ||
        static_cast<size_t>(wire_layer.index_offsets_size()) !=
            (layer.index == nullptr ? 0 : block_ids.size())) {
      return false;
    }
    seen[layer_id] = true;
    VirtualKVCacheLayerGlobalOffsets& layer_output = offsets[layer_id];
    layer_output.k_offsets.reserve(block_ids.size());
    layer_output.v_offsets.reserve(block_ids.size());
    if (layer.index != nullptr) {
      layer_output.index_offsets.reserve(block_ids.size());
    }
    for (size_t index = 0; index < block_ids.size(); ++index) {
      const int32_t wire_index = static_cast<int32_t>(index);
      const uint64_t key_offset = wire_layer.k_offsets(wire_index);
      const uint64_t value_offset = wire_layer.v_offsets(wire_index);
      if (!valid_virtual_offset(*layer.key,
                                response.physical_page_size_bytes(),
                                block_ids[index],
                                key_offset) ||
          !valid_virtual_offset(*layer.value,
                                response.physical_page_size_bytes(),
                                block_ids[index],
                                value_offset) ||
          (layer.index != nullptr &&
           !valid_virtual_offset(*layer.index,
                                 response.physical_page_size_bytes(),
                                 block_ids[index],
                                 wire_layer.index_offsets(wire_index)))) {
        return false;
      }
      layer_output.k_offsets.emplace_back(key_offset);
      layer_output.v_offsets.emplace_back(value_offset);
      if (layer.index != nullptr) {
        layer_output.index_offsets.emplace_back(
            wire_layer.index_offsets(wire_index));
      }
    }
  }
  // An established session is stable under peer_operation_mutex_; publish the
  // offsets without waiting for another link/unlink operation. Only the
  // first PLAN_ONLY query needs serialization while it acquires a reference.
  auto peer_matches_snapshot = [&](const LocalCachePeer& peer) {
    return peer.link_epoch == peer_snapshot.link_epoch &&
           peer.source_manifest.incarnation_id ==
               remote_manifest.incarnation_id &&
           peer.source_manifest.layout_generation ==
               remote_manifest.layout_generation &&
           peer.source_manifest.cluster_id == cluster_id &&
           peer.destination_manifest.incarnation_id ==
               local_manifest->incarnation_id &&
           peer.destination_manifest.layout_generation ==
               local_manifest->layout_generation &&
           peer.mode == peer_snapshot.mode;
  };
  const auto publish_offsets = [&]() {
    if (session != nullptr) {
      session->link_epoch = peer_snapshot.link_epoch;
      session->source_cluster_id = remote_manifest.cluster_id;
      session->source_addr = remote_manifest.addr;
      session->source_incarnation = remote_manifest.incarnation_id;
      session->source_layout_generation = remote_manifest.layout_generation;
      session->destination_cluster_id = local_manifest->cluster_id;
      session->destination_addr = local_manifest->addr;
      session->destination_incarnation = local_manifest->incarnation_id;
      session->destination_layout_generation =
          local_manifest->layout_generation;
    }
    *manifest = peer_snapshot.source_manifest;
    *layer_offsets = std::move(offsets);
    return true;
  };
  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const auto peer = cache_peers_.find(remote_addr);
    if (peer == cache_peers_.end() || !peer_matches_snapshot(peer->second)) {
      return false;
    }
    if (peer->second.holds_session) {
      return publish_offsets();
    }
  }

  std::lock_guard<std::mutex> operation_lock(peer_operation_mutex_);
  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const auto peer = cache_peers_.find(remote_addr);
    if (peer == cache_peers_.end() || !peer_matches_snapshot(peer->second)) {
      return false;
    }
  }
  return ensure_pull_session_locked(remote_addr) && publish_offsets();
}

// PULL reads the matching rank even when PUSH selected a different replica.
// peer_operation_mutex_ keeps the link stable while opening its data session.
bool MooncakeKVTransferEngine::ensure_pull_session_locked(
    const std::string& remote_addr) {
  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const auto peer = cache_peers_.find(remote_addr);
    if (peer == cache_peers_.end()) {
      return false;
    }
    if (peer->second.holds_session) {
      return true;
    }
  }
  if (!open_local_session(remote_addr)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(peer_mutex_);
  cache_peers_.at(remote_addr).holds_session = true;
  return true;
}

bool MooncakeKVTransferEngine::move_memory_groups(
    const std::string& remote_addr,
    const std::vector<BufferTransferMapping>& mappings,
    MoveOpcode move_opcode) {
  std::unique_lock<std::mutex> lock(peer_operation_mutex_, std::defer_lock);
  if (move_opcode == MoveOpcode::READ && !mappings.empty()) {
    lock.lock();
    if (!ensure_pull_session_locked(remote_addr)) {
      return false;
    }
  }
  return MooncakeTransferEngine::move_memory_groups(
      remote_addr, mappings, move_opcode);
}

bool MooncakeKVTransferEngine::set_remote_peer(
    uint64_t cluster_id,
    const std::string& remote_addr,
    const WorkerCacheLayoutManifest& manifest,
    CachePeerMode mode) {
  proto::CachePeerMode proto_mode = proto::CACHE_PEER_MODE_ABSENT;
  if (mode == CachePeerMode::ACTIVE) {
    proto_mode = proto::CACHE_PEER_MODE_ACTIVE;
  } else if (mode == CachePeerMode::PLAN_ONLY) {
    proto_mode = proto::CACHE_PEER_MODE_PLAN_ONLY;
  }
  return set_remote_cache_peer(
      &transport(), cluster_id, manifest, proto_mode, remote_addr);
}

bool MooncakeKVTransferEngine::open_local_session(
    const std::string& remote_addr) {
  return transport().open_session("", remote_addr);
}

bool MooncakeKVTransferEngine::close_local_session(
    const std::string& remote_addr) {
  return transport().close_session("", remote_addr);
}

bool MooncakeKVTransferEngine::link_sessions(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& remote_addrs) {
  std::lock_guard<std::mutex> operation_lock(peer_operation_mutex_);
  if (cluster_ids.size() != remote_addrs.size() || cluster_ids.empty()) {
    LOG(ERROR) << "MoonCake link session endpoint sizes are invalid.";
    return false;
  }
  std::unordered_set<std::string> unique_remote_addrs;
  unique_remote_addrs.reserve(remote_addrs.size());
  for (const std::string& remote_addr : remote_addrs) {
    if (!unique_remote_addrs.emplace(remote_addr).second) {
      LOG(ERROR)
          << "MoonCake link session contains a duplicate remote address: "
          << remote_addr;
      return false;
    }
  }

  std::optional<WorkerCacheLayoutManifest> local_manifest =
      cache_state_.local_cache_layout();
  if (!local_manifest.has_value()) {
    LOG(ERROR) << "Local cache layout must be registered before linking.";
    return false;
  }

  proto::CacheLayoutRequest request;
  request.add_supported_versions(local_manifest->schema_version);
  if (local_manifest->schema_version != kLegacyCacheLayoutSchemaVersion &&
      local_manifest->supports_version(kLegacyCacheLayoutSchemaVersion)) {
    request.add_supported_versions(kLegacyCacheLayoutSchemaVersion);
  }
  std::vector<WorkerCacheLayoutManifest> remote_manifests;
  remote_manifests.reserve(cluster_ids.size());
  for (size_t index = 0; index < cluster_ids.size(); ++index) {
    WorkerCacheLayoutManifest remote_manifest;
    if (!fetch_cache_layout(request,
                            cluster_ids[index],
                            remote_addrs[index],
                            &remote_manifest)) {
      return false;
    }
    remote_manifests.emplace_back(std::move(remote_manifest));
  }

  ReshardPlanner planner;
  std::vector<size_t> selected_indices;
  const Status selection = planner.select_sources(
      remote_manifests, *local_manifest, &selected_indices);
  if (!selection.ok()) {
    LOG(ERROR) << "Remote cache layouts cannot cover local destination: "
               << selection.message();
    return false;
  }

  // Selection verified a single source version across every rank. Keep this
  // negotiated snapshot for SetCachePeer, including rollback and unlink.
  if (!local_manifest->select_version(
          remote_manifests.front().schema_version)) {
    LOG(ERROR) << "No common cache manifest version";
    return false;
  }
  const std::unordered_set<size_t> selected_set(selected_indices.begin(),
                                                selected_indices.end());
  std::vector<size_t> new_indices;
  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const std::optional<WorkerCacheLayoutManifest> current_manifest =
        cache_state_.local_cache_layout();
    if (!current_manifest.has_value() ||
        current_manifest->incarnation_id != local_manifest->incarnation_id ||
        current_manifest->layout_generation !=
            local_manifest->layout_generation) {
      LOG(ERROR) << "Local cache layout changed while linking cache peers.";
      return false;
    }
    new_indices.reserve(remote_manifests.size());
    for (size_t index = 0; index < remote_manifests.size(); ++index) {
      if (pending_remote_unlinks_.find(remote_addrs[index]) !=
          pending_remote_unlinks_.end()) {
        LOG(ERROR) << "Cache peer has a pending remote unlink: "
                   << remote_addrs[index];
        return false;
      }
      const auto peer = cache_peers_.find(remote_addrs[index]);
      if (peer == cache_peers_.end()) {
        new_indices.emplace_back(index);
        continue;
      }
      const CachePeerMode mode = selected_set.find(index) != selected_set.end()
                                     ? CachePeerMode::ACTIVE
                                     : CachePeerMode::PLAN_ONLY;
      if (peer->second.source_incarnation !=
              remote_manifests[index].incarnation_id ||
          peer->second.source_layout_generation !=
              remote_manifests[index].layout_generation ||
          peer->second.source_manifest.schema_version !=
              remote_manifests[index].schema_version ||
          peer->second.source_manifest.cluster_id !=
              remote_manifests[index].cluster_id ||
          peer->second.destination_manifest.incarnation_id !=
              local_manifest->incarnation_id ||
          peer->second.destination_manifest.layout_generation !=
              local_manifest->layout_generation ||
          peer->second.mode != mode) {
        LOG(ERROR)
            << "Cache peer identity or mode changed; unlink required for "
            << remote_addrs[index];
        return false;
      }
    }
  }

  std::vector<size_t> attempted_indices;
  attempted_indices.reserve(new_indices.size());
  std::vector<size_t> opened_indices;
  opened_indices.reserve(selected_indices.size());
  bool linked = true;
  for (size_t index : new_indices) {
    const bool active = selected_set.find(index) != selected_set.end();
    const CachePeerMode mode =
        active ? CachePeerMode::ACTIVE : CachePeerMode::PLAN_ONLY;
    attempted_indices.emplace_back(index);
    if (!set_remote_peer(
            cluster_ids[index], remote_addrs[index], *local_manifest, mode)) {
      linked = false;
      break;
    }
    if (active && !open_local_session(remote_addrs[index])) {
      if (!close_local_session(remote_addrs[index])) {
        LOG(ERROR) << "Failed to close cache session after open failure for "
                   << remote_addrs[index];
      }
      linked = false;
      break;
    }
    if (active) {
      opened_indices.emplace_back(index);
    }
  }

  if (!linked) {
    // A failed RPC response may still have published state on the source.
    for (size_t index : attempted_indices) {
      if (!set_remote_peer(cluster_ids[index],
                           remote_addrs[index],
                           *local_manifest,
                           CachePeerMode::ABSENT)) {
        LOG(ERROR) << "Cache peer rollback failed for " << remote_addrs[index];
        record_pending_remote_unlink(
            cluster_ids[index], remote_addrs[index], *local_manifest);
      }
    }
    for (size_t index : opened_indices) {
      close_local_session(remote_addrs[index]);
    }
    return false;
  }

  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const std::optional<WorkerCacheLayoutManifest> current_manifest =
        cache_state_.local_cache_layout();
    if (!current_manifest.has_value() ||
        current_manifest->incarnation_id != local_manifest->incarnation_id ||
        current_manifest->layout_generation !=
            local_manifest->layout_generation) {
      linked = false;
    } else {
      for (size_t index : new_indices) {
        if (cache_peers_.find(remote_addrs[index]) != cache_peers_.end()) {
          linked = false;
          break;
        }
      }
      if (linked) {
        for (size_t index : new_indices) {
          LocalCachePeer cache_peer;
          cache_peer.destination_manifest = *local_manifest;
          cache_peer.source_manifest = remote_manifests[index];
          cache_peer.source_incarnation =
              remote_manifests[index].incarnation_id;
          cache_peer.source_layout_generation =
              remote_manifests[index].layout_generation;
          cache_peer.holds_session =
              selected_set.find(index) != selected_set.end();
          cache_peer.mode = cache_peer.holds_session ? CachePeerMode::ACTIVE
                                                     : CachePeerMode::PLAN_ONLY;
          CHECK_NE(next_link_epoch_, 0) << "Cache peer link epoch exhausted";
          cache_peer.link_epoch = next_link_epoch_++;
          cache_peers_[remote_addrs[index]] = std::move(cache_peer);
        }
      }
    }
  }
  if (!linked) {
    for (size_t index : new_indices) {
      if (!set_remote_peer(cluster_ids[index],
                           remote_addrs[index],
                           *local_manifest,
                           CachePeerMode::ABSENT)) {
        LOG(ERROR) << "Cache peer rollback failed for " << remote_addrs[index];
        record_pending_remote_unlink(
            cluster_ids[index], remote_addrs[index], *local_manifest);
      }
    }
    for (size_t index : opened_indices) {
      close_local_session(remote_addrs[index]);
    }
  }
  return linked;
}

Status MooncakeKVTransferEngine::set_local_cache_layout(
    const WorkerCacheLayoutManifest& manifest) {
  std::lock_guard<std::mutex> operation_lock(peer_operation_mutex_);
  std::lock_guard<std::mutex> lock(peer_mutex_);
  if (!cache_peers_.empty()) {
    return Status(StatusCode::UNAVAILABLE,
                  "cache layout cannot change while cache peers are linked");
  }
  return cache_state_.set_local_cache_layout(manifest);
}

Status MooncakeKVTransferEngine::set_vmm_provider(
    std::string model_id,
    std::shared_ptr<VmmKVTransferProvider> provider) {
  return cache_state_.set_vmm_provider(std::move(model_id),
                                       std::move(provider));
}

Status MooncakeKVTransferEngine::bind_outgoing_regions(
    const std::string& remote_addr,
    const std::vector<KVTransferMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  return cache_state_.bind_outgoing_regions(
      remote_addr, mappings, cache_namespace, layer_id, regions);
}

Status MooncakeKVTransferEngine::bind_outgoing_regions_explicit(
    const std::string& remote_addr,
    const std::vector<ExplicitResourceMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  return cache_state_.bind_outgoing_regions_explicit(
      remote_addr, mappings, cache_namespace, layer_id, regions);
}

bool MooncakeKVTransferEngine::close_session(const uint64_t cluster_id,
                                             const std::string& remote_addr) {
  std::lock_guard<std::mutex> operation_lock(peer_operation_mutex_);
  LocalCachePeer peer_snapshot;
  std::optional<PendingRemoteUnlink> pending_unlink;
  bool has_peer = false;
  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const auto pending = pending_remote_unlinks_.find(remote_addr);
    if (pending != pending_remote_unlinks_.end()) {
      pending_unlink = pending->second;
      if (pending_unlink->cluster_id != cluster_id) {
        LOG(ERROR) << "Pending cache peer unlink cluster identity mismatch for "
                   << remote_addr;
        return false;
      }
    }
    const auto peer = cache_peers_.find(remote_addr);
    if (peer == cache_peers_.end() && !pending_unlink.has_value()) {
      return true;
    }
    if (peer != cache_peers_.end()) {
      peer_snapshot = peer->second;
      has_peer = true;
    }
  }
  if (has_peer && peer_snapshot.source_manifest.cluster_id != cluster_id) {
    LOG(ERROR) << "Cache peer cluster identity mismatch for " << remote_addr;
    return false;
  }

  const uint64_t remote_cluster_id =
      pending_unlink.has_value() ? pending_unlink->cluster_id : cluster_id;
  const WorkerCacheLayoutManifest& destination_manifest =
      pending_unlink.has_value() ? pending_unlink->destination_manifest
                                 : peer_snapshot.destination_manifest;
  const bool remote_closed = set_remote_peer(remote_cluster_id,
                                             remote_addr,
                                             destination_manifest,
                                             CachePeerMode::ABSENT);
  if (!remote_closed) {
    LOG(ERROR) << "Remote cache peer unlink failed for " << remote_addr;
    record_pending_remote_unlink(
        remote_cluster_id, remote_addr, destination_manifest);
  } else if (pending_unlink.has_value()) {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    pending_remote_unlinks_.erase(remote_addr);
  }
  const bool local_closed = !has_peer || !peer_snapshot.holds_session ||
                            close_local_session(remote_addr);
  if (!local_closed) {
    LOG(ERROR) << "Local cache session close failed for " << remote_addr;
  }
  if (has_peer && local_closed) {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const auto peer = cache_peers_.find(remote_addr);
    if (peer != cache_peers_.end() &&
        peer->second.source_manifest.cluster_id ==
            peer_snapshot.source_manifest.cluster_id &&
        peer->second.source_manifest.incarnation_id ==
            peer_snapshot.source_manifest.incarnation_id &&
        peer->second.source_manifest.layout_generation ==
            peer_snapshot.source_manifest.layout_generation &&
        peer->second.destination_manifest.incarnation_id ==
            peer_snapshot.destination_manifest.incarnation_id &&
        peer->second.destination_manifest.layout_generation ==
            peer_snapshot.destination_manifest.layout_generation &&
        peer->second.mode == peer_snapshot.mode) {
      cache_peers_.erase(peer);
    }
  }
  return remote_closed && local_closed;
}

void MooncakeKVTransferEngine::record_pending_remote_unlink(
    const uint64_t cluster_id,
    const std::string& remote_addr,
    const WorkerCacheLayoutManifest& destination_manifest) {
  std::lock_guard<std::mutex> lock(peer_mutex_);
  pending_remote_unlinks_[remote_addr] =
      PendingRemoteUnlink{cluster_id, destination_manifest};
}

bool MooncakeKVTransferEngine::move_memory_regions_with_session(
    const std::string& remote_addr,
    const VmmKVPullSession& session,
    const std::vector<ByteRegion>& regions,
    const MoveOpcode move_opcode) {
  std::lock_guard<std::mutex> operation_lock(peer_operation_mutex_);
  {
    std::lock_guard<std::mutex> lock(peer_mutex_);
    const auto peer = cache_peers_.find(remote_addr);
    if (peer == cache_peers_.end() || !peer->second.holds_session ||
        session.link_epoch == 0 || session.source_addr != remote_addr ||
        peer->second.link_epoch != session.link_epoch ||
        peer->second.source_manifest.cluster_id != session.source_cluster_id ||
        peer->second.source_manifest.addr != session.source_addr ||
        peer->second.source_manifest.incarnation_id !=
            session.source_incarnation ||
        peer->second.source_manifest.layout_generation !=
            session.source_layout_generation ||
        peer->second.destination_manifest.incarnation_id !=
            session.destination_incarnation ||
        peer->second.destination_manifest.cluster_id !=
            session.destination_cluster_id ||
        peer->second.destination_manifest.addr != session.destination_addr ||
        peer->second.destination_manifest.layout_generation !=
            session.destination_layout_generation) {
      LOG(ERROR) << "No matching active cache session for remote address "
                 << remote_addr;
      return false;
    }
  }
  return move_memory_regions(remote_addr, regions, move_opcode);
}

namespace {

// Bound control RPCs only. Submitted transfers must drain before either
// endpoint can unpin memory, even if an upstream request has timed out.
constexpr int32_t kPageControlTimeoutMs = 60000;

bool collect_page_offsets(const PinnedTransferPages& pinned,
                          size_t count,
                          std::vector<uint64_t>* pages) {
  const auto& arena = pinned.arena;
  if (arena.page_size_bytes == 0 ||
      arena.size_bytes % arena.page_size_bytes != 0) {
    return false;
  }
  const auto append = [&](const std::vector<VmmKVPageRange>& ranges) {
    for (const auto& range : ranges) {
      const uint64_t skip = range.offset % arena.page_size_bytes;
      if (range.offset >= arena.size_bytes || range.bytes == 0 ||
          range.bytes > arena.page_size_bytes - skip) {
        return false;
      }
      pages->emplace_back(range.offset - skip);
    }
    return true;
  };
  pages->reserve(pinned.blocks.layers.size() * count * 2);
  for (const auto& layer : pinned.blocks.layers) {
    if (layer.size() != count) {
      return false;
    }
    for (const auto& block : layer) {
      if (!append(block.key) || !append(block.value) || !append(block.index)) {
        return false;
      }
    }
  }
  for (const auto& tensor : pinned.partitions.tensors) {
    for (const auto& ranges : tensor.blocks) {
      if (!append(ranges)) {
        return false;
      }
    }
  }
  return !pages->empty();
}

void encode_ranges(
    const std::vector<VmmKVPageRange>& ranges,
    google::protobuf::RepeatedPtrField<proto::VirtualKVPageRange>* output) {
  output->Reserve(static_cast<int32_t>(ranges.size()));
  for (const auto& range : ranges) {
    auto* part = output->Add();
    part->set_offset(range.offset);
    part->set_bytes(range.bytes);
  }
}

bool decode_ranges(
    const google::protobuf::RepeatedPtrField<proto::VirtualKVPageRange>& ranges,
    uint64_t page_bytes,
    std::vector<VmmKVPageRange>* output) {
  output->reserve(ranges.size());
  for (const auto& range : ranges) {
    if (range.bytes() == 0 ||
        range.bytes() > page_bytes - range.offset() % page_bytes) {
      return false;
    }
    output->emplace_back(VmmKVPageRange{range.offset(), range.bytes()});
  }
  return true;
}

class RemotePageLease final {
 public:
  RemotePageLease(std::shared_ptr<brpc::Channel> channel,
                  const std::string& transfer_id)
      : channel_(std::move(channel)) {
    release_.set_transfer_id(transfer_id);
  }

  ~RemotePageLease() {
    proto::MooncakeTransferEngineService_Stub stub(channel_.get());
    brpc::Controller controller;
    proto::Status response;
    controller.set_timeout_ms(kPageControlTimeoutMs);
    stub.ReleaseVirtualKVPages(&controller, &release_, &response, nullptr);
    if (controller.Failed() || !response.ok()) {
      LOG(ERROR) << "Unconfirmed remote page release for "
                 << release_.transfer_id() << ": " << controller.ErrorText();
    }
  }

 private:
  std::shared_ptr<brpc::Channel> channel_;
  proto::ReleaseVirtualKVPagesRequest release_;
};

}  // namespace

std::optional<PinnedTransferPages> MooncakeKVTransferState::pin_pages(
    const std::string& incarnation_id,
    uint64_t layout_generation,
    const std::vector<KVTransferMapping>& mappings) const {
  std::shared_ptr<VmmKVTransferProvider> provider;
  std::string model_id;
  bool partitioned;
  {
    std::lock_guard lock(mutex_);
    if (!local_cache_layout_ || !local_cache_layout_->uses_page_ranges() ||
        local_cache_layout_->incarnation_id != incarnation_id ||
        local_cache_layout_->layout_generation != layout_generation ||
        !vmm_provider_ || mappings.empty()) {
      return std::nullopt;
    }
    provider = vmm_provider_;
    model_id = vmm_model_id_;
    partitioned = local_cache_layout_->uses_source_partitions();
  }
  size_t count = 0;
  PinnedTransferPages pinned;
  std::shared_ptr<void> lifetime;
  if (partitioned) {
    if (mappings.front().group_id == proto::KV) {
      return std::nullopt;
    }
    auto partitions = provider->pin_partitions(model_id, mappings);
    if (!partitions) {
      return std::nullopt;
    }
    lifetime = std::move(partitions->lifetime);
    pinned.partitions = std::move(*partitions);
  } else {
    const auto it =
        std::ranges::find(mappings, proto::KV, &KVTransferMapping::group_id);
    if (it == mappings.end() || it->local_ids.empty()) {
      return std::nullopt;
    }
    count = it->local_ids.size();
    auto blocks = provider->pin_blocks(model_id, it->local_ids);
    if (!blocks) {
      return std::nullopt;
    }
    lifetime = std::move(blocks->lifetime);
    pinned.blocks = std::move(*blocks);
  }
  pinned.arena = provider->memory_region();
  std::vector<uint64_t> pages;
  if (!lifetime || !collect_page_offsets(pinned, count, &pages)) {
    return std::nullopt;
  }
  pinned.registration = transport_.register_pages(pinned.arena.base_address,
                                                  pinned.arena.page_size_bytes,
                                                  std::move(pages),
                                                  std::move(lifetime));
  std::lock_guard lock(mutex_);
  if (!pinned.registration || provider != vmm_provider_ ||
      local_cache_layout_->incarnation_id != incarnation_id ||
      local_cache_layout_->layout_generation != layout_generation) {
    return std::nullopt;
  }
  return pinned;
}

bool MooncakeKVTransferState::pin_remote_pages(
    const proto::PinVirtualKVPagesRequest& request,
    proto::PinVirtualKVPagesResponse* response) {
  if (request.transfer_id().empty() ||
      request.block_ids().empty() == request.partitions().empty()) {
    return false;
  }
  std::vector<KVTransferMapping> mappings;
  if (request.partitions().empty()) {
    auto& mapping = mappings.emplace_back();
    mapping.group_id = proto::KV;
    mapping.local_ids.assign(request.block_ids().begin(),
                             request.block_ids().end());
  } else {
    std::unordered_set<int32_t> groups;
    for (const auto& partition : request.partitions()) {
      if (!partition.has_group_id() || partition.group_id() == proto::KV ||
          !groups.emplace(partition.group_id()).second) {
        return false;
      }
      auto& mapping = mappings.emplace_back();
      mapping.group_id = partition.group_id();
      mapping.local_ids.assign(partition.block_ids().begin(),
                               partition.block_ids().end());
    }
  }
  {
    std::lock_guard lock(mutex_);
    if (!remote_pages_.try_emplace(request.transfer_id()).second) {
      return false;
    }
  }
  // A release can arrive while registration is still running after an RPC
  // timeout. Never publish a new lease over a retired operation.
  auto pinned = pin_pages(
      request.incarnation_id(), request.layout_generation(), mappings);
  if (!pinned) {
    release_remote_pages(request.transfer_id());
    return false;
  }
  for (const auto& tensor : pinned->partitions.tensors) {
    auto* wire = response->add_tensors();
    wire->set_group_id(static_cast<proto::BlockType>(tensor.group_id));
    wire->set_layer_id(tensor.layer_id);
    wire->set_role(tensor.role);
    for (const auto& block : tensor.blocks) {
      encode_ranges(block, wire->add_blocks()->mutable_ranges());
    }
  }
  for (const auto& layer : pinned->blocks.layers) {
    auto* dst = response->add_layers();
    dst->mutable_blocks()->Reserve(request.block_ids_size());
    for (const auto& block : layer) {
      auto* wire = dst->add_blocks();
      encode_ranges(block.key, wire->mutable_key());
      encode_ranges(block.value, wire->mutable_value());
      encode_ranges(block.index, wire->mutable_index());
    }
  }
  std::lock_guard lock(mutex_);
  auto it = remote_pages_.find(request.transfer_id());
  if (it == remote_pages_.end()) {
    return false;
  }
  it->second = std::move(pinned->registration);
  const auto& arena = pinned->arena;
  response->set_transfer_id(request.transfer_id());
  response->set_arena_base(reinterpret_cast<uintptr_t>(arena.base_address));
  response->set_page_bytes(arena.page_size_bytes);
  return true;
}

void MooncakeKVTransferState::release_remote_pages(
    const std::string& transfer_id) {
  std::shared_ptr<void> lease;
  {
    std::lock_guard lock(mutex_);
    const auto it = remote_pages_.find(transfer_id);
    if (it != remote_pages_.end()) {
      lease = std::move(it->second);
      remote_pages_.erase(it);
    }
  }
}

Status MooncakeKVTransferState::outgoing_page_plan(
    const std::string& addr,
    uint64_t* cluster_id,
    ReshardPlanTemplate* plan) const {
  std::lock_guard lock(mutex_);
  auto it = cache_peer_links_.find(addr);
  if (it == cache_peer_links_.end() ||
      !local_cache_layout_->uses_page_ranges()) {
    return Status(StatusCode::UNAVAILABLE, "no negotiated page range peer");
  }
  *cluster_id = it->second.cluster_id;
  if (it->second.plan) {
    *plan = *it->second.plan;
  }
  return {};
}

std::shared_ptr<void> MooncakeKVTransferEngine::pin_peer_pages(
    uint64_t cluster_id,
    const proto::PinVirtualKVPagesRequest& request,
    proto::PinVirtualKVPagesResponse* response) {
  auto channel =
      transport().get_or_create_channel(control_endpoint(cluster_id));
  if (!channel) {
    return nullptr;
  }
  auto lease =
      std::make_shared<RemotePageLease>(channel, request.transfer_id());
  proto::MooncakeTransferEngineService_Stub stub(channel.get());
  brpc::Controller controller;
  controller.set_timeout_ms(kPageControlTimeoutMs);
  controller.set_max_retry(0);
  stub.PinVirtualKVPages(&controller, &request, response, nullptr);
  if (controller.Failed()) {
    LOG(ERROR) << "PinVirtualKVPages failed: " << controller.ErrorText();
    return nullptr;
  }
  return lease;
}

bool MooncakeKVTransferEngine::prepare_pull_plan(
    const WorkerCacheLayoutManifest& local,
    uint64_t cluster_id,
    const std::string& remote_addr,
    ReshardPlanTemplate* plan) {
  std::lock_guard operation_lock(peer_operation_mutex_);
  std::lock_guard lock(peer_mutex_);
  auto peer = cache_peers_.find(remote_addr);
  if (peer == cache_peers_.end() ||
      peer->second.source_manifest.cluster_id != cluster_id ||
      peer->second.destination_manifest.incarnation_id !=
          local.incarnation_id ||
      peer->second.destination_manifest.layout_generation !=
          local.layout_generation ||
      !ReshardPlanner()
           .build_native_pull_plan(local, peer->second.source_manifest, plan)
           .ok()) {
    return false;
  }
  // A replicated PULL may use a rank that has no static PUSH plan.
  if (!peer->second.holds_session) {
    if (!open_local_session(remote_addr)) {
      return false;
    }
    peer->second.holds_session = true;
  }
  return true;
}

bool MooncakeKVTransferEngine::pull_source_partitions(
    const WorkerCacheLayoutManifest& local,
    uint64_t cluster_id,
    const std::string& remote_addr,
    const std::vector<KVTransferMapping>& mappings) {
  ReshardPlanTemplate plan;
  if (!prepare_pull_plan(local, cluster_id, remote_addr, &plan)) {
    return false;
  }
  // The peer's buffer order may differ. Resolve every role before submitting
  // the first read so missing state cannot leave a partial checkpoint.
  std::vector<ByteRegion> regions;
  const Status status = RequestRegionBinder().bind(
      plan, mappings, CacheNamespace::MAIN, /*layer_id=*/-1, &regions);
  if (!status.ok() || regions.empty()) {
    return false;
  }
  return move_memory_regions(
      remote_addr, regions, MooncakeTransferEngine::MoveOpcode::READ);
}

std::optional<VirtualKVTransfer>
MooncakeKVTransferEngine::prepare_page_transfer(
    const WorkerCacheLayoutManifest& local,
    const std::string& remote_addr,
    const std::vector<KVTransferMapping>& mappings,
    std::optional<uint64_t> pull_source) {
  ReshardPlanTemplate plan;
  uint64_t cluster_id = 0;
  if (pull_source) {
    cluster_id = *pull_source;
    if (!prepare_pull_plan(local, cluster_id, remote_addr, &plan)) {
      return std::nullopt;
    }
  } else if (!cache_state_.outgoing_page_plan(remote_addr, &cluster_id, &plan)
                  .ok()) {
    return std::nullopt;
  }
  VirtualKVTransfer transfer;
  if (plan.regions.empty()) {
    return transfer;
  }
  const KVTransferMapping* flat = nullptr;
  if (!local.uses_source_partitions()) {
    const auto it =
        std::ranges::find(mappings, proto::KV, &KVTransferMapping::group_id);
    if (it == mappings.end() || it->local_ids.size() != it->remote_ids.size()) {
      return std::nullopt;
    }
    if (it->local_ids.empty()) {
      return transfer;
    }
    flat = &*it;
  }
  auto pinned = cache_state_.pin_pages(
      local.incarnation_id, local.layout_generation, mappings);
  if (!pinned) {
    return std::nullopt;
  }
  proto::PinVirtualKVPagesRequest request;
  request.set_incarnation_id(pull_source ? plan.source_incarnation
                                         : plan.destination_incarnation);
  request.set_layout_generation(pull_source
                                    ? plan.source_layout_generation
                                    : plan.destination_layout_generation);
  request.set_transfer_id(ShortUUID().random());
  if (!flat) {
    for (const auto& mapping : mappings) {
      auto* partition = request.add_partitions();
      partition->set_group_id(static_cast<proto::BlockType>(mapping.group_id));
      partition->mutable_block_ids()->Assign(mapping.remote_ids.begin(),
                                             mapping.remote_ids.end());
    }
  } else {
    const auto& ids = flat->remote_ids;
    request.mutable_block_ids()->Assign(ids.begin(), ids.end());
  }
  proto::PinVirtualKVPagesResponse response;
  transfer.remote_pages = pin_peer_pages(cluster_id, request, &response);
  if (!transfer.remote_pages ||
      response.transfer_id() != request.transfer_id() ||
      !response.arena_base() || !response.page_bytes() ||
      static_cast<size_t>(response.layers_size()) !=
          pinned->blocks.layers.size() ||
      static_cast<size_t>(response.tensors_size()) !=
          pinned->partitions.tensors.size()) {
    return std::nullopt;
  }
  if (!flat) {
    PinnedKVPartitions remote;
    remote.tensors.reserve(response.tensors_size());
    for (const auto& wire : response.tensors()) {
      if (!wire.has_group_id() || !wire.has_layer_id() || !wire.has_role()) {
        return std::nullopt;
      }
      auto& tensor = remote.tensors.emplace_back();
      tensor.group_id = wire.group_id();
      tensor.layer_id = wire.layer_id();
      tensor.role = wire.role();
      tensor.blocks.reserve(wire.blocks_size());
      for (const auto& block : wire.blocks()) {
        if (!decode_ranges(block.ranges(),
                           response.page_bytes(),
                           &tensor.blocks.emplace_back())) {
          return std::nullopt;
        }
      }
    }
    transfer.layers.resize(
        local.partitions.at(CacheNamespace::MAIN).layers.size());
    const Status status = RequestRegionBinder().bind_partition_ranges(
        plan, mappings, pinned->partitions, remote, &transfer.layers);
    if (!status.ok()) {
      LOG(ERROR) << "Invalid source cache ranges: " << status.message();
      return std::nullopt;
    }
  } else {
    PinnedKVBlocks remote;
    remote.layers.reserve(response.layers_size());
    for (const auto& layer : response.layers()) {
      if (layer.blocks_size() != request.block_ids_size()) {
        return std::nullopt;
      }
      auto& blocks = remote.layers.emplace_back();
      blocks.reserve(layer.blocks_size());
      for (const auto& wire : layer.blocks()) {
        auto& block = blocks.emplace_back();
        if (!decode_ranges(wire.key(), response.page_bytes(), &block.key) ||
            !decode_ranges(wire.value(), response.page_bytes(), &block.value) ||
            !decode_ranges(wire.index(), response.page_bytes(), &block.index)) {
          return std::nullopt;
        }
      }
    }
    transfer.layers.resize(remote.layers.size());
    for (size_t layer = 0; layer < remote.layers.size(); ++layer) {
      const Status status = RequestRegionBinder().bind_page_ranges(
          plan, *flat, pinned->blocks, remote, layer, &transfer.layers[layer]);
      if (!status.ok()) {
        LOG(ERROR) << "Invalid virtual cache ranges: " << status.message();
        return std::nullopt;
      }
    }
  }
  transfer.local_base = reinterpret_cast<uintptr_t>(pinned->arena.base_address);
  transfer.remote_base = response.arena_base();
  transfer.local_pages = std::move(pinned->registration);
  return transfer;
}

void MooncakeKVTransferService::PinVirtualKVPages(
    google::protobuf::RpcController* controller,
    const proto::PinVirtualKVPagesRequest* request,
    proto::PinVirtualKVPagesResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  response->Clear();
  if (!state_->pin_remote_pages(*request, response)) {
    response->Clear();
  }
}

void MooncakeKVTransferService::ReleaseVirtualKVPages(
    google::protobuf::RpcController* controller,
    const proto::ReleaseVirtualKVPagesRequest* request,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  state_->release_remote_pages(request->transfer_id());
  response->set_ok(true);
}

MooncakeKVTransferService::MooncakeKVTransferService()
    : state_(MooncakeKVTransferState::shared_instance()) {}

MooncakeKVTransferService::MooncakeKVTransferService(
    std::shared_ptr<MooncakeKVTransferState> state)
    : state_(std::move(state)) {}

void MooncakeKVTransferService::SetCachePeer(
    ::google::protobuf::RpcController* controller,
    const proto::CachePeerRequest* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr || controller == nullptr) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  if (!request->has_destination_manifest() ||
      request->mode() == proto::CACHE_PEER_MODE_UNSPECIFIED) {
    LOG(ERROR) << "SetCachePeer request is incomplete.";
    response->set_ok(false);
    return;
  }

  WorkerCacheLayoutManifest peer_manifest;
  const Status decode_status =
      cache_layout_from_proto(request->destination_manifest(), &peer_manifest);
  if (!decode_status.ok()) {
    LOG(ERROR) << "SetCachePeer received an invalid cache layout: "
               << decode_status.message();
    response->set_ok(false);
    return;
  }

  CachePeerMode mode = CachePeerMode::ABSENT;
  if (request->mode() == proto::CACHE_PEER_MODE_ACTIVE) {
    mode = CachePeerMode::ACTIVE;
  } else if (request->mode() == proto::CACHE_PEER_MODE_PLAN_ONLY) {
    mode = CachePeerMode::PLAN_ONLY;
  } else if (request->mode() != proto::CACHE_PEER_MODE_ABSENT) {
    LOG(ERROR) << "SetCachePeer received an invalid mode.";
    response->set_ok(false);
    return;
  }

  const Status status = state_->set_cache_peer(peer_manifest, mode);
  if (!status.ok()) {
    LOG(ERROR) << "SetCachePeer failed: " << status.message();
  }
  response->set_ok(status.ok());
}

void MooncakeKVTransferService::GetCacheLayoutManifest(
    ::google::protobuf::RpcController* controller,
    const proto::CacheLayoutRequest* request,
    proto::WorkerCacheLayoutManifest* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr || controller == nullptr) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  std::optional<WorkerCacheLayoutManifest> manifest =
      state_->local_cache_layout();
  if (!manifest.has_value()) {
    LOG(ERROR) << "GetCacheLayoutManifest called before cache registration.";
    response->Clear();
    return;
  }
  // Unknown request fields must not be mistaken for a legacy Empty request.
  if (!request->GetReflection()->GetUnknownFields(*request).empty()) {
    response->Clear();
    return;
  }
  const auto& versions = request->supported_versions();
  uint32_t selected = versions.empty() ? kLegacyCacheLayoutSchemaVersion : 0;
  for (const uint32_t version : versions) {
    if (version > selected && manifest->supports_version(version)) {
      selected = version;
    }
  }
  if (!manifest->select_version(selected)) {
    response->Clear();
    return;
  }
  cache_layout_to_proto(*manifest, response);
}

void MooncakeKVTransferService::GetVirtualKVCacheOffsets(
    ::google::protobuf::RpcController* controller,
    const proto::VirtualKVCacheOffsetsRequest* request,
    proto::VirtualKVCacheOffsetsResponse* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr || controller == nullptr) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  response->Clear();
  const std::vector<uint64_t> block_ids(request->block_ids().begin(),
                                        request->block_ids().end());
  WorkerCacheLayoutManifest manifest;
  std::vector<VirtualKVCacheLayerGlobalOffsets> layer_offsets;
  uint64_t page_size_bytes = 0;
  const Status status =
      state_->get_virtual_offsets(request->incarnation_id(),
                                  request->layout_generation(),
                                  block_ids,
                                  &manifest,
                                  &layer_offsets,
                                  &page_size_bytes);
  if (!status.ok()) {
    LOG(ERROR) << "GetVirtualKVCacheOffsets failed: " << status.message();
    return;
  }
  response->set_incarnation_id(manifest.incarnation_id);
  response->set_layout_generation(manifest.layout_generation);
  response->set_physical_page_size_bytes(page_size_bytes);
  for (size_t layer_id = 0; layer_id < layer_offsets.size(); ++layer_id) {
    proto::VirtualKVCacheLayerOffsets* output = response->add_layer_offsets();
    output->set_layer_id(static_cast<int64_t>(layer_id));
    const VirtualKVCacheLayerGlobalOffsets& offsets = layer_offsets[layer_id];
    output->mutable_k_offsets()->Assign(offsets.k_offsets.begin(),
                                        offsets.k_offsets.end());
    output->mutable_v_offsets()->Assign(offsets.v_offsets.begin(),
                                        offsets.v_offsets.end());
    output->mutable_index_offsets()->Assign(offsets.index_offsets.begin(),
                                            offsets.index_offsets.end());
  }
  response->set_ok(true);
}

}  // namespace xllm
