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

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/framework/transfer/mooncake_transfer_engine.h"
#include "core/kv_cache/transfer/cache_layout.h"
#include "core/kv_cache/transfer/reshard_planner.h"
#include "core/kv_cache/transfer/vmm_kv_transfer_provider.h"
#include "mooncake_transfer_engine.pb.h"

namespace xllm {

enum class CachePeerMode : int8_t {
  ACTIVE = 0,
  PLAN_ONLY = 1,
  ABSENT = 2,
};

class MooncakeKVTransferService;

// Binds physical offsets to one local link and both registered cache layouts.
struct VmmKVPullSession {
  uint64_t link_epoch = 0;
  uint64_t source_cluster_id = 0;
  std::string source_addr;
  std::string source_incarnation;
  uint64_t source_layout_generation = 0;
  uint64_t destination_cluster_id = 0;
  std::string destination_addr;
  std::string destination_incarnation;
  uint64_t destination_layout_generation = 0;
};

// A transfer owns both registrations until every submitted layer has drained.
struct VirtualKVTransfer {
  uint64_t local_base = 0;
  uint64_t remote_base = 0;
  std::vector<std::vector<ByteRegion>> layers;
  // Release local pages first to disconnect before peer deregistration.
  std::shared_ptr<void> remote_pages;
  std::shared_ptr<void> local_pages;
};

struct PinnedTransferPages {
  VmmKVTransferRegion arena;
  PinnedKVBlocks blocks;
  PinnedKVPartitions partitions;
  std::shared_ptr<void> registration;
};

class MooncakeKVTransferState final {
 public:
  static MooncakeKVTransferState& get_instance();
  static std::shared_ptr<MooncakeKVTransferState> shared_instance();
  explicit MooncakeKVTransferState(MooncakeTransferEngineCore& transport);
  ~MooncakeKVTransferState();

  MooncakeTransferEngineCore& transport() const { return transport_; }

  Status set_local_cache_layout(const WorkerCacheLayoutManifest& manifest);
  Status set_vmm_provider(std::string model_id,
                          std::shared_ptr<VmmKVTransferProvider> provider);
  Status get_virtual_offsets(
      const std::string& incarnation_id,
      uint64_t layout_generation,
      const std::vector<uint64_t>& block_ids,
      WorkerCacheLayoutManifest* manifest,
      std::vector<VirtualKVCacheLayerGlobalOffsets>* layer_offsets,
      uint64_t* physical_page_size_bytes) const;
  std::optional<WorkerCacheLayoutManifest> local_cache_layout() const;
  std::optional<PinnedTransferPages> pin_pages(
      const std::string& incarnation_id,
      uint64_t layout_generation,
      const std::vector<KVTransferMapping>& mappings) const;
  bool pin_remote_pages(const proto::PinVirtualKVPagesRequest& request,
                        proto::PinVirtualKVPagesResponse* response);
  void release_remote_pages(const std::string& transfer_id);
  Status outgoing_page_plan(const std::string& addr,
                            uint64_t* cluster_id,
                            ReshardPlanTemplate* plan) const;
  Status set_cache_peer(const WorkerCacheLayoutManifest& peer_manifest,
                        CachePeerMode mode);
  Status bind_outgoing_regions(const std::string& remote_addr,
                               const std::vector<KVTransferMapping>& mappings,
                               CacheNamespace cache_namespace,
                               int64_t layer_id,
                               std::vector<ByteRegion>* regions) const;
  Status bind_outgoing_regions_explicit(
      const std::string& remote_addr,
      const std::vector<ExplicitResourceMapping>& mappings,
      CacheNamespace cache_namespace,
      int64_t layer_id,
      std::vector<ByteRegion>* regions) const;

 private:
  mutable std::mutex mutex_;
  MooncakeTransferEngineCore& transport_;
  std::unordered_map<std::string, std::shared_ptr<void>> remote_pages_;
  struct CachePeerLink {
    uint64_t cluster_id = 0;
    std::string destination_incarnation;
    uint64_t destination_layout_generation = 0;
    CachePeerMode mode = CachePeerMode::PLAN_ONLY;
    std::optional<ReshardPlanTemplate> plan;
    bool holds_session = false;
  };
  std::optional<WorkerCacheLayoutManifest> local_cache_layout_;
  std::string vmm_model_id_;
  std::shared_ptr<VmmKVTransferProvider> vmm_provider_;
  std::unordered_map<std::string, CachePeerLink> cache_peer_links_;
};

// KV-specific adapter over the shared byte transport.
class MooncakeKVTransferEngine : public MooncakeTransferEngine {
 public:
  MooncakeKVTransferEngine(uint16_t listen_port, const torch::Device& device);
  std::string initialize() override;
  bool link_sessions(const std::vector<uint64_t>& cluster_ids,
                     const std::vector<std::string>& remote_addrs);

  Status set_local_cache_layout(const WorkerCacheLayoutManifest& manifest);
  Status set_vmm_provider(std::string model_id,
                          std::shared_ptr<VmmKVTransferProvider> provider);
  bool pull_source_partitions(const WorkerCacheLayoutManifest& local,
                              uint64_t cluster_id,
                              const std::string& remote_addr,
                              const std::vector<KVTransferMapping>& mappings);
  std::optional<VirtualKVTransfer> prepare_page_transfer(
      const WorkerCacheLayoutManifest& local,
      const std::string& remote_addr,
      const std::vector<KVTransferMapping>& mappings,
      std::optional<uint64_t> pull_source);
  virtual bool get_remote_virtual_offsets(
      uint64_t cluster_id,
      const std::string& remote_addr,
      const std::vector<uint64_t>& block_ids,
      WorkerCacheLayoutManifest* manifest,
      std::vector<VirtualKVCacheLayerGlobalOffsets>* layer_offsets,
      VmmKVPullSession* session = nullptr);

  Status bind_outgoing_regions(const std::string& remote_addr,
                               const std::vector<KVTransferMapping>& mappings,
                               CacheNamespace cache_namespace,
                               int64_t layer_id,
                               std::vector<ByteRegion>* regions) const;
  Status bind_outgoing_regions_explicit(
      const std::string& remote_addr,
      const std::vector<ExplicitResourceMapping>& mappings,
      CacheNamespace cache_namespace,
      int64_t layer_id,
      std::vector<ByteRegion>* regions) const;

  bool close_session(uint64_t cluster_id, const std::string& remote_addr);

  bool move_memory_groups(const std::string& remote_addr,
                          const std::vector<BufferTransferMapping>& mappings,
                          MoveOpcode move_opcode) override;

  // Validate the offsets' link and keep it alive for this complete READ.
  virtual bool move_memory_regions_with_session(
      const std::string& remote_addr,
      const VmmKVPullSession& session,
      const std::vector<ByteRegion>& regions,
      MoveOpcode move_opcode);

 protected:
  MooncakeKVTransferEngine(uint16_t listen_port,
                           const torch::Device& device,
                           MooncakeKVTransferState& state);
  virtual bool fetch_cache_layout(const proto::CacheLayoutRequest& request,
                                  uint64_t cluster_id,
                                  const std::string& remote_addr,
                                  WorkerCacheLayoutManifest* manifest);
  virtual bool set_remote_peer(uint64_t cluster_id,
                               const std::string& remote_addr,
                               const WorkerCacheLayoutManifest& manifest,
                               CachePeerMode mode);
  virtual bool open_local_session(const std::string& remote_addr);
  virtual bool close_local_session(const std::string& remote_addr);
  virtual std::shared_ptr<void> pin_peer_pages(
      uint64_t cluster_id,
      const proto::PinVirtualKVPagesRequest& request,
      proto::PinVirtualKVPagesResponse* response);
  virtual bool fetch_virtual_offsets(
      uint64_t cluster_id,
      const proto::VirtualKVCacheOffsetsRequest& request,
      proto::VirtualKVCacheOffsetsResponse* response);

 private:
  bool prepare_pull_plan(const WorkerCacheLayoutManifest& local,
                         uint64_t cluster_id,
                         const std::string& remote_addr,
                         ReshardPlanTemplate* plan);
  bool ensure_pull_session_locked(const std::string& remote_addr);
  void record_pending_remote_unlink(
      uint64_t cluster_id,
      const std::string& remote_addr,
      const WorkerCacheLayoutManifest& destination_manifest);

  struct LocalCachePeer {
    WorkerCacheLayoutManifest destination_manifest;
    WorkerCacheLayoutManifest source_manifest;
    std::string source_incarnation;
    uint64_t source_layout_generation = 0;
    CachePeerMode mode = CachePeerMode::PLAN_ONLY;
    uint64_t link_epoch = 0;
    bool holds_session = false;
  };
  struct PendingRemoteUnlink {
    uint64_t cluster_id = 0;
    WorkerCacheLayoutManifest destination_manifest;
  };
  MooncakeKVTransferState& cache_state_;
  std::mutex peer_operation_mutex_;
  std::mutex peer_mutex_;
  uint64_t next_link_epoch_ = 1;
  std::unordered_map<std::string, LocalCachePeer> cache_peers_;
  std::unordered_map<std::string, PendingRemoteUnlink> pending_remote_unlinks_;
};

class MooncakeKVTransferService final
    : public proto::MooncakeTransferEngineService {
 public:
  MooncakeKVTransferService();
  explicit MooncakeKVTransferService(
      std::shared_ptr<MooncakeKVTransferState> state);
  void SetCachePeer(google::protobuf::RpcController* controller,
                    const proto::CachePeerRequest* request,
                    proto::Status* response,
                    google::protobuf::Closure* done) override;

  void GetCacheLayoutManifest(google::protobuf::RpcController* controller,
                              const proto::CacheLayoutRequest* request,
                              proto::WorkerCacheLayoutManifest* response,
                              google::protobuf::Closure* done) override;
  void PinVirtualKVPages(google::protobuf::RpcController* controller,
                         const proto::PinVirtualKVPagesRequest* request,
                         proto::PinVirtualKVPagesResponse* response,
                         google::protobuf::Closure* done) override;
  void ReleaseVirtualKVPages(google::protobuf::RpcController* controller,
                             const proto::ReleaseVirtualKVPagesRequest* request,
                             proto::Status* response,
                             google::protobuf::Closure* done) override;
  void GetVirtualKVCacheOffsets(
      google::protobuf::RpcController* controller,
      const proto::VirtualKVCacheOffsetsRequest* request,
      proto::VirtualKVCacheOffsetsResponse* response,
      google::protobuf::Closure* done) override;

 private:
  std::shared_ptr<MooncakeKVTransferState> state_;
};

}  // namespace xllm
