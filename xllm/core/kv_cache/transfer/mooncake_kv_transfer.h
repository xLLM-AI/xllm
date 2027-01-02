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

#pragma once

#include <optional>
#include <string>

#include "core/kv_cache/transfer/cache_layout.h"
#include "core/kv_cache/transfer/kv_transfer.h"
#include "core/kv_cache/transfer/mooncake_kv_transfer_engine.h"

namespace xllm {

// Base class for Mooncake-based KV cache transfer.
// Default and VirtualMemory subclasses inherit this class (single inheritance).
class MooncakeKVTransferBase : public KVTransfer {
 public:
  explicit MooncakeKVTransferBase(
      std::unique_ptr<MooncakeKVTransferEngine> engine);
  ~MooncakeKVTransferBase() override = default;

  bool initialize() override;

  void configure_cache_layout(const ParallelArgs& parallel_args,
                              const ModelCacheLayout& model_layout,
                              std::string checkpoint_id = {}) override;

  void get_cache_info(uint64_t& cluster_id, std::string& addr) override;

  bool link_clusters(const std::vector<uint64_t>& cluster_ids,
                     const std::vector<std::string>& remote_addrs,
                     const std::vector<uint16_t>& ports) override;

  bool unlink_cluster(const uint64_t& cluster_id,
                      const std::string& remote_addr,
                      const uint16_t port,
                      bool force_flag = false) override;

  void merge_kv_blocks(
      std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
      const std::vector<TransferKVInfo>& transfer_kv_infos) override;

 protected:
  std::string addr_;
  std::string incarnation_id_;
  uint64_t cluster_id_;
  int64_t num_layers_ = 0;

  std::unique_ptr<MooncakeKVTransferEngine> mooncake_te_;
  std::optional<CacheRegistrationContext> pending_registration_context_;
  WorkerCacheLayoutManifest local_cache_layout_;
  uint64_t layout_generation_ = 0;

  void publish_cache_layout(std::vector<CacheTensorManifest> tensor_manifests);
};

class MooncakeKVTransferDefault final : public MooncakeKVTransferBase {
 public:
  explicit MooncakeKVTransferDefault(
      std::unique_ptr<MooncakeKVTransferEngine> engine);

  void register_kv_cache(
      const std::vector<KVCache>& kv_caches,
      const KVCacheShape& kv_cache_shape,
      torch::ScalarType dtype,
      CacheNamespace cache_namespace = CacheNamespace::MAIN) override;

  bool pull_kv_blocks(const uint64_t src_cluster_id,
                      const std::string& src_addr,
                      const std::vector<KVTransferMapping>& mappings) override;

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
  std::vector<std::string> push_kv_blocks(
      std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
      std::shared_ptr<KVPushSynchronizerImpl>& layer_synchronizer,
      CacheNamespace cache_namespace,
      int32_t kv_split_rank,
      int32_t kv_split_size) override;
#endif

 private:
  struct RegisteredBufferDesc {
    int64_t buf_id;
    KVCacheTensorRole role;
    int32_t group_id;
    uint64_t prefill_id_ = 0;
  };

  using BufLayout = std::vector<std::vector<RegisteredBufferDesc>>;

  int64_t registered_buffers_ = 0;
  BufLayout main_layout_;
  BufLayout spec_layout_;
};

class MooncakeVmmKVTransfer final : public MooncakeKVTransferBase {
 public:
  MooncakeVmmKVTransfer(uint16_t listen_port,
                        const torch::Device& device,
                        std::string model_id,
                        std::unique_ptr<VmmKVTransferProvider> memory_provider);

  void register_kv_cache(
      const std::vector<KVCache>& kv_caches,
      const KVCacheShape& kv_cache_shape,
      torch::ScalarType dtype,
      CacheNamespace cache_namespace = CacheNamespace::MAIN) override;

  bool pull_kv_blocks(const uint64_t src_cluster_id,
                      const std::string& src_addr,
                      const std::vector<KVTransferMapping>& mappings) override;

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
  std::vector<std::string> push_kv_blocks(
      std::unordered_map<std::string, KVCacheInfo>& merged_kv_infos,
      std::shared_ptr<KVPushSynchronizerImpl>& layer_synchronizer,
      CacheNamespace cache_namespace,
      int32_t kv_split_rank,
      int32_t kv_split_size) override;
#endif

 private:
  // Register the shared memory region supplied by the runtime.
  bool build_explicit_mappings(
      const KVTransferMapping& mapping,
      const VirtualKVCacheLayerGlobalOffsets& remote_offsets,
      int64_t layer_id,
      std::vector<ExplicitResourceMapping>& explicit_mappings) const;

  const std::string model_id_;
  std::shared_ptr<VmmKVTransferProvider> memory_provider_;
};

}  // namespace xllm
