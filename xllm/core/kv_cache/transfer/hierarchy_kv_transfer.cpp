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

#include "core/kv_cache/transfer/hierarchy_kv_transfer.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/kv_cache/storage/kv_cache_create_options.h"
#include "core/kv_cache/transfer/kv_cache_store.h"
#include "core/platform/layer_synchronizer.h"
#include "core/platform/stream_event.h"
#include "core/util/tensor_helper.h"

#if defined(USE_NPU)
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include "core/kv_cache/transfer/host_transfer/fabric_transfer.h"
#endif

namespace xllm {
namespace {

class LoadEventSynchronizer final : public LayerSynchronizer {
 public:
  LoadEventSynchronizer(std::shared_ptr<LayerSynchronizer> source,
                        int64_t event_index)
      : source_(std::move(source)), event_index_(event_index) {}

  bool synchronize_layer(int64_t /*layer_index*/) override {
    return source_->synchronize_layer(event_index_);
  }

  bool wait_layer_on_current_stream(int64_t /*layer_index*/) override {
    return source_->wait_layer_on_current_stream(event_index_);
  }

  bool record_stream(int64_t /*layer_index*/, Stream* stream) override {
    return source_->record_stream(event_index_, stream);
  }

  void abort() override { source_->abort(); }
  uint32_t size() const override { return 1; }

 private:
  std::shared_ptr<LayerSynchronizer> source_;
  int64_t event_index_;
};

std::string make_store_local_hostname(const std::string& configured,
                                      uint32_t worker_id) {
  constexpr uint32_t kDefaultPort = 12345;
  if (configured.empty()) {
    return "127.0.0.1:" + std::to_string(kDefaultPort + worker_id);
  }

  std::string host = configured;
  uint32_t port = kDefaultPort;
  size_t host_end = std::string::npos;
  size_t port_begin = std::string::npos;
  const size_t bracket_end = configured.find("]:");
  if (!configured.empty() && configured.front() == '[' &&
      bracket_end != std::string::npos) {
    host_end = bracket_end + 1;
    port_begin = bracket_end + 2;
  } else {
    const size_t last_colon = configured.rfind(':');
    const bool has_single_colon = last_colon != std::string::npos &&
                                  configured.find(':') == last_colon &&
                                  last_colon + 1 < configured.size();
    if (has_single_colon) {
      host_end = last_colon;
      port_begin = last_colon + 1;
    }
  }
  if (port_begin != std::string::npos) {
    const std::string port_text = configured.substr(port_begin);
    const bool numeric =
        std::all_of(port_text.begin(), port_text.end(), [](char character) {
          return character >= '0' && character <= '9';
        });
    if (numeric) {
      port = static_cast<uint32_t>(std::stoul(port_text));
      host = configured.substr(0, host_end);
    }
  }
  CHECK_LE(worker_id, 65535U);
  CHECK_LE(port, 65535U - worker_id)
      << "Mooncake local endpoint port exceeds 65535.";
  return host + ":" + std::to_string(port + worker_id);
}

}  // namespace

HierarchyKVTransfer::HierarchyKVTransfer(const Options& options,
                                         const torch::Device& device)
    : options_(options), device_(device) {
  device_.set_device();
  device_.init_device_context();
  load_threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/2,
      /*init_func=*/[this]() mutable { device_.set_device(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"HierarchyKVTransfer.load");
}

HierarchyKVTransfer::HierarchyKVTransfer(
    const Options& options,
    const torch::Device& device,
    const Stream* compute_stream,
    std::vector<xllm::KVCache>* kv_caches_ptr,
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options)
    : HierarchyKVTransfer(options, device) {
  CacheRegistration registration;
  registration.role = CacheRole::TARGET;
  registration.enable_mla = options.enable_mla();
  registration.device_kv_caches = kv_caches_ptr;
  registration.kv_cache_shape = kv_cache_shape;
  registration.create_options = create_options;
  registration.producer_stream = compute_stream;
  register_cache(std::move(registration));
  CHECK(finalize_registration());
}

HierarchyKVTransfer::~HierarchyKVTransfer() { shutdown(); }

void HierarchyKVTransfer::register_cache(CacheRegistration registration) {
  CHECK(!registration_finalized_)
      << "Hierarchy KV cache registration is already finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(registration.device_kv_caches != nullptr)
      << "Device KV caches must not be null.";
  CHECK(!registration.device_kv_caches->empty())
      << "Device KV caches must not be empty.";
  CHECK(registration.producer_stream != nullptr)
      << "Producer stream must not be null.";
  const auto duplicate_role =
      std::find_if(cache_domains_.begin(),
                   cache_domains_.end(),
                   [&registration](const CacheDomain& domain) {
                     return domain.role == registration.role;
                   });
  CHECK(duplicate_role == cache_domains_.end())
      << "Cache role is already registered.";

  CacheDomain domain;
  domain.handle = static_cast<CacheHandle>(cache_domains_.size());
  domain.role = registration.role;
  domain.enable_mla = registration.enable_mla;
  domain.tensor_layout = registration.tensor_layout;
  domain.device_kv_caches = registration.device_kv_caches;
  domain.kv_cache_shape = std::move(registration.kv_cache_shape);
  domain.create_options = std::move(registration.create_options);
  domain.producer_stream = registration.producer_stream;
  domain.store_key_component = std::move(registration.store_key_component);
  if (domain.store_key_component.empty()) {
    domain.store_key_component =
        domain.role == CacheRole::TARGET ? "main" : "draft";
  }
  cache_domains_.emplace_back(std::move(domain));
}

bool HierarchyKVTransfer::finalize_registration() {
  CHECK(!registration_finalized_)
      << "Hierarchy KV cache registration is already finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!cache_domains_.empty()) << "No KV cache domain is registered.";

  const Stream* producer_stream = cache_domains_.front().producer_stream;
  for (const CacheDomain& domain : cache_domains_) {
    CHECK_EQ(domain.producer_stream, producer_stream)
        << "All KV cache domains must share one producer stream in phase two.";
  }

  HostKVTransferConfig config;
  if (options_.host_blocks_factor() > 1.0) {
    config.layer_copy_batches = options_.layers_wise_copy_batchs();
#if defined(USE_NPU)
    if (options_.enable_fabric_host_kv()) {
      const bool shared = std::any_of(
          cache_domains_.begin(),
          cache_domains_.end(),
          [](const CacheDomain& domain) {
            return domain.role == CacheRole::TARGET &&
                   domain.kv_cache_shape.shared_fabric_host_storage();
          });
      CHECK(!shared || options_.world_group != nullptr);
      config.fabric_allocator = std::make_shared<FabricHostAllocator>(
          device_.index(),
          shared ? options_.world_group : nullptr,
          options_.workers_per_dp());
    }
#else
    CHECK(!options_.enable_fabric_host_kv()) << "Fabric Host KV requires NPU.";
#endif
    int64_t max_layer_count = 0;
    std::vector<HostKVGroupLayout> combined_groups;
    for (CacheDomain& domain : cache_domains_) {
      domain.device_caches_by_type = build_device_groups(&domain);
      create_host_cache(&domain, config);
      domain.host_layout =
          std::make_unique<HostKVLayout>(create_host_kv_layout(domain));
      max_layer_count = std::max<int64_t>(
          max_layer_count,
          static_cast<int64_t>(domain.device_kv_caches->size()));
      const std::vector<HostKVGroupLayout>& domain_groups =
          domain.host_layout->groups();
      combined_groups.insert(
          combined_groups.end(), domain_groups.begin(), domain_groups.end());
    }

#if defined(USE_NPU)
    if (config.fabric_allocator != nullptr) {
      config.fabric_allocator->finish_registration();
    }
#endif
    host_kv_transfer_ = create_host_kv_transfer(
        HostKVLayout(max_layer_count, std::move(combined_groups), device_),
        device_,
        *producer_stream,
        config);
  }

  if (options_.enable_kvcache_store()) {
    CHECK(options_.host_blocks_factor() > 1.0)
        << "Mooncake Store requires Host cache capacity.";
    HostCacheStoreIndex store_index;
    for (CacheDomain& domain : cache_domains_) {
      CHECK(!domain.store_key_component.empty())
          << "Mooncake Store requires a cache key component.";
      for (auto& [block_type, host_cache] : domain.host_caches_by_type) {
        HostCacheStoreEntry entry{domain.handle,
                                  domain.store_key_component,
                                  host_cache.get(),
                                  domain.enable_mla,
                                  domain.role == CacheRole::TARGET};
#if defined(USE_NPU)
        if (config.fabric_allocator && config.fabric_allocator->is_shared()) {
          for (const auto& [role, tensor] :
               host_cache->get_block_type_tensors(block_type)) {
            if (!config.fabric_allocator->binding(tensor).write_owner) {
              entry.peer_restored_roles.insert(role);
            }
          }
        }
#endif
        store_index[block_type].emplace_back(std::move(entry));
      }
    }
    KVCacheStoreInitConfig store_config;
    const std::string store_local_hostname = make_store_local_hostname(
        options_.store_local_hostname(), options_.store_worker_id());
    store_config.localhost_name = store_local_hostname;
    store_config.backend = options_.store_backend();
    store_config.protocol = options_.store_protocol();
    store_config.rdma_devices = options_.store_rdma_devices();
    store_config.metadata_server = options_.store_metadata_server();
    store_config.master_server_address = options_.store_master_server_address();
    store_config.model_id = options_.store_namespace();
    store_config.tp_rank = options_.tp_rank();
    store_config.tp_size = options_.tp_size();
    store_config.kv_split_size = options_.kv_split_size();
    store_config.kv_split_rank = options_.kv_split_rank();
    store_config.dp_local_rank = options_.dp_local_rank();
    store_config.kv_replica_rank = options_.kv_replica_rank();
    LOG(INFO) << "[Mooncake][StoreEngine] initialize, endpoint="
              << store_local_hostname << ", protocol=" << store_config.protocol
              << ", worker_rank=" << options_.store_worker_id()
              << ", tp_rank=" << store_config.tp_rank
              << ", tp_size=" << store_config.tp_size
              << ", kv_split_size=" << store_config.kv_split_size
              << ", kv_split_rank=" << store_config.kv_split_rank;
    kv_cache_store_ = std::make_unique<KVCacheStore>();
    CHECK(kv_cache_store_->init(store_config, std::move(store_index)))
        << "Failed to initialize Mooncake Store.";
    LOG(INFO) << "[Mooncake][StoreEngine] ready, endpoint="
              << store_local_hostname << ", protocol=" << store_config.protocol
              << ", worker_rank=" << options_.store_worker_id()
              << ", tp_rank=" << store_config.tp_rank
              << ", tp_size=" << store_config.tp_size
              << ", kv_split_size=" << store_config.kv_split_size
              << ", kv_split_rank=" << store_config.kv_split_rank;
  }
  registration_finalized_ = true;
  return true;
}

void HierarchyKVTransfer::get_store_key_layout(
    proto::StoreKeyLayout* layout) const {
  CHECK(kv_cache_store_ != nullptr);
  kv_cache_store_->get_store_key_layout(layout);
}

void HierarchyKVTransfer::shutdown() {
  if (shutdown_) {
    return;
  }
  shutdown_ = true;
  // No load task may outlive transfer resources or Host cache storage.
  load_threadpool_.reset();
  device_.set_device();
  if (host_kv_transfer_ != nullptr) {
    host_kv_transfer_->drain();
    host_kv_transfer_.reset();
  }
  kv_cache_store_.reset();
  for (CacheDomain& domain : cache_domains_) {
    domain.host_layout.reset();
    domain.host_caches_by_type.clear();
  }
  std::lock_guard<std::mutex> lock(mutex_);
  load_synchronizers_.clear();
  load_completion_synchronizers_.clear();
  writeback_events_.clear();
}

int32_t HierarchyKVTransfer::domain_group_id(CacheHandle handle,
                                             BlockType block_type) {
  constexpr int32_t kBlockTypeCount = cache_group_id(BlockType::C2) + 1;
  return static_cast<int32_t>(handle) * kBlockTypeCount +
         cache_group_id(block_type);
}

HierarchyKVTransfer::GroupedCaches HierarchyKVTransfer::build_device_groups(
    CacheDomain* domain) const {
  CHECK(domain != nullptr);
  CHECK(domain->device_kv_caches != nullptr);
  GroupedCaches device_groups;
  const std::vector<BlockType> block_types = {BlockType::KV,
                                              BlockType::LINEAR,
                                              BlockType::SWA,
                                              BlockType::C4,
                                              BlockType::C128};
  for (int64_t layer_id = 0;
       layer_id < static_cast<int64_t>(domain->device_kv_caches->size());
       ++layer_id) {
    KVCache& kv_cache =
        domain->device_kv_caches->at(static_cast<size_t>(layer_id));
    for (BlockType type : block_types) {
      if (!kv_cache.get_block_type_tensors(type).empty()) {
        device_groups[type].emplace_back(&kv_cache);
        domain->layer_ids_by_type[type].emplace_back(layer_id);
      }
    }
  }
  return device_groups;
}

void HierarchyKVTransfer::create_host_cache(
    CacheDomain* domain,
    const HostKVTransferConfig& config) {
  CHECK(domain != nullptr);
  CHECK(!domain->device_caches_by_type.empty())
      << "Device cache groups must not be empty.";
  for (const auto& [block_type, group_caches] : domain->device_caches_by_type) {
    if (group_caches.empty()) {
      continue;
    }
    KVCacheCreateOptions host_options = domain->create_options;
    host_options.device(torch::Device(torch::kCPU))
        .enable_vmm_kvcache(false)
        .tensor_allocator(nullptr)
        .host_blocks_factor(options_.host_blocks_factor());
#if defined(USE_NPU)
    host_options.enable_kv_cache_huge_page_allocator(false);
    if (config.fabric_allocator != nullptr) {
      if (config.fabric_allocator->is_shared()) {
        // TODO: Include the Draft domain's DCP split rank in the Host sharing
        // key and verify a Fabric round trip with distinct Draft shards.
        const int32_t split_rank =
            domain->role == CacheRole::TARGET &&
                    is_kv_split_cache_block_type(block_type)
                ? options_.kv_split_rank()
                : 0;
        config.fabric_allocator->set_shard_layout(
            domain->tensor_layout, split_rank, block_type, group_caches);
      }
      host_options.tensor_allocator(config.fabric_allocator);
    }
#endif
    domain->host_caches_by_type[block_type] =
        std::make_unique<KVCache>(domain->kv_cache_shape,
                                  host_options,
                                  block_type,
                                  static_cast<int64_t>(group_caches.size()));
  }
}

HostKVLayout HierarchyKVTransfer::create_host_kv_layout(
    const CacheDomain& domain) const {
  std::vector<HostKVGroupLayout> groups;
  groups.reserve(domain.device_caches_by_type.size());
  for (const auto& [block_type, group_caches] : domain.device_caches_by_type) {
    auto host_it = domain.host_caches_by_type.find(block_type);
    auto layer_ids_it = domain.layer_ids_by_type.find(block_type);
    CHECK(host_it != domain.host_caches_by_type.end());
    CHECK(layer_ids_it != domain.layer_ids_by_type.end());
    CHECK_EQ(group_caches.size(), layer_ids_it->second.size());

    HostKVGroupLayout group;
    group.group_id = domain_group_id(domain.handle, block_type);
    group.host_roles = host_it->second->get_block_type_tensors(block_type);
    group.layers.reserve(group_caches.size());
    for (size_t layer_slot = 0; layer_slot < group_caches.size();
         ++layer_slot) {
      HostKVLayerLayout layer;
      layer.absolute_layer_id = layer_ids_it->second[layer_slot];
      layer.group_layer_slot = static_cast<int64_t>(layer_slot);
      layer.device_roles =
          group_caches[layer_slot]->get_block_type_tensors(block_type);
      if (block_type == BlockType::LINEAR) {
        const auto conv_it = layer.device_roles.find(KVCacheTensorRole::CONV);
        const auto ssm_it = layer.device_roles.find(KVCacheTensorRole::SSM);
        if (conv_it != layer.device_roles.end() ||
            ssm_it != layer.device_roles.end()) {
          CHECK(conv_it != layer.device_roles.end() &&
                ssm_it != layer.device_roles.end())
              << "LINEAR transfer requires both Conv and SSM cache tensors.";
          const torch::Tensor& conv_cache = conv_it->second;
          const torch::Tensor& ssm_cache = ssm_it->second;
          // Prefill checkpoints keep the first SSM row of each logical slot.
          const int64_t checkpoint_stride =
              KVCacheShape::linear_ssm_checkpoint_stride(conv_cache.size(0),
                                                         ssm_cache.size(0));
          std::vector<int64_t> logical_ssm_shape = ssm_cache.sizes().vec();
          logical_ssm_shape[0] = checkpoint_stride;
          logical_ssm_shape.insert(logical_ssm_shape.begin(),
                                   conv_cache.size(0));
#if defined(USE_MUSA)
          constexpr int64_t kDeviceConvHistoryAxis = 2;
#else
          constexpr int64_t kDeviceConvHistoryAxis = 1;
#endif
          CHECK_GT(conv_cache.dim(), kDeviceConvHistoryAxis);
          const int64_t conv_history_rows =
              conv_cache.size(kDeviceConvHistoryAxis) - checkpoint_stride + 1;
          CHECK_GT(conv_history_rows, 0);
          conv_it->second = conv_cache.narrow(kDeviceConvHistoryAxis,
                                              /*start=*/0,
                                              /*length=*/conv_history_rows);
          ssm_it->second = ssm_cache.view(std::move(logical_ssm_shape))
                               .narrow(/*dim=*/1, /*start=*/0, /*length=*/1);
        }
      }
      for (auto& [role, tensor] : layer.device_roles) {
        if (role != KVCacheTensorRole::INDEX &&
            role != KVCacheTensorRole::INDEX_SCALE) {
          continue;
        }
        const int64_t logical_blocks =
            domain.kv_cache_shape.key_cache_shape().front();
        if (tensor.size(0) == logical_blocks) {
          continue;
        }
        CHECK(tensor.is_contiguous());
#if defined(USE_NPU)
        CHECK_EQ(at_npu::native::get_npu_format(tensor), ACL_FORMAT_ND)
            << "host indexer folding requires ND storage";
#endif
        tensor = tensor.view(
            fold_shape_for_host_transfer(tensor.sizes().vec(), logical_blocks));
      }
      group.layers.emplace_back(std::move(layer));
    }
    groups.emplace_back(std::move(group));
  }
  return HostKVLayout(static_cast<int64_t>(domain.device_kv_caches->size()),
                      std::move(groups),
                      device_);
}

HostKVRequest HierarchyKVTransfer::make_request(
    const std::vector<BlockTransferInfo>& block_transfer_info) const {
  const TransferType transfer_type = block_transfer_info.front().transfer_type;
  const bool is_load = transfer_type == TransferType::H2D;
  HostKVRequest request;
  request.target_mappings.reserve(block_transfer_info.size());
  request.draft_mappings.reserve(block_transfer_info.size());
  for (const BlockTransferInfo& info : block_transfer_info) {
    CHECK(info.transfer_type == transfer_type)
        << "Host KV batch contains mixed transfer types.";
    bool has_participating_domain = false;
    for (const CacheDomain& domain : cache_domains_) {
      if (domain.host_caches_by_type.find(info.block_type) ==
          domain.host_caches_by_type.end()) {
        continue;
      }
      has_participating_domain = true;
      std::vector<HostKVMapping>& mappings = domain.role == CacheRole::DRAFT
                                                 ? request.draft_mappings
                                                 : request.target_mappings;
      mappings.emplace_back(
          HostKVMapping{domain_group_id(domain.handle, info.block_type),
                        is_load ? info.src_block_id : info.dst_block_id,
                        is_load ? info.dst_block_id : info.src_block_id});
    }
    CHECK(has_participating_domain)
        << "No KV cache domain supports block type "
        << static_cast<int32_t>(info.block_type) << ".";
  }
  return request;
}

uint32_t HierarchyKVTransfer::transfer_kv_blocks(
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!block_transfer_info.empty());
  switch (block_transfer_info.front().transfer_type) {
    case TransferType::H2G: {
      CHECK(kv_cache_store_ != nullptr);
      const uint32_t count = kv_cache_store_->batch_put(block_transfer_info);
      VLOG(1) << "[Mooncake][OffloadPut] worker_rank="
              << options_.store_worker_id()
              << ", blocks=" << block_transfer_info.size()
              << ", success=" << count;
      return count;
    }
    case TransferType::D2H:
      return offload(block_transfer_info);
    case TransferType::H2D: {
      if (host_kv_transfer_ == nullptr) {
        LOG(ERROR) << "Host KV load requested without Host cache.";
        return 0;
      }
      HostKVRequest request = make_request(block_transfer_info);
      device_.set_device();
      HostKVLoadHandle handle = host_kv_transfer_->prepare_load(request);
      CHECK(handle.synchronizer != nullptr)
          << "Missing Host restore synchronizer at batch_id=" << batch_id;
      if (batch_id == 0) {
        CHECK(host_kv_transfer_->load(request, handle) &&
              handle.synchronizer->synchronize_all())
            << "Standalone Host KV restore failed";
        VLOG(1) << "[HostKV][StandaloneRestoreComplete] mappings="
                << block_transfer_info.size();
        return static_cast<uint32_t>(block_transfer_info.size());
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto [it, inserted] =
            load_synchronizers_.try_emplace(batch_id, handle.synchronizer);
        if (!inserted) {
          LOG(ERROR) << "Host KV load handle collision at batch_id=" << batch_id
                     << "; replacing the unconsumed handle.";
          it->second->abort();
          it->second = handle.synchronizer;
        }
        load_completion_synchronizers_.insert_or_assign(batch_id,
                                                        handle.synchronizer);
      }
      load_threadpool_->schedule([this,
                                  batch_id,
                                  request = std::move(request),
                                  handle = std::move(handle)] {
        const bool submitted = host_kv_transfer_->load(request, handle);
        VLOG(1) << "[HostKV][ReloadSubmit] batch_id=" << batch_id
                << ", target_mappings=" << request.target_mappings.size()
                << ", draft_mappings=" << request.draft_mappings.size()
                << ", events=" << handle.synchronizer->size()
                << ", success=" << submitted;
      });
      return static_cast<uint32_t>(block_transfer_info.size());
    }
    default:
      LOG(ERROR) << "Unsupported transfer type: "
                 << static_cast<uint32_t>(
                        block_transfer_info.front().transfer_type);
      return 0;
  }
}

bool HierarchyKVTransfer::wait_for_load(uint64_t batch_id) {
  std::shared_ptr<LayerSynchronizer> synchronizer;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = load_completion_synchronizers_.find(batch_id);
    if (it == load_completion_synchronizers_.end()) {
      return false;
    }
    synchronizer = std::move(it->second);
    load_completion_synchronizers_.erase(it);
  }

  device_.set_device();
  CHECK(synchronizer->synchronize_all())
      << "Host KV restore completion failed for batch_id=" << batch_id
      << "; in-flight copy blocks cannot be released.";
  return true;
}

uint32_t HierarchyKVTransfer::transfer_kv_blocks(
    uint64_t /*batch_id*/,
    Slice<BlockTransferInfo>& block_transfer_info) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!block_transfer_info.empty());
  CHECK(kv_cache_store_ != nullptr);
  if (block_transfer_info[0].transfer_type == TransferType::G2H) {
    return kv_cache_store_->batch_get(block_transfer_info);
  }
  LOG(ERROR) << "Unsupported slice transfer type: "
             << static_cast<uint32_t>(block_transfer_info[0].transfer_type);
  return 0;
}

StoreKeyHits HierarchyKVTransfer::prefetch_kv_blocks(
    Slice<BlockTransferInfo>& block_transfer_info) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!block_transfer_info.empty());
  if (!options_.enable_kvcache_store() || kv_cache_store_ == nullptr ||
      block_transfer_info[0].transfer_type != TransferType::G2H) {
    LOG(ERROR) << "Unsupported prefetch transfer type: "
               << static_cast<uint32_t>(block_transfer_info[0].transfer_type);
    return folly::makeUnexpected(
        std::string("Unsupported Store prefetch transfer"));
  }
  auto hits = kv_cache_store_->batch_get_with_status(block_transfer_info);
  if (!hits.hasValue()) {
    return hits;
  }
  const size_t hit_count =
      std::count(hits->begin(), hits->end(), static_cast<uint8_t>(1));
  VLOG(1) << "[Mooncake][PrefetchGet] worker_rank="
          << options_.store_worker_id()
          << ", kv_split_size=" << options_.kv_split_size()
          << ", kv_split_rank=" << options_.kv_split_rank() << ", type="
          << static_cast<int32_t>(block_transfer_info[0].block_type)
          << ", blocks=" << hits->size() << ", hits=" << hit_count;
  return hits;
}

uint32_t HierarchyKVTransfer::offload(
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  if (host_kv_transfer_ == nullptr) {
    return static_cast<uint32_t>(block_transfer_info.size());
  }
  HostKVRequest request = make_request(block_transfer_info);
  device_.set_device();
  if (!host_kv_transfer_->offload(request)) {
    LOG(ERROR) << "Offload to Host cache failed.";
    return 0;
  }
  VLOG(1) << "[HostKV][OffloadComplete] blocks=" << block_transfer_info.size()
          << ", target_mappings=" << request.target_mappings.size()
          << ", draft_mappings=" << request.draft_mappings.size();
  return static_cast<uint32_t>(block_transfer_info.size());
}

#if defined(USE_NPU)
std::shared_ptr<FabricPrefillWriteback>
HierarchyKVTransfer::start_prefill_writeback(CacheRole role,
                                             ModelParamsView& params,
                                             const Stream& producer) {
  const auto domain = std::find_if(
      cache_domains_.begin(),
      cache_domains_.end(),
      [role](const CacheDomain& cached) { return cached.role == role; });
  CHECK(domain != cache_domains_.end());
  HostKVRequest request;
  auto& mappings = request.target_mappings;
  mappings.reserve(params.meta.host_writeback.size());
  for (const auto& block : params.meta.host_writeback) {
    if (domain->host_caches_by_type.contains(block.type)) {
      mappings.emplace_back(
          HostKVMapping{domain_group_id(domain->handle, block.type),
                        block.host_block,
                        block.device_block,
                        block.type == BlockType::LINEAR});
    }
  }
  if (mappings.empty()) {
    return nullptr;
  }
  return host_kv_transfer_->start_prefill_writeback(
      request, producer, params.parallel.layer_synchronizer);
}

void HierarchyKVTransfer::record_writeback_completion(uint64_t batch_id) {
  auto event = host_kv_transfer_->record_writeback_completion();
  {
    std::lock_guard lock(mutex_);
    CHECK(writeback_events_.emplace(batch_id, std::move(event)).second)
        << "Duplicate Host KV writeback completion for batch_id=" << batch_id;
  }
  writeback_recorded_.notify_all();
}
#endif

bool HierarchyKVTransfer::wait_for_writeback(uint64_t batch_id) {
  std::shared_ptr<StreamEvent> event;
  {
    std::unique_lock lock(mutex_);
    // The DP driver's result can precede another worker's final submission.
    writeback_recorded_.wait(
        lock, [&] { return writeback_events_.contains(batch_id); });
    event = std::move(writeback_events_.extract(batch_id).mapped());
  }
  device_.set_device();
  CHECK(event->synchronize())
      << "Fabric D2H completion failed for batch_id=" << batch_id;
  VLOG(1) << "[HostKV][PrefillWritebackComplete] batch_id=" << batch_id;
  return true;
}

void HierarchyKVTransfer::bind_load_synchronizer(ModelParamsView& params,
                                                 CacheRole role) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  auto& synchronizer = params.parallel.layer_wise_load_synchronizer;
  if (!synchronizer || params.meta.requires_host_restore) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = load_synchronizers_.find(params.meta.batch_id);
    if (it == load_synchronizers_.end()) {
      CHECK(!params.meta.requires_host_restore)
          << "Missing Host restore handle at batch_id=" << params.meta.batch_id;
      return;
    }
    synchronizer = std::move(it->second);
    load_synchronizers_.erase(it);
    params.parallel.layers_per_event = host_kv_transfer_->layers_per_event();
    params.meta.requires_host_restore = false;
  }
  if (role != CacheRole::DRAFT ||
      dynamic_cast<const LoadEventSynchronizer*>(synchronizer.get())) {
    return;
  }
  const uint32_t event_index = host_kv_transfer_->load_event_count();
  if (synchronizer->size() == event_index) {
    synchronizer.reset();
    return;
  }
  synchronizer = std::make_shared<LoadEventSynchronizer>(
      std::move(synchronizer), event_index);
  params.parallel.layers_per_event = std::numeric_limits<uint32_t>::max();
}

}  // namespace xllm
