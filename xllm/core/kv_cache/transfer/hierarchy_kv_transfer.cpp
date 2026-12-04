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
#include <array>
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
#include "core/util/tensor_helper.h"

#if defined(USE_NPU)
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include "core/kv_cache/transfer/host_transfer/fabric_transfer.h"
#endif

namespace xllm {
namespace {

constexpr int32_t kBlockTypeCount = cache_group_id(/*type=*/BlockType::C2) + 1;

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
    : options_([&options] {
        CHECK(!options.enable_kvcache_store() ||
              options.host_blocks_factor() > 1.0)
            << "Mooncake Store requires Host cache capacity.";
#if !defined(USE_NPU)
        CHECK(!(options.host_blocks_factor() > 1.0 &&
                options.enable_fabric_host_kv()))
            << "Fabric Host KV requires NPU.";
#endif
        return options;
      }()),
      device_(device) {
  device_.set_device();
  device_.init_device_context();
  load_threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/2,
      /*init_func=*/[this]() mutable { device_.set_device(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"HierarchyKVTransfer.load");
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
  CHECK(producer_stream_ == nullptr ||
        producer_stream_ == registration.producer_stream)
      << "All KV cache domains must share one producer stream.";
  const auto duplicate_role =
      std::find_if(cache_domains_.begin(),
                   cache_domains_.end(),
                   [&registration](const CacheDomain& domain) {
                     return domain.role == registration.role;
                   });
  CHECK(duplicate_role == cache_domains_.end())
      << "Cache role is already registered.";
  CacheDomain domain;
  domain.role = registration.role;
  domain.enable_mla = registration.enable_mla;
  domain.device_kv_caches = registration.device_kv_caches;
  domain.kv_cache_shape = std::move(registration.kv_cache_shape);
  domain.create_options = std::move(registration.create_options);
  domain.store_key_component = std::move(registration.store_key_component);
  if (domain.store_key_component.empty()) {
    domain.store_key_component =
        domain.role == CacheRole::TARGET ? "main" : "draft";
  }
  cache_domains_.emplace_back(std::move(domain));
  producer_stream_ = registration.producer_stream;
}

void HierarchyKVTransfer::finalize_registration() {
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  if (registration_finalized_) {
    return;
  }
  CHECK(!cache_domains_.empty()) << "No KV cache domain is registered.";

  if (options_.host_blocks_factor() > 1.0) {
    HostKVTransferConfig config;
    config.layer_copy_batches = options_.layers_wise_copy_batchs();
    std::shared_ptr<KVTensorAllocator> host_allocator;
#if defined(USE_NPU)
    if (options_.enable_fabric_host_kv()) {
      config.fabric_allocator =
          std::make_shared<FabricHostAllocator>(device_.index());
      host_allocator = config.fabric_allocator;
    }
#endif
    int64_t max_layer_count = 0;
    std::vector<HostKVGroupLayout> combined_groups;
    for (CacheDomain& domain : cache_domains_) {
      append_host_groups(domain, host_allocator, combined_groups);
      max_layer_count = std::max<int64_t>(
          max_layer_count,
          static_cast<int64_t>(domain.device_kv_caches->size()));
    }

    host_kv_transfer_ = create_host_kv_transfer(
        HostKVLayout(max_layer_count, std::move(combined_groups), device_),
        device_,
        *producer_stream_,
        config);
  }

  if (options_.enable_kvcache_store()) {
    HostCacheStoreIndex store_index;
    for (CacheDomain& domain : cache_domains_) {
      for (auto& [block_type, host_cache] : domain.host_caches_by_type) {
        store_index[block_type].emplace_back(
            HostCacheStoreEntry{domain.store_key_component,
                                host_cache.get(),
                                domain.enable_mla,
                                domain.role == CacheRole::TARGET});
      }
    }
    KVCacheStoreInitConfig store_config;
    const std::string store_local_hostname = make_store_local_hostname(
        options_.store_local_hostname(), options_.store_worker_id());
    store_config.localhost_name = store_local_hostname;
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
    domain.host_caches_by_type.clear();
  }
  std::lock_guard<std::mutex> lock(mutex_);
  load_synchronizers_.clear();
  load_completion_synchronizers_.clear();
}

int32_t HierarchyKVTransfer::domain_group_id(CacheRole role,
                                             BlockType block_type) {
  return static_cast<int32_t>(role) * kBlockTypeCount +
         cache_group_id(block_type);
}

void HierarchyKVTransfer::append_host_groups(
    CacheDomain& domain,
    const std::shared_ptr<KVTensorAllocator>& host_allocator,
    std::vector<HostKVGroupLayout>& groups) const {
  constexpr std::array block_types = {BlockType::KV,
                                      BlockType::LINEAR,
                                      BlockType::SWA,
                                      BlockType::C4,
                                      BlockType::C128};
  std::map<BlockType, std::vector<HostKVLayerLayout>> layers_by_type;
  int64_t layer_id = 0;
  for (const KVCache& cache : *domain.device_kv_caches) {
    for (BlockType type : block_types) {
      auto roles = cache.get_block_type_tensors(type);
      if (!roles.empty()) {
        auto& layers = layers_by_type[type];
        layers.push_back(
            {layer_id, static_cast<int64_t>(layers.size()), std::move(roles)});
      }
    }
    ++layer_id;
  }
  CHECK(!layers_by_type.empty()) << "Device cache groups must not be empty.";

  KVCacheCreateOptions host_options = domain.create_options;
  host_options.device(torch::Device(/*type=*/torch::kCPU))
      .enable_vmm_kvcache(/*value=*/false)
      .tensor_allocator(host_allocator)
      .host_blocks_factor(options_.host_blocks_factor());
#if defined(USE_NPU)
  host_options.enable_kv_cache_huge_page_allocator(/*value=*/false);
#endif
  for (auto& [block_type, layers] : layers_by_type) {
    for (HostKVLayerLayout& layer : layers) {
      if (block_type == BlockType::LINEAR) {
        const auto conv_it = layer.device_roles.find(KVCacheTensorRole::CONV);
        const auto ssm_it = layer.device_roles.find(KVCacheTensorRole::SSM);
        const auto roles_end = layer.device_roles.end();
        const bool has_conv = conv_it != roles_end;
        CHECK_EQ(has_conv, ssm_it != roles_end)
            << "LINEAR transfer requires both Conv and SSM cache tensors.";
        if (has_conv) {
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
    }
    auto host_cache =
        std::make_unique<KVCache>(domain.kv_cache_shape,
                                  host_options,
                                  block_type,
                                  static_cast<int64_t>(layers.size()));
    groups.push_back(
        {.group_id = domain_group_id(domain.role, block_type),
         .host_roles = host_cache->get_block_type_tensors(block_type),
         .layers = std::move(layers)});
    domain.host_caches_by_type.insert_or_assign(block_type,
                                                std::move(host_cache));
  }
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
      if (!domain.host_caches_by_type.contains(info.block_type)) {
        continue;
      }
      has_participating_domain = true;
      std::vector<HostKVMapping>& mappings = domain.role == CacheRole::DRAFT
                                                 ? request.draft_mappings
                                                 : request.target_mappings;
      mappings.emplace_back(
          HostKVMapping{domain_group_id(domain.role, info.block_type),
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
    case TransferType::D2H2G:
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

std::vector<uint8_t> HierarchyKVTransfer::prefetch_kv_blocks(
    Slice<BlockTransferInfo>& block_transfer_info) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!block_transfer_info.empty());
  if (kv_cache_store_ == nullptr ||
      block_transfer_info.front().transfer_type != TransferType::G2H) {
    LOG(ERROR) << "Unsupported prefetch transfer type: "
               << static_cast<uint32_t>(
                      block_transfer_info.front().transfer_type);
    return std::vector<uint8_t>(block_transfer_info.size(), /*value=*/0);
  }
  std::vector<uint8_t> hits =
      kv_cache_store_->batch_get_with_status(block_transfer_info);
  VLOG(1) << "[Mooncake][PrefetchGet] worker_rank="
          << options_.store_worker_id()
          << ", kv_split_size=" << options_.kv_split_size()
          << ", kv_split_rank=" << options_.kv_split_rank() << ", type="
          << static_cast<int32_t>(block_transfer_info.front().block_type)
          << ", blocks=" << hits.size()
          << ", hits=" << std::count(hits.begin(), hits.end(), /*value=*/1);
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
  if (kv_cache_store_ != nullptr) {
    const uint32_t put_count = kv_cache_store_->batch_put(block_transfer_info);
    if (put_count != block_transfer_info.size()) {
      LOG(WARNING) << "Mooncake BatchPut partially failed: " << put_count << "/"
                   << block_transfer_info.size();
    }
    VLOG(1) << "[Mooncake][OffloadPut] worker_rank="
            << options_.store_worker_id() << ", tp_rank=" << options_.tp_rank()
            << ", tp_size=" << options_.tp_size()
            << ", kv_split_size=" << options_.kv_split_size()
            << ", kv_split_rank=" << options_.kv_split_rank()
            << ", blocks=" << block_transfer_info.size()
            << ", success=" << put_count;
  }
  return static_cast<uint32_t>(block_transfer_info.size());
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
