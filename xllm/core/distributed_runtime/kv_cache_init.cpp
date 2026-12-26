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

#include "core/distributed_runtime/kv_cache_init.h"

#include <glog/logging.h>

#include <string>
#include <utility>

#include "core/common/prefill_policy.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/manager/kv_cache_manager_factory.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/kv_cache/transfer/kv_store_backend.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/util/pretty_print.h"

namespace xllm {
namespace {

void log_kv_cache_capacity(const KVCacheCapacity& kv_cache_cap,
                           const runtime::Options& runtime_options) {
  LOG(INFO) << "kv cache capacity: "
            << readable_size(kv_cache_cap.cache_size_in_bytes())
            << ", blocks: " << kv_cache_cap.n_blocks()
            << ", slot_size: " << kv_cache_cap.slot_size()
            << ", index_slot_size: " << kv_cache_cap.index_slot_size()
            << ", indexer_layers: " << kv_cache_cap.num_indexer_layers()
            << ", scale_slot_size: " << kv_cache_cap.scale_slot_size()
            << ", linear_slot_size: " << kv_cache_cap.linear_slot_size()
            << ", linear_blocks: " << kv_cache_cap.num_linear_state_blocks()
            << ", gdn_state_bytes: "
            << readable_size(kv_cache_cap.num_linear_attention_layers() *
                             kv_cache_cap.linear_slot_size())
            << ", kpool_state_bytes: "
            << readable_size(kv_cache_cap.num_indexer_layers() *
                             kv_cache_cap.kpool_tail_slot_size())
            << ", max_linear_state_cache_slots: "
            << runtime_options.max_linear_state_cache_slots()
            << ", reserved_state_bytes: "
            << readable_size(kv_cache_cap.linear_cache_size_in_bytes())
            << ", n_layers: " << kv_cache_cap.n_layers()
            << ", kv_cache_dtype: " << runtime_options.kv_cache_dtype();
}

KVCacheManagerFactoryResult create_kv_cache_manager(
    const KVCachePlan& plan,
    const ModelArgs& model_args,
    const runtime::Options& runtime_options,
    bool shares_fabric_host_storage,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  const auto& kv_cache_cap = plan.capacity;
  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  const double host_blocks_factor = runtime_options.host_blocks_factor();
  const std::string& model_type = model_args.model_type();
  const InstanceRole instance_role = runtime_options.instance_role();

  HostCacheValidationOptions host_cache_validation_options{
      .host_blocks_factor = host_blocks_factor,
      .supports_host_kv_offload = Platform::supports_host_kv_offload(),
      .enable_prefix_cache = runtime_options.enable_prefix_cache(),
      .enable_disagg_pd = runtime_options.enable_disagg_pd(),
      .enable_kvcache_store = runtime_options.enable_kvcache_store(),
      .instance_role = instance_role,
      .supports_grouped_cache_offload =
          is_deepseek_v4_family(model_type) && model_type != "deepseek_v41",
      .kv_cache_dtype = runtime_options.kv_cache_dtype(),
      .model_type = model_type,
  };
  const int32_t max_tokens_per_batch = runtime_options.max_tokens_per_batch();
  const bool is_draft_engine = runtime_options.is_draft_engine();
  const int32_t num_speculative_tokens =
      runtime_options.num_speculative_tokens();
  KVCacheManagerOptions options;
  options
      .kv_events_config(is_draft_engine ? std::string()
                                        : kv_cache_config.kv_events_config())
      .num_lookahead_tokens(SpeculativeConfig::num_lookahead_tokens(
          num_speculative_tokens,
          runtime_options.speculative_algorithm(),
          is_draft_engine))
      .enable_prefix_cache(runtime_options.enable_prefix_cache())
      .enable_disagg_pd(runtime_options.enable_disagg_pd())
      .enable_kvcache_store(runtime_options.enable_kvcache_store())
      .max_tokens_per_batch(max_tokens_per_batch)
      .model_id(runtime_options.model_id())
      .max_seqs_per_batch(runtime_options.max_seqs_per_batch())
      .num_speculative_tokens(num_speculative_tokens)
      .instance_is_decode(instance_role == InstanceRole::DECODE);
  const auto* vmm_layout = plan.vmm_layout ? &*plan.vmm_layout : nullptr;
  if (is_draft_engine && runtime_options.backend() == "llm" &&
      SpeculativeConfig::is_mtp_algorithm(
          runtime_options.speculative_algorithm())) {
    options.enable_prefix_cache() = false;
    vmm_layout = nullptr;
  } else if (host_blocks_factor > 1.0) {
    options.host_num_blocks_by_type(
        build_host_cache_block_counts(kv_cache_cap, host_blocks_factor));
    options.enable_host_offload() = true;
    options.layerwise_host_offload(
        runtime_options.enable_fabric_host_kv() &&
        runtime_options.enable_fabric_prefill_offload() &&
        (num_speculative_tokens == 0 ||
         SpeculativeConfig::is_mtp_algorithm(
             runtime_options.speculative_algorithm())));
    options.share_fabric_host_storage(shares_fabric_host_storage);
  }

  const PrefillPolicy prefill_policy(
      max_tokens_per_batch,
      runtime_options.max_tokens_per_chunk_for_prefill(),
      runtime_options.enable_chunked_prefill(),
      runtime_options.enable_dp_fair_token_budget());
  return KVCacheManagerFactory::create(kv_cache_cap,
                                       model_args,
                                       std::move(options),
                                       prefill_policy,
                                       std::move(transfer_coordinator),
                                       runtime_options.dp_size(),
                                       std::move(host_cache_validation_options),
                                       vmm_layout);
}

}  // namespace

std::unique_ptr<KVCacheManager> initialize_kv_cache(
    const ModelArgs& model_args,
    const runtime::Options& runtime_options,
    torch::ScalarType dtype,
    int64_t reserved_memory_bytes,
    const DistributedWorkerManager& workers,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
    const KVCapacityPlanner* draft_planner) {
  const KVCapacityPlanner planner(
      model_args, runtime_options, dtype, workers, reserved_memory_bytes);
  const KVCachePlan plan = planner.plan(draft_planner);
  CHECK_GT(plan.capacity.n_blocks(), 0) << "no memory for kv cache";
  log_kv_cache_capacity(plan.capacity, runtime_options);
  auto factory_result =
      create_kv_cache_manager(plan,
                              model_args,
                              runtime_options,
                              workers.shares_fabric_host_storage(),
                              std::move(transfer_coordinator));
  factory_result.shape.print_shapes();
  const KVCacheAllocation allocation =
      plan.bind(std::move(factory_result.shape));
  if (!workers.allocate_kv_cache(allocation, runtime_options.instance_role())) {
    return nullptr;
  }
  return std::move(factory_result.manager);
}

void connect_global_kv_store(KVCacheManager& manager,
                             const runtime::Options& options,
                             const DistributedWorkerManager& workers) {
  auto layouts = workers.get_store_key_layouts(options.dp_size());
  KVStoreConnectionConfig config;
  config.localhost_name = make_store_local_hostname(
      options.store_local_hostname(), workers.num_workers());
  config.metadata_server = options.store_metadata_server();
  config.backend = options.store_backend();
  config.protocol = options.store_protocol();
  if (config.protocol == "rdma") {
    config.rdma_devices = options.store_rdma_devices();
  }
  config.timeout_ms = options.prefetch_timeout();
  config.max_inflight_lookups = options.max_inflight_lookups();
  config.master_server_address = options.store_master_server_address();
  manager.configure_store(
      {KVStoreBackend::create_metadata(config, std::move(layouts)),
       options.prefetch_timeout()});
}

}  // namespace xllm
