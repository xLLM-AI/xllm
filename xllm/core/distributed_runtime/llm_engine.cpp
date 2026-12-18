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

#include "core/distributed_runtime/llm_engine.h"

#include <absl/strings/str_format.h>
#include <absl/time/clock.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <boost/algorithm/string.hpp>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "common/metrics.h"
#include "core/common/global_flags.h"
#include "core/common/prefill_policy.h"
#include "core/common/types.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/distributed_runtime/worker_step_dispatch.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/parallel_state/parallel_topology.h"
#include "core/framework/speculative/draft_config.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/manager/kv_cache_manager_factory.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/platform/platform.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "framework/model/model_args.h"
#include "runtime/decode_graph_bucket.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/worker.h"
#include "server/xllm_server_registry.h"
#include "util/pretty_print.h"
#include "util/utils.h"

namespace xllm {

LLMEngine::LLMEngine(const runtime::Options& options) : options_(options) {
  options_.validate_startup();
  distributed_worker_manager_ =
      std::make_shared<DistributedWorkerManager>(options_);

  dp_size_ = options_.dp_size();
  const uint32_t cp_size = options_.cp_size();
  forward_input_factory_ =
      std::make_unique<ForwardInputFactory>(ForwardInputFactoryOptions{
          .dp_size = dp_size_,
          .cp_size = cp_size,
          .input_options = {.kv_split_size = options_.kv_split_size(),
                            .build_execution_batch =
                                ModelConfig::is_python_model_impl(
                                    options_.model_impl()),
                            .enable_json_object_output =
                                options_.enable_json_object_output(),
                            .build_eplb_decode_token_mask =
                                options_.eplb_worker_config().enabled},
          .max_tokens_per_batch =
              static_cast<int64_t>(options_.max_tokens_per_batch()),
          .enable_graph = options_.enable_graph(),

          .enable_shared_kv_cache_deltas =
              KVCacheConfig::get_instance().enable_shared_kv_cache(),
      });
  dp_local_size_ = parallel_state::get_workers_per_dp_rank(
      distributed_worker_manager_->get_worker_clients().size(), dp_size_);
  // MLU and NPU model-side CP both use orthogonal CP x attention-TP, so the
  // DP-local TP width is divided by CP.
  dp_local_tp_size_ = dp_local_size_ / cp_size;

  distributed_worker_manager_->warmup_process_group();
}

LLMEngine::~LLMEngine() = default;

bool LLMEngine::init(MasterStatus master_status) {
  return init(master_status, /*prepare_model=*/{});
}

bool LLMEngine::init(
    MasterStatus master_status,
    const ModelInitCallback& prepare_model,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  if (!init_model(master_status, prepare_model)) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }

  eplb_controller_ = EplbController::create(
      args_,
      static_cast<int32_t>(
          distributed_worker_manager_->get_worker_clients().size()),
      options_.ep_size(),
      options_.eplb_controller_config());
  forward_input_factory_->set_eplb_controller(eplb_controller_.get());

  if (!allocate_kv_cache(plan_kv_cache(), std::move(transfer_coordinator))) {
    LOG(ERROR) << "Failed to initialize kv cache";
    return false;
  } else {
    LOG(INFO) << "Successfully initialized kv cache";
  }

  return true;
}

bool LLMEngine::init_model(MasterStatus master_status,
                           const ModelInitCallback& prepare_model) {
  const std::string& model_path = options_.model_path();
  ModelArgsAdapter adapt_args;
  if (options_.is_draft_engine()) {
    adapt_args = build_draft_model_args_adapter(
        options_.speculative_algorithm(), options_.model_impl());
  } else if (options_.num_speculative_tokens() > 0) {
    adapt_args = build_target_model_args_adapter(
        options_.speculative_algorithm(), options_.draft_model_path());
  }
  auto model_loader = ModelLoader::create(
      model_path, options_.backend(), std::move(adapt_args));
  LOG(INFO) << "Initializing model from: " << model_path;

  args_ = model_loader->model_args();
  if (options_.is_draft_engine()) {
    options_.validate(args_.model_type());
  }

  // A draft engine is fed token ids and detokenized by the target, so it
  // shares the target vocabulary and loads no tokenizer of its own.
  if (!options_.is_draft_engine()) {
    tokenizer_ = model_loader->tokenizer();
    CHECK(tokenizer_ != nullptr);
    tokenizer_args_ = model_loader->tokenizer_args();
  }

  dtype_ = util::parse_dtype(args_.dtype(), options_.devices()[0]);
  LOG(INFO) << "Block info, block_size: " << options_.block_size()
            << ", n_layers: " << args_.n_layers() << ", dtype: " << dtype_
            << ", kv_cache_dtype: " << options_.kv_cache_dtype();

  if (tokenizer_ != nullptr) {
    const int64_t tokenizer_vocab_size = tokenizer_->vocab_size();
    int64_t model_vocab_size = args_.vocab_size();
    if (tokenizer_vocab_size != model_vocab_size) {
      // use tokenizer vocab size if model vocab size is not set
      if (model_vocab_size <= 0) {
        LOG(WARNING) << "Model vocab size is not set, using tokenizer vocab "
                        "size: "
                     << tokenizer_vocab_size;
        args_.vocab_size(tokenizer_vocab_size);
      } else if (tokenizer_vocab_size > model_vocab_size) {
        LOG(WARNING) << "Unsafe vocab mismatch: tokenizer: "
                     << tokenizer_vocab_size << ", model: " << model_vocab_size;
      } else {
        LOG(INFO) << "Tokenizer/model vocab differ: tokenizer="
                  << tokenizer_vocab_size << ", model=" << model_vocab_size;
      }
    }
  }

  if (!options_.is_draft_engine() && options_.num_speculative_tokens() > 0 &&
      SpeculativeConfig::is_block_diffusion_algorithm(
          options_.speculative_algorithm())) {
    apply_block_diffusion_target_config(args_,
                                        options_.draft_model_path().value());
  }

  LOG(INFO) << "Initializing model with " << args_;
  LOG(INFO) << "Initializing model with quant args: "
            << model_loader->quant_args();
  LOG(INFO) << "Initializing model with tokenizer args: " << tokenizer_args_;
  LOG(INFO) << "Initializing model with random seed: "
            << options_.random_seed();

  if (prepare_model && !prepare_model(*model_loader,
                                      args_.n_layers(),
                                      static_cast<int32_t>(dp_size_),
                                      static_cast<int32_t>(dp_local_tp_size_),
                                      master_status)) {
    return false;
  }

  if (LoadConfig::get_instance().enable_vmm_weights() &&
      !KVCacheConfig::get_instance().enable_vmm_kvcache() &&
      master_status != MasterStatus::WAKEUP) {
    // Sleeping weights have no device allocation yet. Keep ordinary KV
    // tensors from consuming the page budget needed by the first wakeup.
    const size_t weight_pages =
        DistributedVmmCoordinator::get_instance().get_weight_page_count(
            options_.model_id());
    initial_weight_reservation_bytes_ =
        weight_pages *
        KVCacheConfig::get_instance().phy_page_granularity_size();
  }

  return distributed_worker_manager_->init_model(
      model_path, options_.random_seed(), master_status);
}

KVCachePlan LLMEngine::plan_kv_cache(const KVCacheCapacity* draft) {
  return KVCapacityPlanner(args_,
                           options_,
                           dtype_,
                           dp_local_tp_size_,
                           distributed_worker_manager_->get_worker_clients(),
                           initial_weight_reservation_bytes_)
      .plan(draft);
}

bool LLMEngine::allocate_kv_cache(
    const KVCachePlan& plan,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  const auto& kv_cache_cap = plan.capacity;
  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();

  const bool enable_state_cache = has_linear_attention_layers(args_) ||
                                  kv_cache_cap.kpool_tail_slot_size() > 0;

  LOG(INFO) << "kv cache capacity: "
            << readable_size(kv_cache_cap.cache_size_in_bytes())
            << ", blocks: " << kv_cache_cap.n_blocks()
            << ", slot_size: " << kv_cache_cap.slot_size()
            << ", index_slot_size: " << kv_cache_cap.index_slot_size()
            << ", indexer_layers: " << kv_cache_cap.num_indexer_layers()
            << ", scale_slot_size: " << kv_cache_cap.scale_slot_size()
            << ", linear_slot_size: " << kv_cache_cap.linear_slot_size()
            << ", linear_blocks: " << kv_cache_cap.num_linear_state_blocks()
            << ", state_slots: "
            << (enable_state_cache ? kv_cache_cap.num_linear_state_blocks() : 0)
            << ", gdn_state_bytes: "
            << readable_size(kv_cache_cap.num_linear_attention_layers() *
                             kv_cache_cap.linear_slot_size())
            << ", kpool_state_bytes: "
            << readable_size(kv_cache_cap.num_indexer_layers() *
                             kv_cache_cap.kpool_tail_slot_size())
            << ", max_linear_state_cache_slots: "
            << options_.max_linear_state_cache_slots()
            << ", reserved_state_bytes: "
            << readable_size(kv_cache_cap.linear_cache_size_in_bytes())
            << ", n_layers: " << kv_cache_cap.n_layers()
            << ", kv_cache_dtype: " << options_.kv_cache_dtype();

  CHECK_GT(kv_cache_cap.n_blocks(), 0) << "no memory for kv cache";
  const int32_t block_size = static_cast<int32_t>(kv_cache_cap.block_size());
  const double host_blocks_factor = options_.host_blocks_factor();
  const std::string& model_type = args_.model_type();
  const InstanceRole instance_role = options_.instance_role();

  // Validate host offload before constructing block managers or asking workers
  // to allocate potentially large pinned host tensors. The factory fills the
  // shape-dependent validation fields.
  HostCacheValidationOptions host_cache_validation_options{
      .host_blocks_factor = host_blocks_factor,
      .device_block_count = kv_cache_cap.n_blocks(),
      .supports_host_kv_offload = Platform::supports_host_kv_offload(),
      .enable_prefix_cache = options_.enable_prefix_cache(),
      .enable_disagg_pd = options_.enable_disagg_pd(),
      .enable_kvcache_store = options_.enable_kvcache_store(),
      .instance_role = instance_role,
      .supports_grouped_cache_offload =
          is_deepseek_v4_family(model_type) && model_type != "deepseek_v41",
      .kv_cache_dtype = options_.kv_cache_dtype(),
      .indexer_cache_dtype = options_.indexer_cache_dtype(),
      .model_type = model_type,
  };
  // initialize block manager
  // Logical block_size *= kv_split_size.
  const int32_t kv_split_size_eff = kv_cache_cap.kv_split_size();
  const int32_t max_tokens_per_batch = options_.max_tokens_per_batch();
  const bool is_draft_engine = options_.is_draft_engine();
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  KVCacheManagerOptions options;
  options.num_blocks(kv_cache_cap.n_blocks())
      .kv_events_config(is_draft_engine ? std::string()
                                        : kv_cache_config.kv_events_config())
      .num_lookahead_tokens(SpeculativeConfig::num_lookahead_tokens(
          num_speculative_tokens,
          options_.speculative_algorithm(),
          is_draft_engine))
      .block_size(kv_split_size_eff > 1 ? block_size * kv_split_size_eff
                                        : block_size)
      .enable_linear_state(enable_state_cache)
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_kvcache_store(options_.enable_kvcache_store())
      .enable_vmm_kvcache(kv_cache_config.enable_vmm_kvcache())
      .max_tokens_per_batch(max_tokens_per_batch)
      .model_id(options_.model_id())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .num_speculative_tokens(num_speculative_tokens)
      // DECODE-side prefix cache participation is per-leaf and gated by the
      // predicate in composite_block_manager.cpp. P and MIX are treated
      // identically (both admit prefix cache on every leaf).
      .instance_is_decode(instance_role == InstanceRole::DECODE);
  if (enable_state_cache) {
    // The unified state slot pool spans all physical slots [0, N); it can
    // contain GDN state and KPool tail state.
    options.linear_state_num_slots(
        static_cast<int32_t>(kv_cache_cap.num_linear_state_blocks()));
  }
  if (!is_draft_engine && args_.enable_swa_bounded_replay()) {
    CHECK_GT(kv_cache_cap.c1_count(), 0);
    CHECK_GT(kv_cache_cap.c2_count(), 0);
    options.enable_swa_bounded_replay(true);
  }

  if (is_draft_engine &&
      SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm())) {
    // The speculative scheduler owns only the target engine BlockManager.
    // Keep the draft engine's placeholder manager non-caching so a Draft
    // model with only SWA tensors does not pretend to own logical prefixes.
    options.enable_prefix_cache(false).enable_vmm_kvcache(false);
  } else if (host_blocks_factor > 1.0) {
    options.host_num_blocks_by_type(
        build_host_cache_block_counts(kv_cache_cap, host_blocks_factor));
    options.enable_host_offload(true);
    options.layerwise_host_offload(
        options_.enable_fabric_host_kv() &&
        options_.enable_fabric_prefill_offload() &&
        (num_speculative_tokens == 0 || SpeculativeConfig::is_mtp_algorithm(
                                            options_.speculative_algorithm())));
    options.share_fabric_host_storage(
        distributed_worker_manager_->shares_fabric_host_storage());
  }

  const PrefillPolicy prefill_policy(
      max_tokens_per_batch,
      options_.max_tokens_per_chunk_for_prefill(),
      options_.enable_chunked_prefill(),
      options_.enable_dp_fair_token_budget());
  auto factory_result = KVCacheManagerFactory::create(
      kv_cache_cap,
      args_,
      dp_local_tp_size_,
      dtype_,
      std::move(options),
      prefill_policy,
      std::move(transfer_coordinator),
      dp_size_,
      std::move(host_cache_validation_options),
      plan.vmm_layout ? &*plan.vmm_layout : nullptr);
  factory_result.shape.print_shapes();
  kv_cache_manager_ = std::move(factory_result.manager);
  if (!distributed_worker_manager_->allocate_kv_cache(factory_result.shape,
                                                      instance_role)) {
    return false;
  }
  forward_input_factory_->reset_shared_kv_mapping_tracker();
  // VirtualMemory mode: reserve padding blocks and start prealloc thread.
  kv_cache_manager_->reserve_virtual_memory_padding_blocks();

  return true;
}

ForwardOutput LLMEngine::step(BatchGroup& batch) {
  const auto& workers = distributed_worker_manager_->get_worker_clients();
  if (workers.empty()) {
    return {};
  }
  Timer timer;

  std::vector<ForwardInput> forward_inputs;
  const bool is_graph_warmup =
      forward_input_factory_->create_inputs(batch, args_, forward_inputs);
  if (eplb_controller_ != nullptr) {
    eplb_controller_->on_step_dispatched(forward_inputs, is_graph_warmup);
  }

  auto results = dispatch_worker_step(workers, forward_inputs);
  forward_input_factory_->acknowledge_shared_kv_cache();

  if (eplb_controller_ != nullptr && !options_.enable_schedule_overlap() &&
      !is_graph_warmup) {
    eplb_controller_->on_step_completed(results, is_graph_warmup);
  }

  std::vector<RawForwardOutput> outputs;
  outputs.reserve(dp_size_);
  for (size_t worker_rank = 0; worker_rank < workers.size();
       worker_rank += dp_local_size_) {
    auto& result = results[worker_rank].value();
    outputs.emplace_back(std::move(result.value()));
  }
  batch.apply_outputs(outputs,
                      options_.enable_schedule_overlap()
                          ? BatchOutputAction::RESERVE_PENDING
                          : BatchOutputAction::IMMEDIATE);

  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
  return {};
}

std::vector<RawForwardOutput> LLMEngine::collect_step_outputs(
    const BatchGroup& batch) {
  CHECK_EQ(batch.size(), dp_size_);
  return collect_worker_step_outputs(
      distributed_worker_manager_->get_worker_clients(),
      batch,
      eplb_controller_.get(),
      &WorkerClient::get_last_llm_step_result_async);
}

bool LLMEngine::start_profile() {
  return distributed_worker_manager_->start_profile();
}

bool LLMEngine::stop_profile() {
  return distributed_worker_manager_->stop_profile();
}

}  // namespace xllm
