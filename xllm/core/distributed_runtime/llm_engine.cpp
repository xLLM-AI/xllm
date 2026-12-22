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

#include <absl/container/inlined_vector.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <optional>
#include <utility>

#include "core/common/metrics.h"
#include "core/common/prefill_policy.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/distributed_runtime/model_residency_coordinator.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/speculative/draft_config.h"
#include "core/kv_cache/manager/kv_cache_manager_factory.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/util/env_var.h"
#include "core/util/timer.h"

namespace xllm {

LLMEngine::LLMEngine(const runtime::Options& options,
                     DistributedWorkerManager& distributed_worker_manager)
    : options_(options),
      distributed_worker_manager_(distributed_worker_manager),
      dp_local_size_(distributed_worker_manager.num_workers() /
                     distributed_worker_manager.dp_size()) {
  forward_input_factory_ =
      std::make_unique<ForwardInputFactory>(ForwardInputFactoryOptions{
          .dp_size = static_cast<uint32_t>(options_.dp_size()),
          .cp_size = static_cast<uint32_t>(options_.cp_size()),
          .input_options = {.kv_split_size = options_.kv_split_size(),
                            .build_execution_batch =
                                ModelConfig::is_python_model_impl(
                                    options_.model_impl()),
                            .enable_json_object_output =
                                options_.enable_json_object_output(),
                            .build_eplb_decode_token_mask =
                                options_.eplb_worker_config().enabled,
                            .use_vlm_transport = options_.multimodal()},
          .max_tokens_per_batch =
              static_cast<int64_t>(options_.max_tokens_per_batch()),
          .enable_graph = options_.enable_graph(),
          .enable_shared_kv_cache_deltas =
              KVCacheConfig::get_instance().enable_shared_kv_cache()});

#if !defined(USE_NPU)
  if (distributed_worker_manager_.num_workers() > 1) {
    std::vector<folly::SemiFuture<folly::Unit>> futures;
    futures.reserve(distributed_worker_manager_.num_workers());
    for (auto& worker : distributed_worker_manager_.get_worker_clients()) {
      futures.emplace_back(worker->process_group_test_async());
    }
    folly::collectAll(futures)
        .within(std::chrono::seconds(
            util::get_process_group_test_timeout_seconds()))
        .get();
  }
#endif
}

bool LLMEngine::init(
    MasterStatus master_status,
    ModelResidencyCoordinator* residency,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  std::optional<runtime::Options> draft_options;
  std::optional<ModelArgs> draft_args;
  absl::InlinedVector<KVCapacityPlanner::Model, 2> models{{options_, args_}};
  if (options_.draft_model_path()) {
    models.push_back(
        {draft_options.emplace(options_.for_draft()), draft_args.emplace()});
  }
  for (const auto& [options, args] : models) {
    auto model_loader =
        ModelLoader::create(options.model_path(),
                            options.multimodal(),
                            build_model_args_adapter(options, &args_));
    args = model_loader->model_args();
    auto status = master_status;
    if (options.is_draft_engine()) {
      options.validate(args.model_type());
      status = MasterStatus::WAKEUP;
      args_.max_position_embeddings() = std::min(
          args_.max_position_embeddings(), args.max_position_embeddings());
    } else {
      tokenizer_ = model_loader->tokenizer();
      CHECK(tokenizer_ != nullptr);
      args.encoder_embedding_mode(options.task_type() == "mm_embed");
      tokenizer_args_ = model_loader->tokenizer_args();
      args.token_embedding_args().resolve_vocab_size(tokenizer_->vocab_size());

      if (options.draft_model_path() &&
          SpeculativeConfig::is_block_diffusion_algorithm(
              options.speculative_algorithm())) {
        apply_block_diffusion_target_config(args, *options.draft_model_path());
      }
      LOG(INFO) << "Initializing model from " << options.model_path()
                << " with " << args
                << ", random seed: " << options.random_seed();
      if (residency && !residency->initialize_model(*model_loader, status)) {
        return false;
      }
    }
    if (!distributed_worker_manager_.init_model(options, status)) {
      return false;
    }
  }

  auto plan = KVCapacityPlanner::plan(
      distributed_worker_manager_, master_status, models);

  eplb_controller_ = EplbController::create(
      args_,
      static_cast<int32_t>(distributed_worker_manager_.num_workers()),
      options_.ep_size(),
      options_.eplb_controller_config());
  forward_input_factory_->set_eplb_controller(eplb_controller_.get());
  const double host_blocks_factor = options_.host_blocks_factor();
  const InstanceRole instance_role = options_.instance_role();
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  KVCacheManagerOptions options;
  options.kv_events_config(KVCacheConfig::get_instance().kv_events_config())
      .num_lookahead_tokens(SpeculativeConfig::num_lookahead_tokens(
          num_speculative_tokens, options_.speculative_algorithm()))
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .instance_is_decode(instance_role == InstanceRole::DECODE)
      .enable_kvcache_store(options_.enable_kvcache_store())
      .model_id(options_.model_id())
      .num_speculative_tokens(num_speculative_tokens);
  std::optional<VmmKVCacheResources> vmm;
  if (plan.vmm_layout) {
    vmm.emplace(
        *plan.vmm_layout,
        DistributedVmmCoordinator::get_instance().vmm_kv_page_allocator());
  }
  if (host_blocks_factor > 1.0) {
    options.host_num_blocks_by_type(
        build_host_cache_block_counts(plan.capacity, host_blocks_factor));
    options.enable_host_offload(true);
    options.layerwise_host_offload(
        options_.enable_fabric_host_kv() &&
        options_.enable_fabric_prefill_offload() &&
        (num_speculative_tokens == 0 || SpeculativeConfig::is_mtp_algorithm(
                                            options_.speculative_algorithm())));
    options.share_fabric_host_storage(
        distributed_worker_manager_.shares_fabric_host_storage());
  }

  const PrefillPolicy prefill_policy(
      options_.max_tokens_per_batch(),
      options_.max_tokens_per_chunk_for_prefill(),
      options_.enable_chunked_prefill(),
      options_.enable_dp_fair_token_budget());
  auto factory_result =
      KVCacheManagerFactory::create(plan.capacity,
                                    std::move(options),
                                    prefill_policy,
                                    std::move(transfer_coordinator),
                                    distributed_worker_manager_.dp_size(),
                                    vmm);
  factory_result.shape.print_shapes();
  const KVCacheAllocation allocation =
      plan.bind(std::move(factory_result.shape));
  if (!distributed_worker_manager_.allocate_kv_cache(allocation,
                                                     instance_role)) {
    return false;
  }
  kv_cache_manager_ = std::move(factory_result.manager);
  forward_input_factory_->reset_shared_kv_mapping_tracker();
  kv_cache_manager_->reserve_virtual_memory_padding_blocks();
  return !residency || residency->finish_initialization();
}

void LLMEngine::attach_embedding_output_metadata(
    const Batch& batch,
    RawForwardOutput& output) const {
  if (output.outputs.size() != batch.size()) {
    return;
  }

  for (size_t output_index = 0; output_index < output.outputs.size();
       ++output_index) {
    auto& sample_output = output.outputs[output_index];
    const auto& embeddings = sample_output.mm_embeddings;
    const auto& sequence = *batch[output_index];
    const auto prompt_tokens = sequence.num_prompt_tokens();
    const auto per_token = [prompt_tokens](const torch::Tensor& embedding) {
      return embedding.defined() && embedding.dim() > 0 &&
             embedding.size(0) == static_cast<int64_t>(prompt_tokens);
    };
    if (sequence.embedding_output_layout() == EmbeddingOutputLayout::PER_ITEM ||
        embeddings.empty() || !std::ranges::all_of(embeddings, per_token)) {
      continue;
    }

    auto tags =
        torch::empty({static_cast<int64_t>(prompt_tokens)}, torch::kInt64);
    auto* data = tags.data_ptr<int64_t>();
    const auto tokens = sequence.tokens();
    for (size_t index = 0; index < prompt_tokens; ++index) {
      const int32_t token_id = tokens[index];
      const bool is_vision_token = token_id == args_.vision_start_token_id() ||
                                   token_id == args_.vision_end_token_id() ||
                                   token_id == args_.image_token_id() ||
                                   token_id == args_.video_token_id();
      data[index] = !is_vision_token;
    }
    sample_output.mm_embeddings_metadata["token_tags"] = std::move(tags);
  }
}

ForwardOutput LLMEngine::step(BatchGroup& batch) {
  Timer timer;
  std::vector<ForwardInput> forward_inputs;
  const bool is_graph_warmup =
      forward_input_factory_->create_inputs(batch, args_, forward_inputs);
  if (eplb_controller_ != nullptr) {
    eplb_controller_->on_step_dispatched(forward_inputs, is_graph_warmup);
  }

  auto results = dispatch_worker_step(
      distributed_worker_manager_.get_worker_clients(), forward_inputs);
  forward_input_factory_->acknowledge_shared_kv_cache();

  if (eplb_controller_ != nullptr && !options_.enable_schedule_overlap() &&
      !is_graph_warmup) {
    eplb_controller_->on_step_completed(results, is_graph_warmup);
  }

  auto outputs = take_batch_outputs(batch, results);
  batch.apply_outputs(outputs,
                      options_.enable_schedule_overlap()
                          ? BatchOutputAction::RESERVE_PENDING
                          : BatchOutputAction::IMMEDIATE);

  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
  return {};
}

std::vector<RawForwardOutput> LLMEngine::collect_step_outputs(
    const BatchGroup& batch) {
  CHECK_EQ(batch.size(), options_.dp_size());
  auto last_step_results = collect_worker_step_results(
      distributed_worker_manager_.get_worker_clients(),
      eplb_controller_ ? 1 : dp_local_size_);
  if (eplb_controller_ != nullptr) {
    eplb_controller_->on_step_completed(last_step_results,
                                        batch.contains_graph_warmup());
  }
  return take_batch_outputs(batch, last_step_results);
}

std::vector<RawForwardOutput> LLMEngine::take_batch_outputs(
    const BatchGroup& batch,
    WorkerStepResults& results) const {
  const auto stride = results.size() == batch.size() ? 1 : dp_local_size_;
  const bool attach_tags = options_.multimodal() &&
                           options_.enable_return_embedding_modality_tags() &&
                           options_.enable_return_mm_full_embeddings();
  std::vector<RawForwardOutput> outputs;
  outputs.reserve(batch.size());
  for (size_t i = 0; i < results.size(); i += stride) {
    auto& output = results[i].value().value();
    if (attach_tags) {
      attach_embedding_output_metadata(batch[outputs.size()], output);
    }
    outputs.emplace_back(std::move(output));
  }
  return outputs;
}

}  // namespace xllm
