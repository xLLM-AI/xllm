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

#include "core/distributed_runtime/vlm_engine.h"

#include <absl/strings/str_format.h>
#include <absl/time/clock.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <boost/algorithm/string.hpp>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <utility>

#include "common/metrics.h"
#include "common/types.h"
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
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/speculative/draft_config.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/manager/kv_cache_manager_factory.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "framework/model/model_args.h"
#include "framework/parallel_state/parallel_state.h"
#include "platform/platform.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/vlm_forward_params.h"
#include "runtime/worker.h"
#include "util/env_var.h"
#include "util/pretty_print.h"
#include "util/utils.h"

namespace xllm {

namespace {

void attach_embedding_output_metadata(const ModelArgs& args,
                                      const std::vector<Sequence*>& sequences,
                                      RawForwardOutput& output) {
  if (!ModelConfig::get_instance().enable_return_embedding_modality_tags()) {
    return;
  }
  if (!ModelConfig::get_instance().enable_return_mm_full_embeddings() ||
      output.outputs.size() != sequences.size()) {
    return;
  }

  for (size_t output_index = 0; output_index < output.outputs.size();
       ++output_index) {
    auto& sample_output = output.outputs[output_index];
    const auto& embeddings = sample_output.mm_embeddings;
    const auto& sequence = *sequences[output_index];
    if (sequence.embedding_output_layout() == EmbeddingOutputLayout::PER_ITEM ||
        embeddings.empty() ||
        !std::all_of(embeddings.begin(),
                     embeddings.end(),
                     [&sequence](const torch::Tensor& embedding) {
                       return embedding.defined() && embedding.dim() > 0 &&
                              embedding.size(0) ==
                                  static_cast<int64_t>(
                                      sequence.num_prompt_tokens());
                     })) {
      continue;
    }

    std::vector<int64_t> modality_tags;
    modality_tags.reserve(sequence.num_prompt_tokens());
    const auto tokens = sequence.tokens();
    for (size_t index = 0; index < sequence.num_prompt_tokens(); ++index) {
      const int32_t token_id = tokens[index];
      const bool is_vision_token = token_id == args.vision_start_token_id() ||
                                   token_id == args.vision_end_token_id() ||
                                   token_id == args.image_token_id() ||
                                   token_id == args.video_token_id();
      modality_tags.emplace_back(is_vision_token ? 0 : 1);
    }
    sample_output.mm_embeddings_metadata["token_tags"] =
        torch::tensor(modality_tags, torch::kInt64);
  }
}

}  // namespace

VLMEngine::VLMEngine(
    const runtime::Options& options,
    std::shared_ptr<DistributedWorkerManager> distributed_worker_manager)
    : options_(options),
      distributed_worker_manager_(std::move(distributed_worker_manager)) {
  options_.validate_startup();
  auto master_node_addr = options.master_node_addr().value_or("");
  CHECK(!master_node_addr.empty())
      << " VLM need to set master node addr, Please set --master_node_addr.";
  const auto& devices = options_.devices();
  CHECK_GT(devices.size(), 0) << "At least one device is required";

  CHECK(!devices[0].is_cpu()) << "CPU device is not supported";
  const auto device_type = devices[0].type();
  for (const auto device : devices) {
    CHECK_EQ(device.type(), device_type)
        << "All devices should be the same type";
  }

  // setup all workers and create worker clients in nnode_rank=0 engine side.
  setup_workers(options);

  dp_size_ = options_.dp_size();
  worker_clients_num_ = worker_clients_.size();
  dp_local_size_ = get_workers_per_dp_rank(worker_clients_num_, dp_size_);
  dp_local_tp_size_ = dp_local_size_ / options_.cp_size();

  process_group_test();

  forward_input_factory_ =
      std::make_unique<ForwardInputFactory<VlmForwardInput>>(
          ForwardInputFactoryOptions{
              .dp_size = dp_size_,
              .cp_size = static_cast<uint32_t>(options_.cp_size()),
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
              .enable_dp_global_json_object_active =
                  dp_size_ > 1 && !options_.is_draft_engine() &&
                  options_.num_speculative_tokens() > 0,
              .enable_shared_kv_cache_deltas =
                  KVCacheConfig::get_instance().enable_shared_kv_cache()});
}

void VLMEngine::process_group_test() {
#if !defined(USE_NPU)
  // In multi-node serving mode, only driver engine
  // create worker_clients_.
  if (worker_clients_num_ > 1) {
    // test process group
    std::vector<folly::SemiFuture<folly::Unit>> futures;
    futures.reserve(worker_clients_num_);
    for (auto& worker : worker_clients_) {
      futures.emplace_back(worker->process_group_test_async());
    }
    // Wait for all futures to complete with a configurable timeout.
    // The timeout can be adjusted via the
    // XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS environment variable (default: 4
    // seconds). This is particularly important in multi-node multi-device
    // communication scenarios where network latency may require a longer
    // timeout period.
    const int timeout_seconds = util::get_process_group_test_timeout_seconds();
    folly::collectAll(futures)
        .within(std::chrono::seconds(timeout_seconds))
        .get();
  }
#endif
}

bool VLMEngine::init(MasterStatus master_status) {
  return init(master_status, /*transfer_coordinator=*/nullptr);
}

bool VLMEngine::init(
    MasterStatus master_status,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  return init(
      master_status, /*prepare_model=*/{}, std::move(transfer_coordinator));
}

bool VLMEngine::init(
    MasterStatus master_status,
    const ModelInitCallback& prepare_model,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  if (!init_model(master_status, prepare_model)) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }

  eplb_controller_ =
      EplbController::create(args_,
                             static_cast<int32_t>(worker_clients_num_),
                             options_.ep_size(),
                             options_.eplb_controller_config());
  forward_input_factory_->set_eplb_controller(eplb_controller_.get());

  auto kv_cache_cap = estimate_kv_cache_capacity();

  if (!allocate_kv_cache(kv_cache_cap,
                         /*shared_vmm_layout=*/nullptr,
                         std::move(transfer_coordinator))) {
    LOG(ERROR) << "Failed to allocate kv cache";
    return false;
  }

  return true;
}

bool VLMEngine::init_model(MasterStatus master_status,
                           const ModelInitCallback& prepare_model) {
  const std::string& model_path = options_.model_path();
  auto model_loader = ModelLoader::create(
      model_path,
      options_.backend(),
      options_.num_speculative_tokens() > 0
          ? build_target_model_args_adapter(options_.speculative_algorithm(),
                                            options_.draft_model_path())
          : ModelArgsAdapter{});
  LOG(INFO) << "Initializing model from: " << model_path;

  tokenizer_ = model_loader->tokenizer();
  CHECK(tokenizer_ != nullptr);

  args_ = model_loader->model_args();
  tokenizer_args_ = model_loader->tokenizer_args();

  dtype_ = util::parse_dtype(args_.dtype(), options_.devices()[0]);
  LOG(INFO) << "Block info, block_size: " << options_.block_size()
            << ", n_layers: " << args_.n_layers() << ", dtype: " << dtype_;

  const int64_t tokenizer_vocab_size =
      static_cast<int64_t>(tokenizer_->vocab_size());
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

  if (options_.num_speculative_tokens() > 0 &&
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
    initial_weight_reservation_bytes_ =
        DistributedVmmCoordinator::get_instance().get_weight_page_count(
            options_.model_id()) *
        KVCacheConfig::get_instance().phy_page_granularity_size();
  }

  // init model for each worker in parallel
  // multiple workers, call async init
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->init_model_async(
        model_path, options_.random_seed(), master_status));
  }
  // wait for all futures to complete
  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }
  return true;
}

KVCacheCapacity VLMEngine::estimate_kv_cache_capacity(
    bool initialize_virtual_memory) {
  return KVCapacityPlanner(args_,
                           options_,
                           dtype_,
                           dp_local_tp_size_,
                           worker_clients_,
                           /*is_multimodal=*/true,
                           initial_weight_reservation_bytes_)
      .plan(initialize_virtual_memory);
}

bool VLMEngine::allocate_kv_cache(
    const KVCacheCapacity& kv_cache_cap,
    const VmmKVLayout* shared_vmm_layout,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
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

  const int32_t block_size = static_cast<int32_t>(kv_cache_cap.block_size());
  const double host_blocks_factor = options_.host_blocks_factor();
  const InstanceRole instance_role = options_.instance_role();
  HostCacheValidationOptions host_cache_validation_options{
      .host_blocks_factor = host_blocks_factor,
      .device_block_count = kv_cache_cap.n_blocks(),
      .supports_host_kv_offload = Platform::supports_host_kv_offload(),
      .enable_prefix_cache = options_.enable_prefix_cache(),
      .enable_disagg_pd = options_.enable_disagg_pd(),
      .enable_kvcache_store = options_.enable_kvcache_store(),
      .instance_role = instance_role,
      .supports_grouped_cache_offload =
          is_deepseek_v4_family(args_.model_type()) &&
          args_.model_type() != "deepseek_v41",
      .kv_cache_dtype = options_.kv_cache_dtype(),
      .indexer_cache_dtype = options_.indexer_cache_dtype(),
      .model_type = args_.model_type(),
  };

  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  const bool is_draft_engine = options_.is_draft_engine();

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  KVCacheManagerOptions options;
  options.num_blocks(kv_cache_cap.n_blocks())
      .kv_events_config(is_draft_engine ? std::string()
                                        : kv_cache_config.kv_events_config())
      .max_tokens_per_batch(options_.max_tokens_per_batch())
      .block_size(block_size * kv_cache_cap.kv_split_size())
      .enable_linear_state(enable_state_cache)
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_kvcache_store(options_.enable_kvcache_store())
      .enable_vmm_kvcache(kv_cache_config.enable_vmm_kvcache())
      .model_id(options_.model_id())
      .num_lookahead_tokens(SpeculativeConfig::num_lookahead_tokens(
          num_speculative_tokens,
          options_.speculative_algorithm(),
          is_draft_engine))
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .num_speculative_tokens(num_speculative_tokens)
      // DECODE-side prefix cache participation is per-leaf and gated by the
      // predicate in composite_block_manager.cpp; mirror llm_engine so a
      // linear-attention VLM decode instance disables the LINEAR prefix cache.
      .instance_is_decode(instance_role == InstanceRole::DECODE);
  if (enable_state_cache) {
    // The unified state slot pool spans all physical slots [0, N); it can
    // contain GDN state and KPool tail state.
    options.linear_state_num_slots(
        static_cast<int32_t>(kv_cache_cap.num_linear_state_blocks()));
  }
  if (host_blocks_factor > 1.0) {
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
      options_.max_tokens_per_batch(),
      options_.max_tokens_per_chunk_for_prefill(),
      options_.enable_chunked_prefill(),
      options_.enable_dp_fair_token_budget());
  auto factory_result =
      KVCacheManagerFactory::create(kv_cache_cap,
                                    args_,
                                    dp_local_tp_size_,
                                    dtype_,
                                    std::move(options),
                                    prefill_policy,
                                    std::move(transfer_coordinator),
                                    dp_size_,
                                    std::move(host_cache_validation_options),
                                    shared_vmm_layout);
  factory_result.shape.print_shapes();
  KVCacheShape kv_cache_shape = std::move(factory_result.shape);
  kv_cache_manager_ = std::move(factory_result.manager);

  // init kv cache for each worker in parallel
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (auto& worker : worker_clients_) {
    futures.emplace_back(
        instance_role == InstanceRole::DEFAULT
            ? worker->allocate_kv_cache_async(kv_cache_shape)
            : worker->allocate_kv_cache_with_transfer_async(kv_cache_shape));
  }
  // wait for all futures to complete
  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }
  forward_input_factory_->reset_shared_kv_mapping_tracker();
  kv_cache_manager_->reserve_virtual_memory_padding_blocks();
  return true;
}

ForwardOutput VLMEngine::step(BatchGroup& batch) {
  if (worker_clients_.empty()) {
    // empty worker, return
    return {};
  }
  Timer timer;
  DCHECK(dp_size_ == batch.size())
      << "Split DP batch failed with dp_size as " << dp_size_
      << " and actual batch size as " << batch.size() << ".";

  std::vector<VlmForwardInput> forward_inputs;
  const bool is_graph_warmup =
      forward_input_factory_->create_inputs(batch, args_, forward_inputs);
  if (eplb_controller_ != nullptr) {
    eplb_controller_->on_step_dispatched(forward_inputs, is_graph_warmup);
  }

  DCHECK(dp_size_ == forward_inputs.size())
      << "The processed forward inputs size " << forward_inputs.size()
      << " is not equal to dp size " << dp_size_ << ".";

  auto results =
      dispatch_worker_step(worker_clients_, forward_inputs, dp_local_size_);

  if (eplb_controller_ != nullptr && !options_.enable_schedule_overlap() &&
      !is_graph_warmup) {
    eplb_controller_->on_step_completed(results, is_graph_warmup);
  }

  std::vector<RawForwardOutput> outputs;
  outputs.reserve(dp_size_);
  size_t dp_rank = 0;
  for (int32_t worker_rank = 0; worker_rank < worker_clients_num_;
       worker_rank += dp_local_size_) {
    const bool empty_shard = batch[dp_rank].size() == 0 &&
                             (!forward_inputs[dp_rank].token_ids.defined() ||
                              forward_inputs[dp_rank].token_ids.numel() == 0);
    if (empty_shard) {
      outputs.emplace_back();
      ++dp_rank;
      continue;
    }
    CHECK(results[worker_rank].value().has_value())
        << "Failed to execute model, result has no value";
    auto& result = results[worker_rank].value();

    attach_embedding_output_metadata(
        args_, batch[dp_rank].get_sequences(), result.value());

    outputs.emplace_back(std::move(result.value()));
    ++dp_rank;
  }
  forward_input_factory_->acknowledge_shared_kv_cache();
  batch.apply_outputs(outputs,
                      options_.enable_schedule_overlap()
                          ? BatchOutputAction::RESERVE_PENDING
                          : BatchOutputAction::IMMEDIATE);

  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
  return {};
}

std::vector<RawForwardOutput> VLMEngine::collect_step_outputs(
    const BatchGroup& batch) {
  CHECK_EQ(batch.size(), dp_size_);
  const bool is_graph_warmup = batch.contains_graph_warmup();
  std::vector<RawForwardOutput> raw_forward_outputs;
  raw_forward_outputs.reserve(dp_size_);

  // NOTE: We only need to get the output from the driver worker,
  // cause the output on other workers is the same as that on driver.
  // Under data parallelism (DP), we need to get dp_size outputs.
  // The `stride` means the workers num we can skip.
  const uint32_t stride = eplb_controller_ ? 1 : dp_local_size_;
  auto last_step_results = collect_worker_step_results(
      worker_clients_, stride, &WorkerClient::get_last_vlm_step_result_async);

  if (eplb_controller_ != nullptr) {
    eplb_controller_->on_step_completed(last_step_results, is_graph_warmup);
  }

  for (int32_t worker_rank = 0; worker_rank < worker_clients_num_;
       worker_rank += dp_local_size_) {
    auto& result = last_step_results[worker_rank / stride].value();
    raw_forward_outputs.emplace_back(std::move(result.value()));
  }

  for (size_t dp_rank = 0; dp_rank < batch.size(); ++dp_rank) {
    attach_embedding_output_metadata(
        args_, batch[dp_rank].get_sequences(), raw_forward_outputs[dp_rank]);
  }
  return raw_forward_outputs;
}

void VLMEngine::setup_workers(const runtime::Options& options) {
  if (!distributed_worker_manager_) {
    distributed_worker_manager_ =
        std::make_shared<DistributedWorkerManager>(options);
  }
  worker_clients_ = distributed_worker_manager_->get_worker_clients();
}

bool VLMEngine::start_profile() {
  std::lock_guard<std::mutex> lock(profile_mutex_);
  if (!profile_workers(/*is_start=*/true)) {
    if (!profile_workers(/*is_start=*/false)) {
      LOG(ERROR) << "Failed to stop partially started VLM profiling.";
    }
    return false;
  }
  return true;
}

bool VLMEngine::stop_profile() {
  std::lock_guard<std::mutex> lock(profile_mutex_);
  return profile_workers(/*is_start=*/false);
}

bool VLMEngine::profile_workers(bool is_start) {
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available for profiling.";
    return false;
  }
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (auto& worker : worker_clients_) {
    futures.emplace_back(is_start ? worker->start_profile_async()
                                  : worker->stop_profile_async());
  }
  auto results = folly::collectAll(futures).get();
  bool success = true;
  for (const auto& result : results) {
    if (result.hasException()) {
      LOG(ERROR) << "Profiling worker RPC failed: "
                 << result.exception().what();
      success = false;
      continue;
    }
    if (!result.value()) {
      LOG(ERROR) << "Profiling failed on a worker (start=" << is_start << ").";
      success = false;
    }
  }
  return success;
}

}  // namespace xllm
