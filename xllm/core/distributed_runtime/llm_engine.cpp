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
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "common/metrics.h"
#include "core/common/global_flags.h"
#include "core/common/types.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/kv_cache_init.h"
#include "core/distributed_runtime/worker_step_dispatch.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/speculative/draft_config.h"
#include "core/platform/platform.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "framework/model/model_args.h"
#include "runtime/decode_graph_bucket.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/worker.h"
#include "server/xllm_server_registry.h"
#include "util/env_var.h"
#include "util/pretty_print.h"
#include "util/utils.h"

namespace xllm {

LLMEngine::LLMEngine(
    const runtime::Options& options,
    std::shared_ptr<DistributedWorkerManager> distributed_worker_manager)
    : options_(options),
      distributed_worker_manager_(std::move(distributed_worker_manager)) {
  options_.validate_startup();
  auto master_node_addr = options.master_node_addr().value_or("");
  CHECK(!master_node_addr.empty())
      << " LLM need to set master node addr, Please set --master_node_addr.";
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
  worker_clients_num_ = worker_clients_.size();
  dp_local_size_ = get_workers_per_dp_rank(worker_clients_num_, dp_size_);
  // MLU and NPU model-side CP both use orthogonal CP x attention-TP, so the
  // DP-local TP width is divided by CP.
  dp_local_tp_size_ = dp_local_size_ / cp_size;

  process_group_test();
}

LLMEngine::~LLMEngine() = default;

void LLMEngine::process_group_test() {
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
    // scenarios where network latency may require a longer timeout period.
    const int timeout_seconds = util::get_process_group_test_timeout_seconds();
    folly::collectAll(futures)
        .within(std::chrono::seconds(timeout_seconds))
        .get();
  }
#endif
}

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

  eplb_controller_ =
      EplbController::create(args_,
                             static_cast<int32_t>(worker_clients_num_),
                             options_.ep_size(),
                             options_.eplb_controller_config());
  forward_input_factory_->set_eplb_controller(eplb_controller_.get());

  if (!allocate_kv_cache(std::move(transfer_coordinator))) {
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

bool LLMEngine::allocate_kv_cache(
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
    const KVCapacityPlanner* draft_planner) {
  kv_cache_manager_ = initialize_kv_cache(args_,
                                          options_,
                                          dtype_,
                                          initial_weight_reservation_bytes_,
                                          *distributed_worker_manager_,
                                          std::move(transfer_coordinator),
                                          draft_planner);
  if (!kv_cache_manager_) {
    return false;
  }
  forward_input_factory_->reset_shared_kv_mapping_tracker();
  // VirtualMemory mode: reserve padding blocks and start prealloc thread.
  kv_cache_manager_->reserve_virtual_memory_padding_blocks();

  return true;
}

ForwardOutput LLMEngine::step(BatchGroup& batch) {
  if (worker_clients_.empty()) {
    // empty worker, return
    return {};
  }
  Timer timer;
  DCHECK(dp_size_ == batch.size())
      << "Split DP batch failed with dp_size as " << dp_size_
      << " and actual batch size as " << batch.size() << ".";

  std::vector<ForwardInput> forward_inputs;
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
  forward_input_factory_->acknowledge_shared_kv_cache();

  if (eplb_controller_ != nullptr && !options_.enable_schedule_overlap() &&
      !is_graph_warmup) {
    eplb_controller_->on_step_completed(results, is_graph_warmup);
  }

  std::vector<RawForwardOutput> outputs;
  outputs.reserve(dp_size_);
  for (uint32_t worker_rank = 0; worker_rank < worker_clients_num_;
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
  const bool is_graph_warmup = batch.contains_graph_warmup();
  std::vector<RawForwardOutput> raw_forward_outputs;
  raw_forward_outputs.reserve(dp_size_);

  // NOTE: We only need to get the output from the driver worker,
  // cause the output on other workers is the same as that on driver.
  // Under data parallelism (DP), we need to get dp_size outputs.
  // The `stride` means the workers num we can skip.
  // One retrievable result per DP group lives on its driver worker
  // (dp_driver_: rank % (tp_size*cp_size) == 0), spaced dp_local_size_
  // (= tp_size*cp_size) apart. dp_local_tp_size_ divides by cp_size, so
  // under cp_size>1 it lands on cp_rank=1 non-driver workers whose
  // get_last_step_result() waits indefinitely for a result they never publish.
  uint32_t stride = dp_local_size_;
  // If EPLB is enabled, we need to get results from all workers,
  // because the experts on each worker are different,
  // and the controller needs the token load of every expert shard.
  // so we can not skip any worker.
  if (eplb_controller_ != nullptr &&
      eplb_controller_->requires_all_worker_results()) {
    stride = 1;
  }

  auto last_step_results = collect_worker_step_results(
      worker_clients_, stride, &WorkerClient::get_last_llm_step_result_async);

  if (eplb_controller_ != nullptr) {
    eplb_controller_->on_step_completed(last_step_results, is_graph_warmup);
  }

  for (auto worker_rank = 0; worker_rank < worker_clients_num_;
       worker_rank += dp_local_size_) {
    auto& result = last_step_results[worker_rank / stride].value();
    raw_forward_outputs.emplace_back(std::move(result.value()));
  }

  return raw_forward_outputs;
}

void LLMEngine::setup_workers(const runtime::Options& options) {
  if (!distributed_worker_manager_) {
    distributed_worker_manager_ =
        std::make_shared<DistributedWorkerManager>(options);
  }
  worker_clients_ = distributed_worker_manager_->get_worker_clients();
}

bool LLMEngine::start_profile() {
  std::lock_guard<std::mutex> lock(profile_mutex_);
  LOG(INFO) << "Starting profiler on " << worker_clients_num_ << " worker(s).";
  if (!profile_workers(/*is_start=*/true)) {
    // A partially successful broadcast must not leave other workers tracing.
    if (!profile_workers(/*is_start=*/false)) {
      LOG(ERROR) << "Failed to clean up profiling on some workers. "
                    "Retry /stop_profile.";
    }
    return false;
  }
  return true;
}

bool LLMEngine::stop_profile() {
  std::lock_guard<std::mutex> lock(profile_mutex_);
  LOG(INFO) << "Stopping profiler on " << worker_clients_num_ << " worker(s).";
  return profile_workers(/*is_start=*/false);
}

bool LLMEngine::profile_workers(bool is_start) {
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available for profiling.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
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
