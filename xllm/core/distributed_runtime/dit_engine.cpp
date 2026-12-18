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

#include "dit_engine.h"

#include <glog/logging.h>
#include <sys/sysinfo.h>

#include <utility>

#include "collective_service.h"
#include "common/types.h"
#include "core/common/global_flags.h"
#include "core/common/metrics.h"
#include "core/framework/config/dit_config.h"
#include "core/platform/device.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/parallel_state/parallel_state.h"
#include "models/dit/dit_model_policy.h"
#include "runtime/worker.h"
#include "util/env_var.h"
#include "util/timer.h"

namespace xllm {
DiTEngine::DiTEngine(
    const runtime::Options& options,
    std::shared_ptr<DistributedWorkerManager> distributed_worker_manager)
    : options_(options),
      distributed_worker_manager_(std::move(distributed_worker_manager)) {
  auto master_node_addr = options.master_node_addr().value_or("");
  CHECK(!master_node_addr.empty())
      << " DIT need to set master node addr, Please set --master_node_addr.";

  const auto& devices = options_.devices();
  CHECK_GT(devices.size(), 0) << "At least one device is required";

  CHECK(!devices[0].is_cpu()) << "CPU device is not supported";
  const auto device_type = devices[0].type();
  for (size_t i = 0; i < devices.size(); ++i) {
    CHECK(devices[i].type() == device_type)
        << "All devices should be the same type";
  }

  // setup all workers and create worker clients in nnode_rank=0 engine side.
  setup_workers(options);
  worker_clients_num_ = worker_clients_.size();
  const auto& config = DiTConfig::get_instance();
  if (config.dit_video_encoder_device() == "shared" &&
      worker_clients_num_ > 0) {
    const auto& mode = config.dit_video_encoder_parallel();
    workers_per_encoder_group_ =
        mode == "replicate"
            ? worker_clients_num_
            : config.encoder_group_size(worker_clients_num_,
                                        options.text_encoder_tp_size());
    if (mode == "dp") {
      encoder_replicas_ = worker_clients_num_ / workers_per_encoder_group_;
    }
    LOG(INFO) << "Shared encoder: " << mode
              << ", workers per request=" << workers_per_encoder_group_
              << ", replicas=" << encoder_replicas_;
  }

  forward_input_factory_ = std::make_unique<DiTForwardInputFactory>();
}

void DiTEngine::setup_workers(const runtime::Options& options) {
  if (!distributed_worker_manager_) {
    distributed_worker_manager_ =
        std::make_shared<DistributedWorkerManager>(options);
  }
  worker_clients_ = distributed_worker_manager_->get_worker_clients();
}

bool DiTEngine::init() {
  if (!init_model()) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }
  return true;
}

bool DiTEngine::init_model() {
  const std::string& model_path = options_.model_path();

  // init model for each worker in parallel
  // multiple workers, call async init
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->init_model_async(
        model_path, options_.random_seed(), MasterStatus::WAKEUP));
  }

  // wait for all futures to complete
  auto results = folly::collectAll(futures).get();
  LOG(INFO) << "All workers completed model initialization.";
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }

  LOG(INFO) << "All workers successfully initialized the model.";
  return true;
}

// TODO : change to ForwardOutput?
DiTForwardOutput DiTEngine::step(std::vector<DiTBatch>& batches) {
  if (worker_clients_.empty()) {
    // empty worker, return
    return {};
  }

  Timer timer;
  auto forward_input = forward_input_factory_->create_input(batches[0]);
  if (auto control = batches[0].control()) {
    forward_input.model_params.generation_params.control_id =
        distributed_worker_manager_->collective_service().track_forward(
            [weak = std::weak_ptr(control)](int32_t progress) {
              auto active = weak.lock();
              return active && active->update_progress(progress);
            });
  }
  COUNTER_ADD(prepare_input_latency_seconds, timer.elapsed_seconds());

  auto output =
      execute(forward_input, /*first_rank=*/0, worker_clients_num_).get();
  if (const uint64_t id =
          forward_input.model_params.generation_params.control_id) {
    distributed_worker_manager_->collective_service().finish_forward(id);
  }
  batches[0].process_forward_output(output);
  return output;
}

void DiTEngine::prepare_conditioning(const std::vector<EncodingGroup>& groups) {
  CHECK_LE(groups.size(), encoder_replicas_);
  std::vector<folly::Future<folly::Unit>> results;
  results.reserve(groups.size());
  std::vector<bool> occupied(encoder_replicas_);
  auto& service = distributed_worker_manager_->collective_service();
  for (const auto& group : groups) {
    if (std::ranges::all_of(group, &DiTRequest::cancelled)) {
      continue;
    }
    const auto& key = group.front()->state().input_params().conditioning_key;
    size_t replica = std::hash<std::string>{}(key) % encoder_replicas_;
    while (occupied[replica]) {
      replica = (replica + 1) % encoder_replicas_;
    }
    occupied[replica] = true;
    const int32_t encoder_root_rank =
        static_cast<int32_t>(replica) * workers_per_encoder_group_;
    DiTForwardInput input;
    input.model_params.batch_size = 1;
    input.model_params.stage = DiTModelParams::Stage::ENCODE;
    input.model_params.conditioning_request_ids.reserve(group.size());
    for (const auto& request : group) {
      auto& state = request->state();
      state.encoder_root_rank = encoder_root_rank;
      state.control->stage.store(DiTRequestControl::Stage::ENCODING);
      input.model_params.conditioning_request_ids.push_back(
          request->request_id());
      auto sources = prepare_dit_encoder_input(
          state.input_params(),
          request->request_id(),
          encoder_root_rank,
          workers_per_encoder_group_ != worker_clients_num_);
      if (request == group.front()) {
        input.model_params.tensor_sources = std::move(sources);
      }
    }
    const auto start = std::chrono::steady_clock::now();
    const uint64_t id = service.track_forward([group](int32_t) {
      return std::ranges::all_of(group, &DiTRequest::cancelled);
    });
    input.model_params.generation_params.control_id = id;
    // A host preprocessing hit is only a hint. Probe the selected replica
    // without visual tensors and resend the full input on independent eviction.
    auto encode = [&]() -> folly::Future<DiTForwardOutput> {
      auto& sources = input.model_params.tensor_sources;
      for (auto& source : sources.entries()) {
        if (!source.parameters.erase("probe_cache")) {
          continue;
        }
        DiTForwardInput probe;
        probe.model_params.batch_size = 1;
        probe.model_params.stage = DiTModelParams::Stage::ENCODE;
        probe.model_params.conditioning_request_ids =
            input.model_params.conditioning_request_ids;
        auto metadata = source.parameters;
        metadata["probe_cache"] = true;
        probe.model_params.tensor_sources.add(
            source.name, source.tensor, std::move(metadata));
        return execute(probe, encoder_root_rank, workers_per_encoder_group_)
            .toUnsafeFuture()
            .thenValue([this, encoder_root_rank, input = std::move(input)](
                           DiTForwardOutput result) {
              if (result.tensors.at(0).item<bool>()) {
                return folly::makeFuture(std::move(result));
              }
              return execute(
                         input, encoder_root_rank, workers_per_encoder_group_)
                  .toUnsafeFuture();
            });
      }
      return execute(input, encoder_root_rank, workers_per_encoder_group_)
          .toUnsafeFuture();
    };
    results.push_back(encode().thenValue(
        [group, start, &service, id](DiTForwardOutput output) {
          service.finish_forward(id);
          for (const auto& request : group) {
            const auto& control = request->state().control;
            control->conditioning_cache_hit = output.tensors.at(0).item<bool>();
            control->worker_conditioning_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
            control->stage.store(DiTRequestControl::Stage::QUEUED);
          }
        }));
  }
  for (auto& result : results) {
    std::move(result).get();
  }
}

void DiTEngine::release_conditioning(int32_t encoder_root_rank,
                                     std::vector<std::string> request_ids) {
  DiTForwardInput input;
  input.model_params.batch_size = 1;
  input.model_params.stage = DiTModelParams::Stage::RELEASE;
  input.model_params.conditioning_request_ids = std::move(request_ids);
  execute(input, encoder_root_rank, workers_per_encoder_group_).get();
}

folly::SemiFuture<DiTForwardOutput> DiTEngine::execute(
    const DiTForwardInput& forward_input,
    int32_t first_rank,
    int32_t worker_count) {
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_count);
  for (int32_t worker_rank = first_rank;
       worker_rank < first_rank + worker_count;
       ++worker_rank) {
    futures.emplace_back(
        worker_clients_[worker_rank]->step_remote_async(forward_input));
  }

  return folly::collectAll(futures).deferValue([first_rank](auto results) {
    // Even ranks without output tensors acknowledge a successful transport.
    for (size_t i = 0; i < results.size(); ++i) {
      const auto& result = results[i];
      CHECK(result.hasValue() && result.value().has_value())
          << "DiT worker execution failed on rank " << first_rank + i;
    }
    auto forward_output = std::move(results.front().value());
    return std::move(forward_output->dit_forward_output);
  });
}

}  // namespace xllm
