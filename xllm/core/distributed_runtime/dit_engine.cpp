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

#include <algorithm>
#include <functional>
#include <utility>

#include "collective_service.h"
#include "common/types.h"
#include "core/common/metrics.h"
#include "core/framework/config/dit_config.h"
#include "models/dit/dit_model_policy.h"
#include "util/timer.h"

namespace xllm {
DiTEngine::DiTEngine(const runtime::Options& options)
    : distributed_worker_manager_(
          std::make_shared<DistributedWorkerManager>(options)),
      options_(options) {
  const int32_t world =
      distributed_worker_manager_->get_worker_clients().size();
  const auto& config = DiTConfig::get_instance();
  if (config.dit_video_encoder_device() == "shared" && world > 0) {
    const auto& mode = config.dit_video_encoder_parallel();
    workers_per_encoder_group_ =
        mode == "replicate"
            ? world
            : config.encoder_group_size(world, options.text_encoder_tp_size());
    if (mode == "dp") {
      encoder_replicas_ = world / workers_per_encoder_group_;
    }
    LOG(INFO) << "Shared encoder: " << mode
              << ", workers per request=" << workers_per_encoder_group_
              << ", replicas=" << encoder_replicas_;
  }
}

bool DiTEngine::init() {
  return distributed_worker_manager_->init_model(
      options_.model_path(),
      options_.random_seed(),
      /*master_status=*/MasterStatus::WAKEUP);
}

DiTForwardOutput DiTEngine::step(std::vector<DiTBatch>& batches) {
  if (distributed_worker_manager_->get_worker_clients().empty()) {
    return {};
  }

  Timer timer;
  auto forward_input = batches.front().prepare_forward_input();
  if (auto control = batches.front().control()) {
    forward_input.model_params.generation_params.control_id =
        distributed_worker_manager_->collective_service().track_forward(
            [weak = std::weak_ptr(control)](int32_t progress) {
              auto active = weak.lock();
              return active && active->update_progress(progress);
            });
  }
  COUNTER_ADD(prepare_input_latency_seconds, timer.elapsed_seconds());

  auto output = execute(forward_input, /*first_rank=*/0).get();
  if (const uint64_t id =
          forward_input.model_params.generation_params.control_id) {
    distributed_worker_manager_->collective_service().finish_forward(id);
  }
  batches.front().process_forward_output(output);
  return output;
}

void DiTEngine::prepare_conditioning(const std::vector<EncodingGroup>& groups) {
  CHECK_LE(groups.size(), encoder_replicas_);
  std::vector<folly::Future<folly::Unit>> results;
  results.reserve(groups.size());
  std::vector<bool> occupied(encoder_replicas_);
  auto& service = distributed_worker_manager_->collective_service();
  const bool partial =
      workers_per_encoder_group_ !=
      static_cast<int32_t>(
          distributed_worker_manager_->get_worker_clients().size());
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
      auto sources = prepare_encoder_input(state.input_params(),
                                           request->request_id(),
                                           encoder_root_rank,
                                           partial);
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
        return execute(probe, encoder_root_rank)
            .toUnsafeFuture()
            .thenValue([this, encoder_root_rank, input = std::move(input)](
                           DiTForwardOutput result) {
              if (result.tensors.at(0).item<bool>()) {
                return folly::makeFuture(std::move(result));
              }
              return execute(input, encoder_root_rank).toUnsafeFuture();
            });
      }
      return execute(input, encoder_root_rank).toUnsafeFuture();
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
  execute(input, encoder_root_rank).get();
}

folly::SemiFuture<DiTForwardOutput> DiTEngine::execute(
    const DiTForwardInput& forward_input,
    int32_t first_rank) {
  const auto& workers = distributed_worker_manager_->get_worker_clients();
  const int32_t worker_count =
      forward_input.model_params.stage == DiTModelParams::Stage::GENERATE
          ? static_cast<int32_t>(workers.size())
          : workers_per_encoder_group_;
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_count);
  for (int32_t worker_rank = first_rank;
       worker_rank < first_rank + worker_count;
       ++worker_rank) {
    futures.emplace_back(
        workers[worker_rank]->step_remote_async(forward_input));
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
