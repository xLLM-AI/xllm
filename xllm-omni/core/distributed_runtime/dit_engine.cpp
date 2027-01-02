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

#include "xllm-omni/core/distributed_runtime/dit_engine.h"

#include <glog/logging.h>

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#include "xllm-omni/core/distributed_runtime/dit_worker_service.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm-omni/core/framework/request/dit_request_state.h"
#include "xllm/core/common/metrics.h"
#include "xllm/core/common/types.h"
#include "xllm/core/runtime/forward_params.h"
#include "xllm/core/util/timer.h"

namespace xllm_omni {
namespace {

DiTTensorSources prepare_encoder_input(DiTInputParams& inputs,
                                       const std::string& request_id,
                                       int32_t encoder_root_rank,
                                       bool broadcast) {
  DiTTensorSources encoder = std::exchange(inputs.encoder_inputs, {});
  for (auto& source : encoder.entries()) {
    if (source.name != "input_ids") {
      continue;
    }
    source.parameters["request_id"] = request_id;
    auto metadata = source.parameters;
    metadata["encoder_root_rank"] = static_cast<int64_t>(encoder_root_rank);
    metadata["broadcast"] = broadcast;
    inputs.tensor_sources.add("conditioning",
                              torch::tensor({encoder_root_rank}, torch::kLong),
                              std::move(metadata));
    break;
  }
  return encoder;
}

}  // namespace

DiTEngine::DiTEngine(const xllm::runtime::Options& options,
                     DiTParallelSizes sizes) {
  const int32_t world_size =
      static_cast<int32_t>(options.devices().size()) * options.nnodes();
  collective_ = std::make_shared<DiTCollectiveService>();
  workers_ = std::make_unique<xllm::DistributedWorkerManager>(
      options,
      [sizes](const xllm::runtime::Options& worker_options,
              const torch::Device& device) {
        return std::make_shared<DiTWorkerService>(
            worker_options, device, sizes);
      },
      collective_);
  if (options.node_rank() != 0) {
    return;
  }
  transports_.reserve(world_size);
  for (int32_t rank = 0; rank < world_size; ++rank) {
    transports_.emplace_back(std::make_unique<DiTWorkerTransport>(
        workers_->worker_transport(rank), options));
  }
  const auto& video_config = DiTVideoConfig::get_instance();
  if (video_config.uses_shared_encoder()) {
    const std::string& mode = video_config.dit_video_encoder_parallel();
    workers_per_encoder_group_ = mode == "replicate"
                                     ? world_size
                                     : video_config.encoder_group_size(
                                           world_size, sizes.text_encoder_tp);
    if (mode == "dp") {
      encoder_replicas_ = world_size / workers_per_encoder_group_;
    }
    LOG(INFO) << "Shared encoder: " << mode
              << ", workers per request=" << workers_per_encoder_group_
              << ", replicas=" << encoder_replicas_;
  }

  CHECK(workers_->init_model(options,
                             /*master_status=*/xllm::MasterStatus::WAKEUP))
      << "Failed to initialize DiT model from " << options.model_path();
}

xllm::Status DiTEngine::step(DiTBatch& batch) {
  xllm::Timer timer;
  auto forward_input = batch.prepare_forward_input();
  if (auto control = batch.control()) {
    forward_input.model_params.generation_params.control_id =
        collective_->track_forward(
            [weak = std::weak_ptr(control)](int32_t progress) {
              auto active = weak.lock();
              return active && active->update_progress(progress);
            });
  }
  COUNTER_ADD(prepare_input_latency_seconds, timer.elapsed_seconds());

  auto output = execute_dit_generation(forward_input, transports_);
  if (const uint64_t id =
          forward_input.model_params.generation_params.control_id) {
    collective_->finish_forward(id);
  }
  if (!output.hasValue()) {
    return std::move(output).error();
  }
  batch.process_forward_output(*output);
  return {};
}

void DiTEngine::prepare_conditioning(const std::vector<EncodingGroup>& groups) {
  CHECK_LE(groups.size(), encoder_replicas_);
  std::vector<folly::Future<folly::Unit>> results;
  results.reserve(groups.size());
  std::vector<bool> occupied(encoder_replicas_);
  auto& service = *collective_;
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
      auto sources =
          prepare_encoder_input(state.input_params(),
                                request->request_id(),
                                encoder_root_rank,
                                workers_per_encoder_group_ !=
                                    static_cast<int32_t>(transports_.size()));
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
        return execute_conditioning(probe, encoder_root_rank)
            .thenValue([this, encoder_root_rank, input = std::move(input)](
                           DiTForwardOutput result) {
              if (result.tensors.at(0).item<bool>()) {
                return folly::makeFuture(std::move(result));
              }
              return execute_conditioning(input, encoder_root_rank);
            });
      }
      return execute_conditioning(input, encoder_root_rank);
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
  execute_conditioning(input, encoder_root_rank).get();
}

namespace {
using ExecutionResult = folly::Expected<DiTForwardOutput, int32_t>;

folly::SemiFuture<ExecutionResult> execute_workers(
    const DiTForwardInput& forward_input,
    std::span<const std::unique_ptr<DiTWorkerTransport>> transports,
    int32_t first_rank) {
  CHECK(!transports.empty());
  std::vector<folly::SemiFuture<std::optional<DiTForwardOutput>>> futures;
  futures.reserve(transports.size());
  for (const auto& transport : transports) {
    futures.emplace_back(transport->execute_async(forward_input));
  }

  return folly::collectAll(futures).deferValue(
      [first_rank](auto results) -> ExecutionResult {
        // Even ranks without output tensors acknowledge a successful transport.
        for (size_t i = 0; i < results.size(); ++i) {
          const auto& result = results[i];
          CHECK(result.hasValue())
              << "DiT worker execution failed on rank " << first_rank + i;
          if (!result.value()) {
            LOG(ERROR) << "Missing DiT worker output from rank "
                       << first_rank + i;
            return folly::makeUnexpected(first_rank + static_cast<int32_t>(i));
          }
        }
        return std::move(*results.front().value());
      });
}
}  // namespace

folly::Future<DiTForwardOutput> DiTEngine::execute_conditioning(
    const DiTForwardInput& input,
    int32_t encoder_root_rank) {
  // A failed cache mutation leaves the encoder replica in an unknown state.
  return execute_workers(
             input,
             std::span(transports_)
                 .subspan(encoder_root_rank, workers_per_encoder_group_),
             encoder_root_rank)
      .toUnsafeFuture()
      .thenValue([](ExecutionResult output) {
        CHECK(output.hasValue()) << "DiT conditioning command failed";
        return std::move(*output);
      });
}

folly::Expected<DiTForwardOutput, xllm::Status> execute_dit_generation(
    const DiTForwardInput& input,
    std::span<const std::unique_ptr<DiTWorkerTransport>> transports) {
  auto output = execute_workers(input, transports, /*first_rank=*/0).get();
  if (output.hasValue()) {
    return std::move(*output);
  }
  const int32_t rank = output.error();
  const bool shm = transports[rank]->uses_shared_memory_for_generation();
  if (rank != 0) {
    return folly::makeUnexpected(xllm::Status{
        xllm::StatusCode::UNKNOWN,
        shm ? "Failed to receive DiT worker acknowledgment via shared memory."
            : "Failed to receive DiT worker acknowledgment via RPC."});
  }
  return folly::makeUnexpected(xllm::Status{
      xllm::StatusCode::UNKNOWN,
      shm ? "Failed to receive DiT generation output via shared memory. "
            "Check output_shm_size."
          : "Failed to receive DiT generation output via RPC. Check "
            "max_body_size on the receiving side."});
}

}  // namespace xllm_omni
