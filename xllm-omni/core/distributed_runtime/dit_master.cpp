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

#include "xllm-omni/core/distributed_runtime/dit_master.h"

#include <glog/logging.h>

#include <atomic>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "xllm-omni/core/distributed_runtime/dit_engine.h"
#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/core/framework/config/dit_parallel_config.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/framework/request/dit_request.h"
#include "xllm/core/common/metrics.h"
#include "xllm/core/framework/config/service_config.h"
#include "xllm/core/platform/platform.h"
#include "xllm/core/runtime/options.h"
#include "xllm/core/util/scope_guard.h"
#include "xllm/core/util/timer.h"

namespace xllm_omni {

DiTMaster::DiTMaster(const xllm::Options& options) : xllm::Master(options) {
  options_.validate(/*model_type=*/"");
  CHECK_EQ(options_.cp_size(), 1)
      << "Context parallelism is not supported by the DiT engine.";
  if (xllm::Platform::is_npu() && options_.kv_split_size_effective() > 1) {
    CHECK(options_.uses_python_model() && options_.dp_size() == 1)
        << "DiT KV splitting on NPU requires the Python model and dp_size=1.";
  }
  CHECK(!options_.enable_disagg_pd())
      << "Disaggregated PD is not supported by the DiT engine.";
  CHECK(options_.host_blocks_factor() <= 1.0)
      << "Basic host KV cache offload is not supported by the DiT engine.";
  const auto& model_config = DiTModelConfig::get_instance();
  request_policy_ = DiTModelPolicy::resolve_request(options_);
  if (request_policy_.required_batch_size.has_value()) {
    CHECK_EQ(model_config.max_requests_per_batch(),
             *request_policy_.required_batch_size);
  }
  CHECK(request_policy_.video_request_policy.has_value() ||
        DiTVideoConfig::get_instance().dit_video_encoder_device().empty())
      << "The loaded pipeline does not support raw video prompts";

  xllm::runtime::Options engine_options;
  engine_options.model_path(options_.model_path())
      .model_id(options_.model_id())
      .random_seed(options_.random_seed())
      .model_impl(options_.model_impl())
      .devices(devices_)
      .npu_kernel_backend(options_.npu_kernel_backend())
      .master_node_addr(options_.master_node_addr())
      .nnodes(options_.nnodes())
      .node_rank(options_.node_rank())
      .dp_size(options_.dp_size())
      .enable_shm(options_.enable_shm())
      .input_shm_size(options_.input_shm_size() * 1024 * 1024)
      .output_shm_size(options_.output_shm_size() * 1024 * 1024)
      .is_local(options_.is_local());
  const auto& parallel_config = DiTParallelConfig::get_instance();
  const DiTParallelSizes sizes{
      .dp = options_.dp_size(),
      .tp = static_cast<int32_t>(parallel_config.tp_size()),
      .sp = parallel_config.sp_size(),
      .cfg = parallel_config.cfg_size(),
      .vae = parallel_config.vae_size(),
      .text_encoder_tp = request_policy_.encoder_tp.value_or(
          parallel_config.text_encoder_tp_size())};
  dit_engine_ = std::make_unique<DiTEngine>(engine_options, sizes);
  if (!is_leader()) {
    return;
  }

  DiTScheduler::Options scheduler_options;
  scheduler_options.max_request_per_batch(model_config.max_requests_per_batch())
      .num_response_handling_threads(
          xllm::ServiceConfig::get_instance().num_response_handling_threads())
      .disable_log_stats(options.disable_log_stats());

  scheduler_ =
      std::make_unique<DiTScheduler>(dit_engine_.get(), scheduler_options);
  LOG(INFO) << "created dit scheduler in DiTMaster.";

  threadpool_ = std::make_unique<xllm::ThreadPool>(
      /*num_threads=*/options.num_request_handling_threads(),
      /*cpu_binding=*/false,
      /*pool_name=*/"DiTMaster.request");
  LOG(INFO) << "ThreadPool with " << options.num_request_handling_threads()
            << " threads created in DiTMaster.";
}

DiTMaster::~DiTMaster() {
  stopped_.store(true, std::memory_order_relaxed);
  // wait for the loop thread to finish
  if (loop_thread_.joinable()) {
    loop_thread_.join();
  }
}

void DiTMaster::handle_request(DiTRequestParams params,
                               std::optional<xllm::Call*> call,
                               DiTOutputCallback callback) {
  std::vector<DiTRequestParams> requests;
  requests.emplace_back(std::move(params));
  schedule_requests(
      std::move(requests),
      call,
      [callback = std::move(callback)](size_t, DiTRequestOutput output) {
        return callback(std::move(output));
      });
}

void DiTMaster::schedule_requests(std::vector<DiTRequestParams> inputs,
                                  std::optional<xllm::Call*> call,
                                  BatchDiTOutputCallback on_output) {
  scheduler_->incr_pending_requests(inputs.size());
  threadpool_->schedule([this,
                         inputs = std::move(inputs),
                         on_output = std::move(on_output),
                         call]() mutable {
    AUTO_COUNTER(request_handling_latency_seconds_completion);
    SCOPE_GUARD([this, count = inputs.size()] {
      for (size_t i = 0; i < count; ++i) {
        scheduler_->decr_pending_requests();
      }
    });
    std::vector<std::shared_ptr<DiTRequest>> requests;
    requests.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto& params = inputs[i];
      DiTOutputCallback callback = [on_output, i](DiTRequestOutput output) {
        output.log_request_status();
        return on_output(i, std::move(output));
      };

      DiTRequestSlot slot(*get_rate_limiter());
      if (xllm::Status status = params.validate(); !status.ok()) {
        callback(DiTRequestOutput(std::move(status)));
        continue;
      }
      if (const char* error = request_policy_.validate(params)) {
        callback(DiTRequestOutput(
            xllm::Status{xllm::StatusCode::INVALID_ARGUMENT, error}));
        continue;
      }
      DiTRequestState dit_state(std::move(params.input_params),
                                std::move(params.generation_params),
                                std::move(callback),
                                params.request_kind,
                                call);
      dit_state.control = std::move(params.control);
      requests.emplace_back(
          std::make_shared<DiTRequest>(std::move(params.request_id),
                                       std::move(params.x_request_id),
                                       std::move(params.x_request_time),
                                       std::move(dit_state),
                                       std::move(slot)));
    }
    if (!requests.empty() && !scheduler_->add_requests(requests)) {
      for (auto& request : requests) {
        request->state().output_func()(DiTRequestOutput(
            xllm::Status{xllm::StatusCode::RESOURCE_EXHAUSTED,
                         "No available resources to schedule request"}));
      }
    }
  });
}

void DiTMaster::handle_batch_request(std::vector<DiTRequestParams> params_vec,
                                     BatchDiTOutputCallback callback) {
  schedule_requests(std::move(params_vec), std::nullopt, std::move(callback));
}

void DiTMaster::run() {
  if (!is_leader()) {
    xllm::Master::run();
    return;
  }

  const bool already_running = running_.load(std::memory_order_relaxed);
  if (already_running) {
    LOG(WARNING) << "DiTMaster is already running.";
    return;
  }

  running_.store(true, std::memory_order_relaxed);
  loop_thread_ = std::thread([this]() {
    const auto timeout = absl::Milliseconds(500);
    while (!stopped_.load(std::memory_order_relaxed)) {
      scheduler_->step(timeout);
    }
    LOG(INFO) << "DiTMaster loop thread exiting.";
    running_.store(false, std::memory_order_relaxed);
  });
}

}  // namespace xllm_omni
