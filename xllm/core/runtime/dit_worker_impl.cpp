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

#include "dit_worker_impl.h"

#include <brpc/channel.h>
#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>

#include "common/metrics.h"
#include "common/types.h"
#include "core/common/types.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/model_loader/dit_model_loader.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/platform/device.h"
#include "core/util/tensor_options.h"
#include "framework/state_dict/state_dict.h"
#include "models/dit/dit_model_policy.h"
#include "models/model_registry.h"
#include "util/threadpool.h"
#include "util/timer.h"
#include "util/utils.h"
#include "worker.pb.h"

namespace xllm {

DiTWorkerImpl::DiTWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  device_.set_device();
}

bool DiTWorkerImpl::init_model(ModelContext& context) {
  LOG(ERROR)
      << "init model with model_context was not implemented for dit models";
  return false;
}

bool DiTWorkerImpl::init_model(const std::string& model_weights_path,
                               int32_t random_seed,
                               MasterStatus master_status) {
  CHECK(dit_model_ == nullptr) << "Model is already initialized.";

  // set same random seed for all worker
  device_.set_seed(random_seed);

  auto loader = std::make_unique<DiTModelLoader>(model_weights_path);
  dtype_ = util::parse_dtype(loader->get_torch_dtype(), device_);

  auto tensor_options = torch::dtype(dtype_).device(device_);

  const std::string checkpoint_model_type = loader->get_model_type();
  const std::string model_type =
      resolve_dit_model_type(checkpoint_model_type, options_.model_id());
  if (model_type != checkpoint_model_type) {
    LOG(WARNING) << "could not find model_type: " << checkpoint_model_type
                 << ", using model_id: " << model_type << " instead.";
  }

  dit_context_ = DiTModelContext(parallel_args_,
                                 loader->get_model_args(),
                                 loader->get_quant_args(),
                                 tensor_options,
                                 model_type);
  dit_context_.set_model_impl(options_.model_impl());

  dit_model_ = create_dit_model(dit_context_);
  CHECK(dit_model_ != nullptr) << "Failed to create model.";
  dit_model_->load_model(std::move(loader));

  dit_model_executor_ = std::make_unique<DiTExecutor>(dit_model_.get());

  return true;
}

folly::SemiFuture<bool> DiTWorkerImpl::init_model_async(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status) {
  auto promise = std::make_shared<folly::Promise<bool>>();
  auto future = promise->getSemiFuture();
  threadpool_.schedule([this,
                        model_weights_path,
                        random_seed,
                        master_status,
                        promise]() mutable {
    bool status =
        this->init_model(model_weights_path, random_seed, master_status);
    promise->setValue(status);
  });
  return future;
}

std::optional<ForwardOutput> DiTWorkerImpl::step(
    const ForwardInput& /*inputs*/) {
  LOG(FATAL) << "DiT worker requires native DiTForwardInput";
  return std::nullopt;
}

std::optional<ForwardOutput> DiTWorkerImpl::step(
    const DiTForwardInput& inputs) {
  torch::DeviceGuard device_guard(device_);
  Timer timer;
  // Shared encoders transfer their inputs only on a group-wide cache miss.
  DiTForwardInput input_on_device =
      inputs.model_params.stage == DiTModelParams::Stage::ENCODE
          ? inputs
          : inputs.to(device_);
  const uint64_t id = input_on_device.model_params.generation_params.control_id;
  if (id) {
    const bool encoding =
        inputs.model_params.stage == DiTModelParams::Stage::ENCODE;
    ProcessGroup* group = nullptr;
    if (encoding) {
      const auto& config = DiTConfig::get_instance();
      const bool world =
          config.dit_video_encoder_parallel() == "replicate" ||
          config.encoder_group_size(parallel_args_.world_size(),
                                    parallel_args_.text_encoder_tp_size()) ==
              parallel_args_.world_size();
      group = world ? parallel_args_.process_group_
                    : parallel_args_.dit_text_encoder_tp_group_;
    }
    const bool is_group_leader =
        encoding ? (!group || group->rank() == 0) : is_driver();
    if (is_group_leader && !checkpoint_channel_) {
      auto channel = std::make_shared<brpc::Channel>();
      brpc::ChannelOptions options;
      options.timeout_ms = 500;
      options.max_retry = 0;
      if (channel->Init(options_.master_node_addr().value().c_str(),
                        /*load_balancer_name=*/"",
                        &options) != 0) {
        COUNTER_ADD(dit_checkpoint_failures_total, 1);
        LOG_EVERY_N(WARNING, 100) << "DiT step reporting unavailable";
      } else {
        checkpoint_channel_ = std::move(channel);
      }
    }
    torch::Tensor cancel_flag;
    if (encoding ? (group && group->world_size() > 1)
                 : parallel_args_.world_size() > 1) {
      cancel_flag = torch::empty(
          {1}, torch::TensorOptions().device(device()).dtype(torch::kFloat));
    }
    input_on_device.model_params.progress_callback =
        [this, id, cancel_flag, is_group_leader, group](int32_t step,
                                                        int32_t total) mutable {
          // Limit extra device barriers on longer schedules, but keep
          // cancellation latency bounded and always check before decode.
          const int32_t interval =
              cancel_flag.defined() ? std::clamp(1 + (total - 1) / 7, 4, 8) : 4;
          // Full-compute warmup steps can dominate the first interval.
          if (step != 1 && step != 3 && step != total && step % interval != 0) {
            return false;
          }
          bool cancelled = false;
          if (is_group_leader && checkpoint_channel_) {
            proto::DiTCheckpoint request;
            request.set_control_id(id);
            request.set_progress(total > 0 ? 100LL * step / total : 0);
            proto::DiTDecision result;
            brpc::Controller ctrl;
            proto::Collective_Stub(checkpoint_channel_.get())
                .Checkpoint(&ctrl, &request, &result, /*done=*/nullptr);
            if (ctrl.Failed()) {
              COUNTER_ADD(dit_checkpoint_failures_total, 1);
              LOG_EVERY_N(WARNING, 100) << "DiT checkpoint failed at step "
                                        << step << ": " << ctrl.ErrorText();
            } else {
              cancelled = result.cancelled();
            }
          }
          if (!cancel_flag.defined()) {
            return cancelled;
          }
          // All participants follow the group leader, even on RPC failure.
          cancel_flag.fill_(cancelled ? 1.0f : 0.0f);
          if (group) {
            return parallel_state::reduce(cancel_flag, group).item<float>() !=
                   0;
          }
          auto decision =
              parallel_state::reduce(cancel_flag, parallel_args_.dit_tp_group_);
          decision =
              parallel_state::reduce(decision, parallel_args_.dit_sp_group_);
          return decision.item<float>() != 0;
        };
  }
  DiTForwardOutput output =
      dit_model_executor_->forward(input_on_device.model_params);

  const int32_t ret = device_.synchronize_default_stream();
  CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  // The prepare stage returns a small cache status from each encoder group.
  if (!is_driver() &&
      inputs.model_params.stage == DiTModelParams::Stage::GENERATE) {
    return std::nullopt;
  }

  ForwardOutput forward_output;
  forward_output.dit_forward_output = std::move(output);
  return forward_output;
}

folly::SemiFuture<std::optional<ForwardOutput>> DiTWorkerImpl::step_async(
    const DiTForwardInput& inputs) {
  folly::Promise<std::optional<ForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [this, input = inputs, promise = std::move(promise)]() mutable {
        auto output = this->step(input);
        promise.setValue(output);
      });
  return future;
}

void DiTWorkerImpl::process_group_test() {
  // create random tensors
  const auto options = torch::dtype(torch::kHalf).device(device_);
  torch::Tensor tensor = torch::randn({10, 10}, options);
  // There would be conflicts when using the DiT process group, as it doesn't
  // contain a HCCL/NCCL process_group, but uses HCCL communication functions
  // directly. In the new framework of DiT, this will be solved.
  // Temporarily, we won't call communication functions.
  // The following communication functions are temporarily disabled.

  // call allreduce
  // parallel_state::reduce(tensor,
  // context_.get_parallel_args().process_group_);
  // call allgather
  // parallel_state::gather(tensor,
  // context_.get_parallel_args().process_group_);
}

folly::SemiFuture<folly::Unit> DiTWorkerImpl::process_group_test_async() {
  folly::Promise<folly::Unit> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    this->process_group_test();
    promise.setValue();
  });
  return future;
}

// prepare input for execution

}  // namespace xllm
