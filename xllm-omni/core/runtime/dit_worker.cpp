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

#include "xllm-omni/core/runtime/dit_worker.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <utility>

#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_loader/dit_model_loader.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm-omni/core/runtime/py_dit_model.h"
#include "xllm-omni/proto/dit.pb.h"
#include "xllm/core/common/metrics.h"
#include "xllm/core/framework/parallel_state/parallel_state.h"
#include "xllm/core/util/tensor_helper.h"
#include "xllm/core/util/tensor_options.h"
#include "xllm/core/util/timer.h"
#include "xllm/core/util/utils.h"

DEFINE_COUNTER(dit_checkpoint_failures_total,
               "Failed DiT progress and cancellation checkpoint RPCs");

namespace xllm_omni {

DiTWorker::DiTWorker(const torch::Device& device,
                     DiTParallelArgs parallel,
                     const std::string& master_addr)
    : device_(device),
      parallel_args_(std::move(parallel)),
      master_addr_(master_addr) {
  device_.set_device();
  device_.init_device_context();
  parallel_args_.create_process_groups(master_addr_, device);
}

DiTWorker::~DiTWorker() = default;

void DiTWorker::init_model(const std::string& model_path,
                           const std::string& model_id,
                           const std::string& model_impl,
                           int32_t random_seed) {
  CHECK(!model_) << "Model is already initialized.";
  device_.set_seed(random_seed);
  DiTModelLoader loader(model_path);
  const auto dtype = xllm::util::parse_dtype(loader.get_torch_dtype(), device_);
  const DiTModelContext context{
      .parallel = parallel_args_,
      .loader = loader,
      .tensor_options = torch::dtype(dtype).device(device_),
      .model_type =
          DiTModelPolicy::resolve_model_type(loader.get_model_type(), model_id),
      .model_impl = model_impl};
  model_ = std::make_unique<PyDiTModel>(context);
  model_->load_model(loader);
}

DiTForwardOutput DiTWorker::step(const DiTForwardInput& inputs) {
  torch::DeviceGuard device_guard(device_);
  xllm::Timer timer;
  // Shared encoders transfer their inputs only on a group-wide cache miss.
  DiTForwardInput input_on_device =
      inputs.model_params.stage == DiTModelParams::Stage::ENCODE
          ? inputs
          : inputs.to(device_);
  const uint64_t id = input_on_device.model_params.generation_params.control_id;
  if (id) {
    const bool encoding =
        inputs.model_params.stage == DiTModelParams::Stage::ENCODE;
    xllm::ProcessGroup* group = nullptr;
    if (encoding) {
      const auto& video_config = DiTVideoConfig::get_instance();
      const bool world =
          video_config.dit_video_encoder_parallel() == "replicate" ||
          video_config.encoder_group_size(
              parallel_args_.world_size,
              parallel_args_.sizes.text_encoder_tp) ==
              parallel_args_.world_size;
      group = world ? parallel_args_.world.get()
                    : parallel_args_.text_encoder_tp.get();
    }
    const bool is_group_leader =
        encoding ? (!group || group->rank() == 0) : parallel_args_.rank == 0;
    if (is_group_leader && !checkpoint_channel_) {
      auto channel = std::make_unique<brpc::Channel>();
      brpc::ChannelOptions options;
      options.timeout_ms = 500;
      options.max_retry = 0;
      if (channel->Init(master_addr_.c_str(),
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
                 : parallel_args_.world_size > 1) {
      cancel_flag = torch::empty(
          {1},
          torch::TensorOptions().device(device_.unwrap()).dtype(torch::kFloat));
    }
    input_on_device.model_params
        .progress_callback = [this, id, cancel_flag, is_group_leader, group](
                                 int32_t step, int32_t total) mutable {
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
        xllm::proto::DiTCheckpoint request;
        request.set_control_id(id);
        request.set_progress(total > 0 ? 100LL * step / total : 0);
        xllm::proto::DiTDecision result;
        brpc::Controller ctrl;
        xllm::proto::DiTCollective_Stub(checkpoint_channel_.get())
            .Checkpoint(&ctrl, &request, &result, /*done=*/nullptr);
        if (ctrl.Failed()) {
          COUNTER_ADD(dit_checkpoint_failures_total, 1);
          LOG_EVERY_N(WARNING, 100) << "DiT checkpoint failed at step " << step
                                    << ": " << ctrl.ErrorText();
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
        return xllm::parallel_state::reduce(cancel_flag, group).item<float>() !=
               0;
      }
      auto decision =
          xllm::parallel_state::reduce(cancel_flag, parallel_args_.tp.get());
      decision =
          xllm::parallel_state::reduce(decision, parallel_args_.sp.get());
      return decision.item<float>() != 0;
    };
  }
  auto output = model_->forward(input_on_device.model_params);

  // Every encoder replica returns a cache status. During generation only the
  // driver sends media back, but all ranks must finish before acknowledging.
  if (parallel_args_.rank != 0 &&
      inputs.model_params.stage == DiTModelParams::Stage::GENERATE) {
    output = {};
  }
  for (auto& tensor : output.tensors) {
    tensor = xllm::safe_to(tensor, torch::kCPU, /*non_blocking=*/true);
  }
  for (auto& tensor : output.audio_tensors) {
    tensor = xllm::safe_to(tensor, torch::kCPU, /*non_blocking=*/true);
  }
  CHECK_EQ(device_.synchronize_default_stream(), 0);
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
  return output;
}

}  // namespace xllm_omni
