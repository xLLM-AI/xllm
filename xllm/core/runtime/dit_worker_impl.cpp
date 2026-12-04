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

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>

#include "common/metrics.h"
#include "common/types.h"
#include "core/common/types.h"
#include "core/framework/model_loader/dit_model_loader.h"
#include "core/platform/device.h"
#include "core/util/tensor_options.h"
#include "framework/state_dict/state_dict.h"
#include "models/dit/dit_model_policy.h"
#include "models/model_registry.h"
#include "util/threadpool.h"
#include "util/timer.h"
#include "util/utils.h"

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
    const LlmForwardInput& /*inputs*/) {
  LOG(FATAL) << "DiT worker requires native DiTForwardInput";
  return std::nullopt;
}

std::optional<ForwardOutput> DiTWorkerImpl::step(
    const DiTForwardInput& inputs) {
  torch::DeviceGuard device_guard(device_);
  Timer timer;
  DiTForwardInput input_on_device = inputs.to(device_);
  DiTForwardOutput output =
      dit_model_executor_->forward(input_on_device.model_params);

  const int32_t ret = device_.synchronize_default_stream();
  CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  // DiT currently does not support DP, so is_driver() identifies global rank 0.
  if (!is_driver()) {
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
