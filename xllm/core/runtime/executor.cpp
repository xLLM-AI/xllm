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

#include "core/runtime/executor.h"

#include <c10/util/Exception.h>

#include "core/framework/config/model_config.h"
#include "core/runtime/executor_impl_factory.h"
#include "core/util/tensor_options.h"
#include "platform/platform.h"

namespace xllm {

#if defined(USE_CUDA) || defined(USE_MUSA)
void copy_graph_aux_hidden_states(torch::Tensor& storage,
                                  const torch::Tensor& value,
                                  int64_t capacity,
                                  const ModelArgs& args,
                                  const torch::Device& device) {
  if (!value.defined()) {
    return;
  }
  if (!storage.defined() || storage.numel() == 0) {
    auto shape = value.sizes().vec();
    shape[0] = capacity;
    storage = torch::zeros(
        shape,
        torch::dtype(util::parse_dtype(args.dtype(), device)).device(device));
  }
  auto slice = storage.slice(/*dim=*/0, /*start=*/0, value.size(/*dim=*/0));
  if (slice.sizes() == value.sizes()) {
    slice.copy_(value, /*non_blocking=*/true);
  }
}
#endif

Executor::Executor(CausalLM* model,
                   const ModelContext& context,
                   const runtime::Options& options) {
  std::string executor_type = model->executor_type();
  if (executor_type.empty()) {
    if (ModelConfig::is_python_model_impl(context.get_model_impl())) {
      executor_type = "python";
    } else if (context.get_model_args().supports_multimodal()) {
      executor_type = "vlm";
    } else {
      executor_type = options.enable_graph() ? Platform::type_str() : "llm";
    }
  }
  impl_ = ExecutorImplFactory::get_instance().create_executor_impl(
      model,
      context.get_model_args(),
      context.get_tensor_options().device(),
      options,
      executor_type);
}

void Executor::set_dp_process_group(ProcessGroup* group) {
  impl_->set_dp_process_group(group);
}

void Executor::clear_multimodal_cache() { impl_->clear_multimodal_cache(); }

ModelOutput Executor::forward(const torch::Tensor& tokens,
                              const torch::Tensor& positions,
                              std::vector<KVCache>& kv_caches,
                              ModelParams& params) {
  return impl_->run(tokens, positions, kv_caches, params);
}

void ExecutorImpl::write_context_kv(const torch::Tensor& /*target_hidden*/,
                                    const torch::Tensor& /*positions*/,
                                    const torch::Tensor& /*slots*/,
                                    const std::vector<KVCache>& /*kv_caches*/,
                                    const ModelParams& /*params*/) {
  TORCH_CHECK_NOT_IMPLEMENTED(
      /*cond=*/false,
      /*msg=*/"Executor does not support context KV writes");
}

void Executor::write_context_kv(const torch::Tensor& target_hidden,
                                const torch::Tensor& positions,
                                const torch::Tensor& slots,
                                const std::vector<KVCache>& kv_caches,
                                const ModelParams& params) {
  impl_->write_context_kv(target_hidden, positions, slots, kv_caches, params);
}

void Executor::prepare_graph_input(const torch::Tensor& tokens,
                                   const torch::Tensor& positions,
                                   std::vector<KVCache>& kv_caches,
                                   ModelParams& params) {
  impl_->prepare_graph_input(tokens, positions, kv_caches, params);
}

void ExecutorImpl::prepare_decode_graph_tasks(
    const DecodeGraphTaskSignal& /*signal*/,
    const Stream& /*signal_stream*/) {}

void Executor::prepare_decode_graph_tasks(const DecodeGraphTaskSignal& signal,
                                          const Stream& signal_stream) {
  impl_->prepare_decode_graph_tasks(signal, signal_stream);
}

}  // namespace xllm
