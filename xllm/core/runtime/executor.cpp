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
#include "core/framework/model/causal_vlm.h"
#include "core/runtime/executor_impl_factory.h"
#include "core/runtime/forward_params.h"
#include "platform/platform.h"

namespace xllm {

Executor::Executor(CausalLM* model,
                   const ModelContext& context,
                   const runtime::Options& options) {
  std::string executor_type = model->executor_type();
  if (executor_type.empty()) {
    if (ModelConfig::is_python_model_impl(context.get_model_impl())) {
      executor_type = "python";
    } else if (dynamic_cast<CausalVLM*>(model)) {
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

SampleOutput Executor::forward(const ForwardInput& target,
                               std::vector<KVCache>& target_cache,
                               const ForwardInput* draft) {
  return impl_->run(target.token_ids,
                    target.positions,
                    target_cache,
                    target.input_params,
                    target.sampling_params,
                    draft);
}

SampleOutput ExecutorImpl::run(const torch::Tensor&,
                               const torch::Tensor&,
                               std::vector<KVCache>&,
                               ModelParams&,
                               const SamplingParameters&,
                               const ForwardInput*) {
  TORCH_CHECK_NOT_IMPLEMENTED(/*cond=*/false,
                              /*msg=*/"Executor does not support sampling");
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
