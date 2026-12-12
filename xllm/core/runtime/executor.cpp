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

#include "core/framework/config/model_config.h"
#include "core/framework/model/causal_vlm.h"
#include "core/runtime/executor_impl_factory.h"
#include "platform/device.h"
#include "platform/platform.h"

namespace xllm {

Executor::Executor(ExecutorImplFactory::ModelRef model,
                   const ModelContext& context,
                   const runtime::Options& options)
    : model_(std::holds_alternative<CausalVLM*>(model)
                 ? std::get<CausalVLM*>(model)->language_model()
                 : *std::get<CausalLM*>(model)) {
  std::string executor_type = std::visit(
      [](auto* typed_model) { return typed_model->executor_type(); }, model);
  const bool is_vlm = std::holds_alternative<CausalVLM*>(model);
  if (executor_type.empty()) {
    if (ModelConfig::is_python_model_impl(context.get_model_impl())) {
      executor_type = "python";
    } else if (!is_vlm && options.enable_graph()) {
      executor_type = Platform::type_str();
    } else {
      executor_type = is_vlm ? "vlm" : "llm";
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

std::optional<bool> ExecutorImpl::write_context_kv(
    const torch::Tensor& /*target_hidden*/,
    const torch::Tensor& /*positions*/,
    const torch::Tensor& /*slots*/,
    std::vector<KVCache>& /*kv_caches*/,
    const ModelParams& /*params*/) {
  return std::nullopt;
}

bool Executor::write_context_kv(const torch::Tensor& target_hidden,
                                const torch::Tensor& positions,
                                const torch::Tensor& slots,
                                std::vector<KVCache>& kv_caches,
                                const ModelParams& params) {
  if (const auto written = impl_->write_context_kv(
          target_hidden, positions, slots, kv_caches, params)) {
    return *written;
  }
  return model_.model()
      .write_context_kv(target_hidden, positions, slots, kv_caches, params)
      .hidden_states.defined();
}

void Executor::prepare_graph_input(const torch::Tensor& tokens,
                                   const torch::Tensor& positions,
                                   std::vector<KVCache>& kv_caches,
                                   const ModelParams& params) {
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
