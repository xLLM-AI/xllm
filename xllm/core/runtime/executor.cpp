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
#include <glog/logging.h>

#include "core/framework/config/model_config.h"
#include "core/framework/model/causal_vlm.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/runtime/executor_impl_factory.h"
#include "platform/platform.h"

namespace xllm {

Executor::Executor(CausalLM* model,
                   const ModelContext& context,
                   const runtime::Options& options) {
  std::string executor_type = model->executor_type();
  if (executor_type.empty()) {
    if (ModelConfig::is_python_model_impl(context.get_model_impl())) {
      executor_type = "python";
    } else if (dynamic_cast<CausalVLM*>(model) != nullptr) {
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
                              ModelParams& params,
                              MMBatchData* mm_data) {
  if (mm_data == nullptr || !mm_data->valid()) {
    return impl_->run(tokens, positions, kv_caches, params);
  }
  return impl_->run_multimodal(tokens, positions, kv_caches, params, *mm_data);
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

ModelOutput ExecutorImpl::run_multimodal(const torch::Tensor& /*unused*/,
                                         const torch::Tensor& /*unused*/,
                                         std::vector<KVCache>& /*unused*/,
                                         ModelParams& /*unused*/,
                                         MMBatchData& /*unused*/) {
  LOG(FATAL) << "Executor does not support multimodal input";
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
