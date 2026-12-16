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

#include "core/runtime/llm_worker_impl.h"

#include "models/model_registry.h"

namespace xllm {

bool LLMWorkerImpl::init_model(ModelContext& context) {
  return init_decoder(context, create_llm_model);
}

#if defined(USE_NPU)
void LLMWorkerImpl::prepare_decode_graph_tasks(
    const DecodeGraphTaskSignal& signal,
    const Stream& signal_stream) {
  if (model_executor_ != nullptr) {
    model_executor_->prepare_decode_graph_tasks(signal, signal_stream);
  }
}
#endif

bool LLMWorkerImpl::write_context_kv(const torch::Tensor& target_hidden,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& slots,
                                     const ModelParams& params) {
  return model_executor_->write_context_kv(
      target_hidden, positions, slots, kv_caches_, params);
}

}  // namespace xllm
