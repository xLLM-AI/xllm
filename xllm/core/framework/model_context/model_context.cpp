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

#include "core/framework/model_context/model_context.h"

#include <torch/torch.h>

#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_type.h"
#include "core/platform/model_stream_registry.h"

namespace xllm {

ModelContext::ModelContext(const ParallelArgs& input_parallel_args,
                           const ModelArgs& model_args,
                           const QuantArgs& quant_args,
                           const torch::TensorOptions& tensor_options,
                           int32_t num_speculative_tokens,
                           bool enable_chunked_prefill,
                           ModelBatchLimits batch_limits,
                           bool enable_fia_decode,
                           bool is_draft_engine,
                           std::string speculative_algorithm)
    : model_args_(model_args),
      cache_tables_(model_args),
      num_speculative_tokens_(num_speculative_tokens),
      speculative_algorithm_(std::move(speculative_algorithm)),
      is_draft_engine_(is_draft_engine),
      enable_chunked_prefill_(enable_chunked_prefill),
      enable_fia_decode_(enable_fia_decode),
      batch_limits_(batch_limits),
      quant_args_(quant_args),
      parallel_args_(input_parallel_args),
      tensor_options_(tensor_options),
      stream_registry_(
          std::make_shared<ModelStreamRegistry>(tensor_options.device())) {}

void ModelContext::inherit_cache_tables(const ModelContext& target) {
  // MTP indexes the target's history slots. DSpark only reads the first
  // window and keeps its own single-slot layout.
  if (uses_deepseek_v4_cache_layout(model_args_.model_type()) &&
      model_args_.model_type() != "deepseek_v4_dspark") {
    cache_tables_ = target.cache_tables();
  }
}

int32_t ModelContext::num_decode_tokens_per_req() const {
  return SpeculativeConfig::num_decode_tokens_per_req(
      num_speculative_tokens_, speculative_algorithm_, is_draft_engine_);
}

}  // namespace xllm
