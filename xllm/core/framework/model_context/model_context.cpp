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

#include <algorithm>
#include <span>

#include "core/framework/config/speculative_config.h"
#include "core/kv_cache/layout/deepseek_v4_cache_policy.h"
#include "core/platform/model_stream_registry.h"
#include "platform/platform.h"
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
          std::make_shared<ModelStreamRegistry>(tensor_options.device())) {
  if (uses_deepseek_v4_cache_layout(model_args.model_type())) {
    const auto& ratios = model_args.compress_ratios();
    const size_t count =
        std::min(ratios.size(), static_cast<size_t>(model_args.n_layers()));
    cache_history_ratios_ =
        deepseek_v4_history_ratios(std::span(ratios).first(count));
  }
  derive_optimization_config();
}

int32_t ModelContext::num_decode_tokens_per_req() const {
  return SpeculativeConfig::num_decode_tokens_per_req(
      num_speculative_tokens_, speculative_algorithm_, is_draft_engine_);
}

ModelContext ModelContext::with_parallel_args(
    const ParallelArgs& parallel_args) const {
  ModelContext derived = *this;
  derived.parallel_args_ = parallel_args;
  return derived;
}

ModelContext ModelContext::with_quant_args(const QuantArgs& quant_args) const {
  ModelContext derived = *this;
  derived.quant_args_ = quant_args;
  derived.derive_optimization_config();
  return derived;
}

void ModelContext::derive_optimization_config() {
  // default disable fused kernel
  optimization_config_.enable_fused_mla_kernel = false;
  optimization_config_.enable_fused_indexer_qk = false;
  optimization_config_.enable_spec_token_broadcast = false;

  // determine whether to enable fused kernel based on backend
  if (Platform::is_npu()) {
    // Unify speculative sampling results across TP ranks to guard against
    // per-rank RNG divergence under enable_schedule_overlap.
    optimization_config_.enable_spec_token_broadcast = true;
  } else if (Platform::is_mlu()) {
    // fused mla only support smoothquant mode
    optimization_config_.enable_fused_mla_kernel =
        quant_args_.quant_method() == kQuantMethodSmoothquant;
    // The current implementation of fused indexer qk is missing the
    //  weights and bias loading.
    optimization_config_.enable_fused_indexer_qk = true;
    // Unify speculative sampling results across TP ranks to guard against
    // per-rank RNG divergence.
    optimization_config_.enable_spec_token_broadcast = true;
  }
}

}  // namespace xllm
