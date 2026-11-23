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

#include "core/runtime/base_executor_impl.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>

#include "core/common/metrics.h"
#include "core/framework/encoder_cache/encoder_cache.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/platform/platform.h"
#include "core/util/scope_guard.h"

namespace xllm {

BaseExecutorImpl::BaseExecutorImpl(CausalLM* model,
                                   const ModelArgs& args,
                                   const torch::Device& device,
                                   const runtime::Options& options)
    : model_(model),
      multimodal_(args.supports_multimodal()),
      use_mrope_(args.rope_scaling_rope_type() == "mrope"),
      enable_decode_graph_(options.enable_graph()) {
  if (!multimodal_) {
    return;
  }
  const int64_t encoder_cache_bytes = options.encoder_cache_size_bytes(args);
  if (encoder_cache_bytes > 0) {
    encoder_cache_ = std::make_unique<EncoderCache>(encoder_cache_bytes);
  }

  // Native text graphs are selected directly by Executor. Multimodal graphs
  // consume embeddings prepared here and may run only during prefill.
  if (enable_decode_graph_ || options.enable_prefill_piecewise_graph()) {
    graph_executor_ = ExecutorImplFactory::get_instance().create_executor_impl(
        model, args, device, options, Platform::type_str());
  }
}

BaseExecutorImpl::~BaseExecutorImpl() = default;

ModelOutput BaseExecutorImpl::run(const torch::Tensor& tokens,
                                  const torch::Tensor& positions,
                                  std::vector<KVCache>& kv_caches,
                                  ModelParams& params) {
  if (!multimodal_) {
    COUNTER_INC(num_model_execution_total_eager);
    return model_->forward(tokens, positions, kv_caches, params);
  }
  return run_impl(tokens, positions, kv_caches, params, /*mm_data=*/nullptr);
}

ModelOutput BaseExecutorImpl::run_multimodal(const torch::Tensor& tokens,
                                             const torch::Tensor& positions,
                                             std::vector<KVCache>& kv_caches,
                                             ModelParams& params,
                                             MMBatchData& mm_data) {
  CHECK(multimodal_);
  return run_impl(tokens, positions, kv_caches, params, &mm_data);
}

ModelOutput BaseExecutorImpl::run_impl(const torch::Tensor& tokens,
                                       const torch::Tensor& positions,
                                       std::vector<KVCache>& kv_caches,
                                       ModelParams& params,
                                       MMBatchData* mm_data) {
  torch::NoGradGuard no_grad;
  const bool use_graph_executor =
      graph_executor_ &&
      (enable_decode_graph_ || params.meta.batch_forward_type.is_prefill());
  const bool text_decode =
      !mm_data && (params.meta.batch_forward_type.is_decode() &&
                   params.meta.q_max_seq_len <= 1);
  if (mm_data) {
    prepare_mm_embeddings(
        *mm_data,
        tokens.device(),
        params.attention.host.kv_seq_lens,
        params.attention.host.q_cu_seq_lens,
        encoder_cache_.get(),
        [this](const MMBatchData& inputs) { return model_->encode(inputs); });
    auto [input_embedding, deep_stacks] =
        model_->get_input_embeddings(tokens, *mm_data);
    auto& embedding = params.embedding;
    std::swap(embedding.input_embedding, input_embedding);
    std::swap(embedding.deep_stacks_, deep_stacks);
    ScopeGuard restore([&] {
      std::swap(embedding.input_embedding, input_embedding);
      std::swap(embedding.deep_stacks_, deep_stacks);
    });
    return use_graph_executor
               ? graph_executor_->run(tokens, positions, kv_caches, params)
               : model_->forward(tokens, positions, kv_caches, params);
  } else if (use_graph_executor &&
             !params.meta.batch_forward_type.is_decode() &&
             !params.embedding.input_embedding.defined()) {
    params.embedding.input_embedding =
        model_->get_input_embeddings(tokens, MMBatchData{}).first;
    ScopeGuard clear_embedding(
        [&params] { params.embedding.input_embedding.reset(); });
    return graph_executor_->run(tokens, positions, kv_caches, params);
  }

  const auto execution_positions =
      text_decode ? decode_positions(positions) : positions;
  if (use_graph_executor) {
    return graph_executor_->run(tokens, execution_positions, kv_caches, params);
  }
  return model_->forward(tokens, execution_positions, kv_caches, params);
}

void BaseExecutorImpl::prepare_graph_input(const torch::Tensor& tokens,
                                           const torch::Tensor& positions,
                                           std::vector<KVCache>& kv_caches,
                                           ModelParams& params) {
  // Prefill-only graphs have no decode slots to prewarm.
  if (graph_executor_ && enable_decode_graph_) {
    graph_executor_->prepare_graph_input(
        tokens,
        params.meta.batch_forward_type.is_decode() &&
                params.meta.q_max_seq_len <= 1
            ? decode_positions(positions)
            : positions,
        kv_caches,
        params);
  }
}

void BaseExecutorImpl::set_dp_process_group(ProcessGroup* group) {
  if (graph_executor_) {
    graph_executor_->set_dp_process_group(group);
  }
}

torch::Tensor BaseExecutorImpl::decode_positions(
    const torch::Tensor& positions) const {
  // The three mRoPE axes coincide for a single decode token.
  if (use_mrope_ && positions.dim() == 2) {
    return positions[0].contiguous();
  }
  return positions;
}

void BaseExecutorImpl::clear_multimodal_cache() {
  if (encoder_cache_ != nullptr) {
    encoder_cache_->clear();
  }
  if (graph_executor_ != nullptr) {
    graph_executor_->clear_multimodal_cache();
  }
}

}  // namespace xllm
