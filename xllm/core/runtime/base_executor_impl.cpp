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
#include "core/framework/model/seq_lens.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/platform/platform.h"

namespace xllm {

BaseExecutorImpl::BaseExecutorImpl(CausalLM* model,
                                   const ModelArgs& args,
                                   const torch::Device& device,
                                   const runtime::Options& options)
    : model_(model),
      multimodal_(args.supports_multimodal()),
      device_(device),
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

  torch::NoGradGuard no_grad;
  const bool has_media = params.has_multimodal_input();
  if (has_media) {
    prepare_multimodal_embeddings(tokens, params);
  }

  const auto& batch = params.meta.batch_forward_type;
  const bool single_token_decode =
      !has_media && batch.is_decode() &&
      !util::has_multi_token_query(params.attention.host.q_cu_seq_lens);
  const torch::Tensor model_positions =
      single_token_decode ? decode_positions(positions) : positions;
  if (graph_executor_ && (enable_decode_graph_ || batch.is_prefill())) {
    return graph_executor_->run(tokens, model_positions, kv_caches, params);
  }

  return model_->forward(tokens, model_positions, kv_caches, params);
}

void BaseExecutorImpl::prepare_multimodal_embeddings(
    const torch::Tensor& tokens,
    ModelParams& params) {
  auto& mm_data = params.multimodal->mm_data;
  if (encoder_cache_) {
    EncoderCacheLookupVisitor lookup(encoder_cache_.get());
    mm_data.foreach (lookup);
  }

  EncoderInputGatherVisitor input_gather;
  mm_data.foreach (input_gather);
  CHECK(input_gather.finish(mm_data));

  MMDict embedding = model_->encode(params);
  EncoderOutputScatterVisitor scatter(embedding);
  mm_data.foreach (scatter);
  CHECK(scatter.finish());

  if (encoder_cache_) {
    EncoderCacheInsertVisitor insert(encoder_cache_.get());
    mm_data.foreach (insert);
  }

  EncoderEmbeddingGatherVisitor gather(device_,
                                       mm_data.type(),
                                       params.attention.host.kv_seq_lens,
                                       params.attention.host.q_cu_seq_lens);
  mm_data.foreach (gather);
  CHECK(gather.finish(mm_data));

  params.embedding.input_embedding =
      model_->get_input_embeddings(tokens, params);
}

void BaseExecutorImpl::prepare_graph_input(const torch::Tensor& tokens,
                                           const torch::Tensor& positions,
                                           std::vector<KVCache>& kv_caches,
                                           ModelParams& params) {
  // Prefill-only graphs have no decode slots to prewarm.
  if (graph_executor_ && enable_decode_graph_) {
    graph_executor_->prepare_graph_input(
        tokens, decode_positions(positions), kv_caches, params);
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
