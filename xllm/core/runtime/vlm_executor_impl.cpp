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

#include "core/runtime/vlm_executor_impl.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include "core/framework/model/seq_lens.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "platform/device.h"
#include "platform/platform.h"

namespace xllm {

VlmExecutorImpl::VlmExecutorImpl(CausalLM* model,
                                 const ModelArgs& args,
                                 const torch::Device& device,
                                 const runtime::Options& options)
    : model_(dynamic_cast<CausalVLM*>(model)),
      args_(args),
      device_(device),
      options_(options) {
  const int64_t encoder_cache_bytes = options.encoder_cache_size_bytes(args);
  if (encoder_cache_bytes > 0) {
    encoder_cache_ = std::make_unique<EncoderCache>(encoder_cache_bytes);
  }

  if (options_.enable_graph() || options_.enable_prefill_piecewise_graph()) {
    llm_executor_ = ExecutorImplFactory::get_instance().create_executor_impl(
        model, args, device, options_, Platform::type_str());
  }
}

MMDict VlmExecutorImpl::encode(const ModelParams& params) {
  return model_->encode(params);
}

void VlmExecutorImpl::clear_multimodal_cache() {
  if (encoder_cache_ != nullptr) {
    encoder_cache_->clear();
  }
  if (llm_executor_ != nullptr) {
    llm_executor_->clear_multimodal_cache();
  }
}

ModelOutput VlmExecutorImpl::run(const torch::Tensor& tokens,
                                 const torch::Tensor& positions,
                                 std::vector<KVCache>& kv_caches,
                                 ModelParams& params) {
  torch::NoGradGuard no_grad;
  if (params.has_multimodal_input()) {
    prepare_multimodal_embeddings(tokens, params);
  } else if (params.meta.batch_forward_type.is_decode() &&
             util::max_query_len(params.attention.host.q_cu_seq_lens) <= 1) {
    // Decode uses identical mRoPE rows and lets the graph embed persistent
    // tokens.
    const torch::Tensor decode_positions =
        collapse_mrope_decode_positions(positions);
    if (llm_executor_ && options_.enable_graph()) {
      return llm_executor_->run(tokens, decode_positions, kv_caches, params);
    }
    return model_->forward(tokens, decode_positions, kv_caches, params);
  }

  if (llm_executor_ && (options_.enable_graph() ||
                        params.meta.batch_forward_type.is_prefill())) {
    return llm_executor_->run(tokens, positions, kv_caches, params);
  }

  return model_->forward(tokens, positions, kv_caches, params);
}

void VlmExecutorImpl::prepare_multimodal_embeddings(const torch::Tensor& tokens,
                                                    ModelParams& params) {
  auto& mm_data = params.multimodal->mm_data;
  if (encoder_cache_) {
    EncoderCacheLookupVisitor lookup(encoder_cache_.get());
    mm_data.foreach (lookup);
  }

  EncoderInputGatherVisitor input_gather;
  mm_data.foreach (input_gather);
  CHECK(input_gather.finish(mm_data));

  MMDict embedding = encode(params);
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

void VlmExecutorImpl::prepare_graph_input(const torch::Tensor& tokens,
                                          const torch::Tensor& positions,
                                          std::vector<KVCache>& kv_caches,
                                          ModelParams& params) {
  // Decode-only double-buffer graph prewarm. A prefill-only graph executor
  // must not prewarm decode slots. The worker gates this on decode-phase input.
  if (llm_executor_ && options_.enable_graph()) {
    llm_executor_->prepare_graph_input(
        tokens, collapse_mrope_decode_positions(positions), kv_caches, params);
  }
}

void VlmExecutorImpl::set_dp_process_group(ProcessGroup* group) {
  if (llm_executor_) {
    llm_executor_->set_dp_process_group(group);
  }
}

torch::Tensor VlmExecutorImpl::collapse_mrope_decode_positions(
    const torch::Tensor& positions) const {
  if (args_.rope_scaling_rope_type() == "mrope" && positions.dim() == 2) {
    return positions[0].contiguous();
  }
  return positions;
}

}  // namespace xllm
