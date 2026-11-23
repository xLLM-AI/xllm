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

#include "core/framework/multimodal/mm_visitor.h"
#include "core/util/scope_guard.h"
#include "platform/device.h"
#include "platform/platform.h"

namespace xllm {
namespace {

bool is_single_token_decode(const BatchInputMeta& meta) {
  return meta.batch_forward_type.is_decode() && meta.q_max_seq_len <= 1;
}

}  // namespace

VlmExecutorImpl::VlmExecutorImpl(CausalLM* model,
                                 const ModelArgs& args,
                                 const torch::Device& device,
                                 const runtime::Options& options)
    : model_(CHECK_NOTNULL(dynamic_cast<CausalVLM*>(model))),
      enable_graph_(options.enable_graph()),
      uses_mrope_(args.rope_scaling_rope_type() == "mrope") {
  const int64_t encoder_cache_bytes = options.encoder_cache_size_bytes(args);
  if (encoder_cache_bytes > 0) {
    encoder_cache_ = std::make_unique<EncoderCache>(encoder_cache_bytes);
  }

  if (enable_graph_ || options.enable_prefill_piecewise_graph()) {
    llm_executor_ = ExecutorImplFactory::get_instance().create_executor_impl(
        model, args, device, options, Platform::type_str());
  }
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
  return run_impl(tokens, positions, kv_caches, params, /*mm_data=*/nullptr);
}

ModelOutput VlmExecutorImpl::run_multimodal(const torch::Tensor& tokens,
                                            const torch::Tensor& positions,
                                            std::vector<KVCache>& kv_caches,
                                            ModelParams& params,
                                            MMBatchData& mm_data) {
  return run_impl(tokens, positions, kv_caches, params, &mm_data);
}

ModelOutput VlmExecutorImpl::run_impl(const torch::Tensor& tokens,
                                      const torch::Tensor& positions,
                                      std::vector<KVCache>& kv_caches,
                                      ModelParams& params,
                                      MMBatchData* mm_data) {
  torch::NoGradGuard no_grad;
  const bool use_graph_executor =
      llm_executor_ &&
      (enable_graph_ || params.meta.batch_forward_type.is_prefill());
  const bool text_decode = !mm_data && is_single_token_decode(params.meta);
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
    params.embedding.input_embedding = std::move(input_embedding);
    params.embedding.deep_stacks_ = std::move(deep_stacks);
  } else if (use_graph_executor &&
             !params.meta.batch_forward_type.is_decode() &&
             !params.embedding.input_embedding.defined()) {
    params.embedding.input_embedding =
        model_->get_input_embeddings(tokens, MMBatchData{}).first;
    ScopeGuard clear_embedding(
        [&params] { params.embedding.input_embedding.reset(); });
    return llm_executor_->run(tokens, positions, kv_caches, params);
  }

  const auto execution_positions =
      text_decode ? collapse_mrope_decode_positions(positions) : positions;
  if (use_graph_executor) {
    return llm_executor_->run(tokens, execution_positions, kv_caches, params);
  }
  return model_->forward(tokens, execution_positions, kv_caches, params);
}

void VlmExecutorImpl::prepare_graph_input(const torch::Tensor& tokens,
                                          const torch::Tensor& positions,
                                          std::vector<KVCache>& kv_caches,
                                          ModelParams& params) {
  // Decode-only double-buffer graph prewarm. A prefill-only graph executor
  // must not prewarm decode slots. The worker gates this on decode-phase input.
  if (llm_executor_ && enable_graph_) {
    auto execution_positions = is_single_token_decode(params.meta)
                                   ? collapse_mrope_decode_positions(positions)
                                   : positions;
    llm_executor_->prepare_graph_input(
        tokens, execution_positions, kv_caches, params);
  }
}

torch::Tensor VlmExecutorImpl::collapse_mrope_decode_positions(
    const torch::Tensor& positions) const {
  return uses_mrope_ && positions.dim() == 2
             ? positions.select(/*dim=*/0, /*index=*/0).contiguous()
             : positions;
}

void VlmExecutorImpl::set_dp_process_group(ProcessGroup* group) {
  if (llm_executor_) {
    llm_executor_->set_dp_process_group(group);
  }
}

}  // namespace xllm
