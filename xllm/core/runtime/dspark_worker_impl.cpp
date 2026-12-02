/* Copyright 2026 The xLLM Authors.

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

#include "runtime/dspark_worker_impl.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/common/types.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/config/model_config.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/util/tensor_helper.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/vlm_forward_params.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

template <typename TargetInput>
DSparkWorkerImpl<TargetInput>::DSparkWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options)
    : DFlashWorkerImpl<TargetInput>(parallel_args, device, options) {}

template <typename TargetInput>
bool DSparkWorkerImpl<TargetInput>::prepare_draft_padding_tokens(
    TargetInput& query_input) {
  if (!ModelConfig::is_python_model_impl(options_.model_impl())) {
    return false;
  }
  auto& params = query_input.input_params;
  auto& meta = params.meta;
  const int32_t num_decode_tokens_per_req = meta.q_max_seq_len;
  std::replace(params.parallel.dp_global_token_nums.begin(),
               params.parallel.dp_global_token_nums.end(),
               /*old_value=*/0,
               num_decode_tokens_per_req);
  if (meta.num_sequences != 0) {
    return false;
  }

  DecodeBuildBuffers buf;
  buf.out_block_table_stride = 1;
  buf.build_execution_batch = true;
  buf.out_token_ids.assign(num_decode_tokens_per_req,
                           context_.get_model_args()
                               .speculative_args()
                               .block_diffusion_mask_token_id());
  buf.out_positions.resize(num_decode_tokens_per_req);
  std::iota(buf.out_positions.begin(), buf.out_positions.end(), /*value=*/0);
  buf.out_new_cache_slots.assign(num_decode_tokens_per_req, kPadSlotId);
  buf.out_block_tables = {kPaddingBlockId};
  buf.out_kv_seq_lens = {1};
  buf.out_q_seq_lens = {num_decode_tokens_per_req};
  buf.out_paged_kv_indptr = {0, 1};
  buf.out_paged_kv_indices = {kPaddingBlockId};
  buf.out_paged_kv_last_page_len = {1};
  query_input.token_ids = query_input.token_ids_host =
      make_cpu_tensor(buf.out_token_ids);
  query_input.positions = query_input.positions_host =
      make_cpu_tensor(buf.out_positions);
  build_decode_metadata(params, buf);
  meta.actual_num_sequences = 0;
  query_input.runtime.input_host_buffer_has_layout = false;
  query_input.runtime.device_tensors_ready = false;
  c10::StreamGuard stream_guard = prepare_stream_->set_stream_guard();
  params.attention.rebuild_device_buffer(device_.unwrap());
  return true;
}

template <typename TargetInput>
torch::Tensor DSparkWorkerImpl<TargetInput>::build_draft_logits_indices(
    int32_t num_reqs) const {
  const int64_t num_logits =
      static_cast<int64_t>(num_reqs) * options_.num_speculative_tokens();
  return arange_indices(num_logits, device_);
}

template <typename TargetInput>
std::pair<torch::Tensor, torch::Tensor> DSparkWorkerImpl<TargetInput>::run_decode_draft(
    const TargetInput& input,
    TargetInput& validate_input,
    TargetInput& draft_forward_input) {
  Timer draft_timer;

  auto query_input = make_draft_input(input);
  query_input.skip_sampling_for_logits_only = true;
  prepare_query_inputs(query_input);

  const torch::Tensor anchors = anchor_token_ids(input);
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();

  const ForwardOutput draft_output =
      run_draft_forward(query_input, draft_forward_input, prepare_stream_.get())
          .value();
  prepare_validate_inputs(input, validate_input);

  const auto base_logits = draft_output.logits.view(
      {-1, num_speculative_tokens, draft_output.logits.size(/*dim=*/-1)});
  const bool probabilistic = options_.enable_probabilistic_draft();
  auto sampling = input.sampling_params;
  prepare_draft_sampling(probabilistic, sampling);
  sampling = sampling.to(base_logits.device(), base_logits.scalar_type());

  const int64_t num_reqs = base_logits.size(/*dim=*/0);
  const int64_t draft_vocab_size = base_logits.size(/*dim=*/-1);
  auto token_ids =
      torch::empty({num_reqs, num_speculative_tokens}, anchors.options());
  const auto logits_options = probabilistic
                                  ? base_logits.options().dtype(torch::kFloat32)
                                  : base_logits.options();
  const bool retain_draft_logits =
      sampling.sampling_mode() != SamplingMode::GREEDY &&
      !input.sampling_params.seeds().defined();
  const int64_t target_vocab_size = draft_vocab_.target_vocab_size();
  const bool remap_draft_logits =
      retain_draft_logits && draft_vocab_size != target_vocab_size;
  auto draft_logits =
      retain_draft_logits
          ? torch::empty({num_reqs, num_speculative_tokens, target_vocab_size},
                         logits_options)
          : torch::Tensor();
  if (remap_draft_logits) {
    draft_logits.fill_(-std::numeric_limits<float>::infinity());
  }
  const auto workspace =
      !retain_draft_logits || remap_draft_logits
          ? torch::empty({num_reqs, draft_vocab_size}, logits_options)
          : torch::Tensor();
  auto previous = anchors;
  for (int64_t step = 0; step < num_speculative_tokens; ++step) {
    auto bias = draft_impl_->get_causal_lm()->dspark_markov_bias(previous);
    CHECK_EQ(bias.sizes(), torch::IntArrayRef({num_reqs, draft_vocab_size}))
        << "DSpark markov bias must be [rows, draft_model_vocab].";
    torch::Tensor step_logits =
        workspace.defined() ? workspace : draft_logits.select(/*dim=*/1, step);
    torch::add_out(step_logits, base_logits.select(/*dim=*/1, step), bias);

    auto sampled = sample(step_logits, sampling);
    maybe_broadcast_spec_tokens(sampled.next_tokens, sampling.sampling_mode());
    if (remap_draft_logits) {
      draft_vocab_.draft_id_to_target_id(sampled.next_tokens,
                                         &step_logits,
                                         draft_logits.select(/*dim=*/1, step));
    } else {
      draft_vocab_.draft_id_to_target_id(sampled.next_tokens);
    }
    token_ids.select(/*dim=*/1, step).copy_(sampled.next_tokens);
    previous = sampled.next_tokens;
  }
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return {std::move(token_ids), std::move(draft_logits)};
}

template class DSparkWorkerImpl<LlmForwardInput>;
template class DSparkWorkerImpl<VlmForwardInput>;

}  // namespace xllm
