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

#include "core/runtime/decoder_worker_impl.h"

#include <c10/core/StreamGuard.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>

#include "core/common/macros.h"
#include "core/common/metrics.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/sampling/sampler.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/runtime/executor.h"
#include "core/runtime/llm_worker_impl.h"
#include "core/runtime/vlm_worker_impl.h"
#include "core/util/timer.h"

namespace xllm {
namespace {

template <typename BaseWorker>
class SpeculativeModelWorkerImpl final : public BaseWorker {
 public:
  template <typename... Args>
  explicit SpeculativeModelWorkerImpl(
      std::function<void(ForwardInput&)> prepare_input,
      const ModelContext* target_context,
      Args&&... args)
      : BaseWorker(std::forward<Args>(args)...),
        prepare_input_(std::move(prepare_input)),
        target_context_(target_context) {}

  bool init_model(ModelContext& context) override {
    if (target_context_ != nullptr) {
      context.inherit_cache_tables(*target_context_);
    }
    return BaseWorker::init_model(context);
  }

 protected:
  using BaseWorker::prepare_model_input;

  void prepare_model_input(ForwardInput& input) override {
    prepare_input_(input);
  }

  bool owns_npu_parallel_input_prepare() const override { return false; }
  bool can_prepare_without_compute_stream_wait() const override {
    return false;
  }

 private:
  std::function<void(ForwardInput&)> prepare_input_;
  const ModelContext* target_context_;
};

void wait_input_ready_events(const ForwardInput& input, const Stream& stream) {
  CHECK(stream.wait_event(input.runtime.metadata_ready_event))
      << "failed to wait ForwardInput metadata ready event";
}

torch::Tensor selected_token_positions(const ForwardInput& input) {
  const auto indices = input.sampling_params.logits_indices().to(torch::kInt64);
  if (!input.uses_mrope()) {
    return input.positions.index_select(/*dim=*/0, indices);
  }

  // Rotary coordinates can compress visual tokens. Map each selected token
  // to its sequence, including batches where only some chunks are sampled.
  const auto& attention = input.input_params.attention.device;
  const auto query_ends = attention.q_cu_seq_lens.slice(/*dim=*/0, /*start=*/1);
  const auto sequences = torch::searchsorted(
      query_ends, indices, /*out_int32=*/false, /*right=*/true);
  const auto offsets = attention.kv_seq_lens - query_ends;
  return indices + offsets.index_select(/*dim=*/0, sequences);
}

SampleOutput sample_decoder_tokens(torch::Tensor& logits,
                                   const ForwardInput& input) {
  const auto& params = input.sampling_params;
  if (!params.min_token_positions().defined()) {
    return sample(logits, params);
  }
  // Overlap can leave the scheduler's generated count one step behind.
  SamplingParameters current = params;
  current.min_tokens_remaining() =
      params.min_token_positions() - selected_token_positions(input);
  return sample(logits, current);
}

}  // namespace

std::unique_ptr<DecoderWorkerImpl> DecoderWorkerImpl::create_for_speculation(
    WorkerType target_type,
    const ParallelArgs& parallel_args,
    const torch::Device& device,
    const runtime::Options& options,
    bool defer_input_release,
    std::function<void(ForwardInput&)> prepare_input,
    const ModelContext* target_context) {
  // Drafts consume token IDs and target embeddings even for a visual target.
  if (options.is_draft_engine() || target_type == WorkerType::LLM) {
    return std::make_unique<SpeculativeModelWorkerImpl<LLMWorkerImpl>>(
        std::move(prepare_input),
        target_context,
        parallel_args,
        device,
        options,
        defer_input_release);
  }
  CHECK(target_type == WorkerType::VLM)
      << "Unsupported speculative target: " << target_type.to_string();
  return std::make_unique<SpeculativeModelWorkerImpl<VLMWorkerImpl>>(
      std::move(prepare_input),
      target_context,
      parallel_args,
      device,
      options,
      defer_input_release);
}

#if defined(USE_NPU)
void DecoderWorkerImpl::prepare_decode_graph_tasks(
    const DecodeGraphTaskSignal& signal,
    const Stream& signal_stream) {
  if (model_executor_ != nullptr) {
    model_executor_->prepare_decode_graph_tasks(signal, signal_stream);
  }
}
#endif

void DecoderWorkerImpl::write_context_kv(const torch::Tensor& target_hidden,
                                         const torch::Tensor& positions,
                                         const torch::Tensor& slots,
                                         const ModelParams& params) {
  model_executor_->write_context_kv(
      target_hidden, positions, slots, kv_caches_, params);
}

bool DecoderWorkerImpl::init_decoder(
    ModelContext& context,
    std::unique_ptr<CausalLM> (*create_model)(const ModelContext&)) {
  CHECK(model_ == nullptr) << "Model is already initialized.";
  model_ = create_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  // Only the Python target migrates experts. Keep the existing VLM check
  // for other implementations without changing legacy LLM initialization.
  const bool check_migration =
      ModelConfig::is_python_model_impl(context.get_model_impl())
          ? !options_.is_draft_engine()
          : options_.backend() == "vlm";
  if (options_.eplb_worker_config().enabled && check_migration) {
    CHECK(model_->supports_eplb())
        << "Model does not support EPLB expert weight migration: "
        << context.get_model_args().model_type();
  }
  model_executor_ = std::make_unique<Executor>(model_.get(), context, options_);
  model_executor_->set_dp_process_group(
      context.get_parallel_args().dp_local_process_group_);
  initialize_eplb(context);
  return true;
}

std::optional<ForwardOutput> DecoderWorkerImpl::step(
    const ForwardInput& input) {
  std::unique_ptr<Stream> stream = device_.current_stream();
  wait_input_ready_events(input, *stream);
  return step_internal(input, std::nullopt, /*prepare_sampling=*/{});
}

std::optional<ForwardOutput> DecoderWorkerImpl::step_for_schedule_overlap(
    const ForwardInput& input,
    const std::function<void()>& prepare_sampling) {
  prepare_schedule_overlap(input);
  return execute_no_sync_on_stream(input,
                                   *compute_stream_,
                                   ForwardCompletion::RECORD_EVENT,
                                   prepare_sampling);
}

std::optional<ForwardOutput> DecoderWorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& input,
    Stream& compute_stream,
    ForwardCompletion completion,
    const std::function<void()>& prepare_sampling) {
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  wait_input_ready_events(input, compute_stream);
  return step_internal(input, completion, prepare_sampling);
}

std::optional<ForwardOutput> DecoderWorkerImpl::step_internal(
    const ForwardInput& input,
    std::optional<ForwardCompletion> completion,
    const std::function<void()>& prepare_sampling) {
  MULTI_MODEL_STEP_LOCK(LoadConfig::get_instance().enable_vmm_weights());

  Timer timer;
  const bool empty_shard =
      input.input_params.meta.num_sequences == 0 &&
      (!input.token_ids.defined() || input.token_ids.numel() == 0);
  if (empty_shard) {
    ForwardOutput output;
    if (eplb_executor_ != nullptr) {
      eplb_executor_->eplb_execute(input.input_params.expert.eplb_info);
      expert_load_data_.zero_();
      output.expert_load_data = expert_load_data_;
      output.prepared_token = eplb_executor_->consume_ready_prepare_token();
    }
    if (completion.has_value()) {
      finalize_no_sync_output(output, input, *completion);
    } else if (eplb_executor_ != nullptr) {
      const int32_t ret = device_.synchronize_default_stream();
      CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
    }
    return output;
  }

  KVTransferCompletion kv_transfers = [&]() {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
    if (options_.kv_push_enabled() && !input.transfer_kv_infos.empty()) {
      auto layer_synchronizer = std::make_shared<KVPushSynchronizerImpl>(
          context_.get_model_args().n_layers());
      input.input_params.parallel.layer_synchronizer = layer_synchronizer;
      return KVTransferCompletion(
          kv_transfer_->push_kv_blocks_async(input.transfer_kv_infos,
                                             context_.get_parallel_args(),
                                             std::move(layer_synchronizer),
                                             options_.cache_namespace()));
    }
#endif
    return KVTransferCompletion{};
  }();
  auto wait_kv_push = [&]() {
    return kv_transfers.wait(parallel_args_.kv_transfer_groups(), device_);
  };

  const auto& sampling_params = input.sampling_params;
  if (eplb_executor_ != nullptr) {
    eplb_executor_->start_eplb_step(input.input_params.expert.eplb_info);
  }

  auto model_output =
      forward_model(input.token_ids, input.positions, input.input_params);
  if (eplb_executor_ != nullptr) {
    eplb_executor_->finish_eplb_step();
  }
  if (!model_output.hidden_states.defined()) {
    wait_kv_push();
    return std::nullopt;
  }

  torch::Tensor lm_head_input_indices;
  torch::Tensor selected_hidden;
  torch::Tensor logits = compute_logits(model_output,
                                        sampling_params,
                                        input.input_params.parallel,
                                        input.lm_head_output,
                                        lm_head_input_indices,
                                        selected_hidden);
  ForwardOutput output;
  output.mtp_topk_state = std::move(model_output.mtp_topk_state);
  if (eplb_executor_ != nullptr) {
    output.expert_load_data = expert_load_data_;
    output.prepared_token = eplb_executor_->consume_ready_prepare_token();
  }

  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  const bool return_model_output = enable_schedule_overlap() || is_driver() ||
                                   options_.num_speculative_tokens() > 0;
  if (return_model_output) {
    if (sampling_params.num_sample_seqs() > 0 &&
        input.lm_head_output != LmHeadOutput::HIDDEN_ONLY) {
      output.logprobs = sampling_params.logprobs();
      output.max_top_logprobs = sampling_params.max_top_logprobs();
      if (!input.skip_sampling_for_logits_only) {
        if (prepare_sampling) {
          prepare_sampling();
        }
        AUTO_COUNTER(execution_latency_seconds_sampling);
        output.sample_output = sample_decoder_tokens(logits, input);
      }
      output.logits = logits;
    }

    if (options_.num_speculative_tokens() > 0) {
      set_hidden_states_for_drafter(output.sample_output,
                                    model_output,
                                    lm_head_input_indices,
                                    selected_hidden,
                                    input.input_params.meta);
    }
    if (input.lm_head_output != LmHeadOutput::LOGITS) {
      output.selected_hidden = std::move(selected_hidden);
    }
  }

  MULTI_MODEL_STEP_UNLOCK();
  if (!completion.has_value() &&
      (!return_model_output ||
       !can_skip_npu_graph_decode_sync(input.input_params.meta))) {
    const int32_t ret = device_.synchronize_default_stream();
    CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  }
  wait_kv_push();
  if (!return_model_output && eplb_executor_ == nullptr) {
    return std::nullopt;
  }
  if (completion.has_value()) {
    finalize_no_sync_output(output, input, *completion);
  }
  return output;
}

}  // namespace xllm
