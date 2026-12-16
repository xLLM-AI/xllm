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

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/speculative/embedding_cache.h"
#include "core/kv_cache/transfer/kv_transfer.h"
#include "core/util/tensor_helper.h"
#include "runtime/draft_model_spec_worker_impl.h"

namespace xllm {

class DFlashWorkerImpl : public DraftModelSpecWorkerImpl {
 public:
  DFlashWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options,
                   WorkerType worker_type = WorkerType::LLM);

  ~DFlashWorkerImpl() override;

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

 protected:
  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_decode(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_empty(const ForwardInput& input) override;

  virtual std::optional<ForwardOutput> run_draft_and_verify(
      const ForwardInput& input);

  virtual std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      const ForwardInput& input,
      ForwardInput& validate_input,
      ForwardInput& draft_forward_input);

  ForwardOutput run_target_forward(const torch::Tensor& draft_token_ids,
                                   ForwardInput& validate_input,
                                   ForwardInput& target_forward_input,
                                   bool prepare_on_compute_stream = false);
  std::optional<ForwardOutput> finalize_verify(const ForwardInput& input,
                                               ForwardOutput target_output,
                                               SampleOutput val_output);
  void commit_accepted_tokens(const ForwardInput& input,
                              const torch::Tensor& embeddings,
                              torch::Tensor& accepted_tokens);
  std::optional<ForwardOutput> finish_verify(const ForwardInput& input,
                                             ForwardOutput target_output,
                                             SampleOutput val_output);

  virtual torch::Tensor build_draft_logits_indices(int32_t num_requests) const;

  ForwardInput make_draft_query_input(const ForwardInput& input) const;
  void prepare_query_inputs(ForwardInput& query_input);
  void prepare_validate_inputs(const ForwardInput& input,
                               ForwardInput& validate_input);

  void write_context_kv(const ForwardInput& input,
                        const torch::Tensor& context_hidden,
                        const torch::Tensor& positions_device,
                        const torch::Tensor& new_cache_slots_device,
                        bool wait_for_write = true);

  torch::Tensor anchor_token_ids(const ForwardInput& input) const;

  int64_t expected_context_hidden_size_ = 0;
  // Whether the target model owns recurrent (linear attention) layers.
  bool target_is_hybrid_recurrent_ = false;
  virtual bool shares_draft_table_per_request() const { return false; }

 private:
  torch::Tensor draft_positions_host(const ForwardInput& input) const;
  bool prepare_draft_metadata(ForwardInput& query_input);
  CachedDeviceIndices draft_logits_indices_;
};

}  // namespace xllm
