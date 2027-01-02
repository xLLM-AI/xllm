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
#include <memory>
#include <optional>
#include <string>

#include "core/util/tensor_helper.h"
#include "runtime/draft_model_spec_worker_impl.h"

namespace xllm {

class PySpeculativeDecodeRunner;

class DFlashWorkerImpl : public DraftModelSpecWorkerImpl {
 public:
  DFlashWorkerImpl(const ParallelArgs& parallel_args,
                   const torch::Device& device,
                   const runtime::Options& options);

  ~DFlashWorkerImpl() override;

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

 protected:
  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_decode(const ForwardInput& input) override;

  std::optional<ForwardOutput> step_empty(const ForwardInput& input) override;

  torch::Tensor prepare_decode_input(ForwardInput& input) const;

 private:
  void prepare_draft_inputs(ForwardInput& query_input, bool direct);
  void prepare_target_inputs(const ForwardInput& input,
                             ForwardInput& target_input,
                             bool direct);

  void write_context_kv(const ForwardInput& input,
                        const torch::Tensor& hidden,
                        const torch::Tensor& positions,
                        const torch::Tensor& accepted = {},
                        bool concurrent = false);

  bool window_only_ = false;
  bool target_is_hybrid_recurrent_ = false;

  void prepare_draft_metadata(ForwardInput& query_input);
  bool can_execute_batch(const ForwardInput& input) const;
  std::unique_ptr<PySpeculativeDecodeRunner> runner_;
  CachedDeviceIndices draft_logits_indices_;
  CachedDeviceIndices target_logits_indices_;
};

}  // namespace xllm
