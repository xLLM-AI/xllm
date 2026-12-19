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

#pragma once

#include <glog/logging.h>
#include <pybind11/pybind11.h>
#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <string>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/model/causal_lm.h"
#include "core/framework/model/causal_vlm.h"
#include "core/framework/model_context/model_context.h"

namespace xllm {

class ProcessGroup;
class SamplingParameters;
class SampleOutput;
#if defined(USE_NPU)
class MegaMoeCommResource;
#endif

// Inherits CausalVLM so that ``--backend vlm --model_impl python`` can route a
// Python VLM (e.g. GLM-5.3-Flash-VL) through the VLM engine while
// PyExecutorImpl drives it. The CausalVLM ``encode`` / ``get_input_embeddings``
// virtuals are stubbed: in the Python path, PyExecutorImpl::run calls the
// Python model's own encode/get_input_embeddings via pybind (they are never
// reached here).
class __attribute__((visibility("hidden"))) PyCausalLM : public CausalVLM {
 public:
  explicit PyCausalLM(const ModelContext& context,
                      std::string python_model_name = {});
  ~PyCausalLM() override;

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& parameters) override;

  MMDict encode(const ModelParams& parameters) override {
    LOG(FATAL) << "PyCausalLM::encode must not be called directly; "
               << "PyExecutorImpl drives the Python model's encode via pybind.";
    return MMDict{};
  }

  torch::Tensor get_input_embeddings(const torch::Tensor& input_ids,
                                     ModelParams& input_params) override {
    LOG(FATAL) << "PyCausalLM::get_input_embeddings must not be called "
               << "directly; PyExecutorImpl drives it via pybind.";
    return torch::Tensor();
  }

  torch::Tensor pooler(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes) override;

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override;

  // Expose selected hidden rows to MTP and reuse the projection path.
  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes,
                       torch::Tensor& out_hidden) override;

  DFlash2CandidateOutput dflash2_candidates(
      const torch::Tensor& hidden_states,
      const torch::Tensor& unary_logits,
      const torch::Tensor& anchor_token_ids) override;

  void bind_sampling(const pybind11::object& executor);
  SampleOutput sample(torch::Tensor& logits,
                      const SamplingParameters& params,
                      const torch::Tensor& draft = {},
                      const torch::Tensor& proposal = {});
  bool supports_sharded_sampling() const {
    return greedy_sampler_ && !greedy_sampler_.is_none();
  }
  static bool can_sample_greedy(const SamplingParameters& params);
  torch::Tensor greedy_sample(const torch::Tensor& hidden,
                              const SamplingParameters& params,
                              const torch::Tensor& draft = {});
  torch::Tensor greedy_sample_with_bias(const torch::Tensor& logits,
                                        const torch::Tensor& previous);

  torch::Tensor dspark_markov_bias(
      const torch::Tensor& previous_token_ids) override;

  void load_model(std::unique_ptr<ModelLoader> loader) override;

  bool supports_tensor_weight_storage() const override { return true; }

  std::vector<torch::Tensor> weight_parameters() override;

  torch::Device device() const override { return options_.device(); }
  const torch::TensorOptions& options() const override { return options_; }

  bool supports_eplb() const override;

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override;
  void start_expert_weight_transfer(int32_t layer_id) override;
  void update_expert_weight(int32_t layer_id) override;
  bool last_prepare_expert_weight_ok(int32_t layer_id) const override;

  bool has_own_lm_head() const override;
  void rotate_context_projection(CausalLM& target) override;
  void share_lm_head(CausalLM& target) override;
  void share_embed_tokens(CausalLM& target) override;

  void tp_all_reduce(torch::Tensor& tensor);
  torch::Tensor tp_all_gather(const torch::Tensor& tensor, int64_t dim);
  torch::Tensor dp_all_gather(
      const torch::Tensor& tensor,
      const std::vector<int32_t>& execution_token_counts);
  void moe_tp_all_reduce(torch::Tensor& tensor);
  void moe_ep_all_reduce(torch::Tensor& tensor);
  void eplb_batch_isend_irecv(const pybind11::list& operation_types,
                              const pybind11::list& tensors,
                              const pybind11::list& remote_ranks);
  void eplb_wait_batch_isend_irecv();

  static PyCausalLM* active_instance();
  static void set_active_instance(PyCausalLM* py_causal_lm);

  pybind11::object& python_model() { return py_model_; }
  const pybind11::object& model_config() const { return model_config_; }
  const pybind11::object& parallel_config() const { return parallel_config_; }
  bool has_mega_moe() const;

 private:
  void call_draft_method(const char* method, CausalLM& target);

  torch::TensorOptions options_;

  ProcessGroup* tp_group_ = nullptr;
  ProcessGroup* dp_group_ = nullptr;
  ProcessGroup* moe_tp_group_ = nullptr;
  ProcessGroup* moe_ep_group_ = nullptr;
  ProcessGroup* eplb_group_ = nullptr;
#if defined(USE_NPU)
  std::shared_ptr<MegaMoeCommResource> mega_moe_comm_resource_;
#endif

  pybind11::object sampler_;
  pybind11::object greedy_sampler_;
  pybind11::object bias_sampler_;
  pybind11::object py_model_;
  pybind11::object model_config_;
  pybind11::object parallel_config_;
  std::unordered_map<int32_t, bool> last_prepare_expert_weight_ok_;
  c10::intrusive_ptr<c10d::Work> eplb_p2p_work_;

  static thread_local PyCausalLM* active_instance_;
};

}  // namespace xllm
