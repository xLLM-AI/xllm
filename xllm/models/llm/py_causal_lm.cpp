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

#include "models/llm/py_causal_lm.h"

#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>

#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_output.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/framework/parallel_state/parallel_topology.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/kernels/ops_api.h"
#include "core/kv_cache/layout/kpool_cache_policy.h"
#include "core/platform/platform.h"
#include "core/util/pybind_helper.h"
#include "core/util/utils.h"
#include "models/py_model_helper.h"

#if defined(USE_NPU)
#include "core/framework/parallel_state/mega_moe_comm_resource.h"
#include "core/framework/quantization/quant_args.h"
#endif

namespace py = pybind11;

namespace xllm {

PyCausalLM::PyCausalLM(const ModelContext& context,
                       std::string python_model_name)
    : options_(context.get_tensor_options()) {
  ensure_python_interpreter();

  const ModelArgs& model_args = context.get_model_args();
  const std::string& model_type = model_args.model_type();
  const torch::Device model_device = device();
  const ParallelArgs& parallel_args = context.get_parallel_args();
  tp_group_ = parallel_args.tp_group_;
  const int64_t cp_size = parallel_args.cp_size();
  const int64_t cp_rank = parallel_args.cp_rank();
  const int64_t layerwise_split_size = parallel_args.layerwise_split_size();
  int64_t layerwise_split_rank = 0;
  const int64_t kv_split_size = parallel_args.kv_split_size_effective();
  // tp_group_ and cp_group_ are already the final, orthogonally-split groups:
  // the collective communicator narrows tp_group_ to world/(dp*cp) and builds a
  // separate cp_group_ over the cp-strided ranks. Read each dimension from its
  // own group instead of carving CP back out of tp_group_. TP and CP are
  // orthogonal: a rank can shard both attention heads (TP) and sequence tokens
  // (CP) at once, so both dimensions may be > 1 simultaneously.
  const int64_t tp_size = (tp_group_ != nullptr) ? tp_group_->world_size() : 1;
  const int64_t tp_rank = (tp_group_ != nullptr) ? tp_group_->rank() : 0;
  dp_group_ = parallel_args.dp_local_process_group_;
  const int64_t dp_size = (dp_group_ != nullptr) ? dp_group_->world_size() : 1;
  const int64_t dp_rank = (dp_group_ != nullptr) ? dp_group_->rank() : 0;
  const int64_t ep_size = parallel_args.ep_size();
  int64_t ep_rank = 0;

  CHECK(parallel_args.moe_tp_group_ != nullptr);
  moe_tp_group_ = parallel_args.moe_tp_group_;
  if (ep_size > 1) {
    CHECK(parallel_args.moe_ep_group_ != nullptr);
    moe_ep_group_ = parallel_args.moe_ep_group_;
    ep_rank = moe_ep_group_->rank();
  }
  const int64_t moe_tp_size = moe_tp_group_->world_size();
  const int64_t moe_tp_rank = moe_tp_group_->rank();
  const EplbWorkerConfig& eplb_config = parallel_args.eplb_worker_config();
  if (eplb_config.enabled) {
    CHECK(parallel_args.eplb_group_ != nullptr)
        << "Python EPLB requires a dedicated EPLB process group.";
    eplb_group_ = parallel_args.eplb_group_;
    if (moe_ep_group_ != nullptr) {
      CHECK_EQ(eplb_group_->rank(), moe_ep_group_->rank())
          << "EPLB and MoE EP groups must use the same rank ordering.";
      CHECK_EQ(eplb_group_->world_size(), moe_ep_group_->world_size())
          << "EPLB and MoE EP groups must use the same world size.";
    }
  }

#if defined(USE_NPU)
  const auto& kernel_config = KernelConfig::get_instance();
  const auto& quant_method = context.get_quant_args().quant_method();
  const bool enable_glm_mega_moe =
      kernel_config.enable_mega_moe() && model_type == "glm_moe_dsa" &&
      ep_size > 1 && EPLBConfig::get_instance().expert_parallel_degree() == 2 &&
      !eplb_config.enabled;
  const bool enable_qwen3_5_mega_moe =
      kernel_config.enable_mega_moe() && is_qwen3_5_moe_family(model_type);
  const bool enable_v41_mega_moe =
      kernel_config.enable_mega_moe() && model_type == "deepseek_v41" &&
      !context.is_draft_engine() && model_device.is_privateuseone() &&
      Platform::is_ascend_a3() && moe_tp_size == 1 && ep_size > 1 &&
      ep_size == dp_size * tp_size && !eplb_config.enabled &&
      (quant_method == "ascend" || quant_method == kQuantMethodAscendInt4 ||
       quant_method == kQuantMethodAscendInt8);
  const bool enable_mega_moe =
      enable_glm_mega_moe || enable_qwen3_5_mega_moe || enable_v41_mega_moe;
  if (enable_mega_moe) {
    CHECK(kernel::has_mega_moe()) << "Python MegaMoE requires aclnnMegaMoe.";
    MegaMoeCommSpec comm_spec;
    comm_spec.group_name = moe_ep_group_->hccl_comm_name(/*init_comm=*/true);
    comm_spec.hccl_comm = moe_ep_group_->hccl_comm();
    comm_spec.ep_world_size = moe_ep_group_->world_size();
    comm_spec.device_index = model_device.index();
    const ModelBatchLimits& batch_limits = context.batch_limits();
    const int32_t num_decode_tokens_per_req =
        context.num_decode_tokens_per_req();
    if (enable_v41_mega_moe) {
      const int64_t max_tokens = std::max<int64_t>(
          batch_limits.max_tokens_per_batch,
          static_cast<int64_t>(batch_limits.max_seqs_per_batch) *
              num_decode_tokens_per_req);
      comm_spec.max_num_tokens_per_rank =
          util::align_up(max_tokens, tp_size) / tp_size;
    } else if (enable_qwen3_5_mega_moe) {
      comm_spec.max_num_tokens_per_rank = std::max<int64_t>(
          batch_limits.max_tokens_per_batch,
          static_cast<int64_t>(batch_limits.max_seqs_per_batch) *
              num_decode_tokens_per_req);
    } else {
      const int64_t max_seqs = batch_limits.max_seqs_per_batch;
      CHECK_GT(max_seqs, 0);
      // Graph pads before expanding speculative rows; eager pads each empty DP
      // rank.
      comm_spec.max_num_tokens_per_rank = std::max(
          util::align_up(max_seqs, dp_size) * num_decode_tokens_per_req,
          max_seqs * num_decode_tokens_per_req + dp_size - 1);
    }
    mega_moe_comm_resource_ =
        moe_ep_group_->acquire_mega_moe_comm_resource(comm_spec);
    CHECK(mega_moe_comm_resource_ != nullptr)
        << "Failed to acquire Python MegaMoE communication resource.";
  }
#endif

  py::gil_scoped_acquire gil;
  const bool is_v41 = is_deepseek_v41_family(model_type);
  const bool is_deepseek_v4 = model_type == "deepseek_v4" || is_v41;
  const bool needs_decode_tp_group =
      is_v41 && tp_size == 4 && Platform::is_npu() &&
      ExecutionConfig::get_instance().enable_graph();
  const bool needs_engram_tp =
      tp_size > 1 && model_type == "deepseek_v41" &&
      model_device.is_privateuseone() &&
      !model_args.engram_layer_ids().empty() &&
      ModelConfig::get_instance().enable_engram_host_offload();
  const bool needs_python_process_group =
      !is_deepseek_v4 || needs_decode_tp_group || dp_size > 1 || cp_size > 1 ||
      needs_engram_tp;
  if (needs_python_process_group) {
    const py::object init_group =
        py::module_::import(/*name=*/"xllm.python.distributed")
            .attr(/*key=*/"init_process_group");
    CHECK(!parallel_args.python_rendezvous_host_.empty());
    CHECK_GT(parallel_args.python_rendezvous_port_, 0);
    const int32_t global_rank = parallel_args.rank();
    const int32_t global_world_size = parallel_args.world_size();
    const std::string device_name = c10::str(model_device);
    const auto init_process_group = [&](const char* group_name,
                                        int64_t rank,
                                        int64_t size,
                                        std::optional<int64_t> stride =
                                            std::nullopt) {
      init_group(group_name,
                 parallel_args.python_rendezvous_host_,
                 parallel_args.python_rendezvous_port_,
                 rank,
                 size,
                 device_name,
                 global_rank,
                 global_world_size,
                 stride);
    };
    if ((!is_deepseek_v4 && tp_size > 1) || needs_decode_tp_group) {
      init_process_group(/*group_name=*/"tp", tp_rank, tp_size);
    }
    if (needs_engram_tp) {
      init_process_group(/*group_name=*/"engram_tp", tp_rank, tp_size);
    }
    if (dp_size > 1) {
      init_process_group(/*group_name=*/"dp", dp_rank, dp_size);
    }
    if (!is_deepseek_v4 && moe_tp_size > 1) {
      init_process_group(/*group_name=*/"moe_tp", moe_tp_rank, moe_tp_size);
    }
    if (!is_deepseek_v4 && ep_size > 1) {
      init_process_group(/*group_name=*/"moe_ep", ep_rank, ep_size);
    }
    if (cp_size > 1) {
      init_process_group(/*group_name=*/"cp", cp_rank, cp_size, tp_size);
    }
    if (!is_deepseek_v4 && (cp_size == 1 || is_glm5_2_family(model_type)) &&
        kv_split_size > 1) {
      const parallel_state::ParallelTopology dcp_topology(global_rank,
                                                          global_world_size,
                                                          dp_size,
                                                          ep_size,
                                                          cp_size,
                                                          kv_split_size);
      const auto& dcp = dcp_topology.dcp();
      init_process_group(
          /*group_name=*/"dcp",
          dcp.rank,
          kv_split_size,
          dcp.ranks[1] - dcp.ranks[0]);
    }
    if (!is_deepseek_v4 && layerwise_split_size > 1) {
      layerwise_split_rank = tp_rank % layerwise_split_size;
      init_process_group(
          /*group_name=*/"layerwise",
          layerwise_split_rank,
          layerwise_split_size);
    }
  }
  const std::string& configured_name =
      python_model_name.empty() ? model_type : python_model_name;
  const std::string module_name =
      configured_name.empty() ? "Qwen3ForCausalLM" : configured_name;
  py::module_ registry = py::module_::import("xllm.python.registry");
  py::dict model_config;
  PyDictVisitor model_visitor(model_config);
  visit_properties(model_args, model_visitor);
  model_config.attr(/*key=*/"pop")(/*key=*/"max_concurrent_prefills_per_dp");
  model_config["dtype"] = options_.dtype().toScalarType();
  model_config["model_path"] = context.get_model_path();
  model_config["requires_kpool_tail_cache"] =
      uses_compressed_kpool_tail_cache(model_args);
  py::dict parallel_config;
  parallel_config["world_size"] = parallel_args.world_size();
  parallel_config["tp_size"] = tp_size;
  parallel_config["tp_rank"] = tp_rank;
  parallel_config["dp_size"] = dp_size;
  parallel_config["dp_rank"] = dp_rank;
  parallel_config["cp_size"] = cp_size;
  parallel_config["cp_rank"] = cp_rank;
  parallel_config["ep_size"] = ep_size;
  parallel_config["ep_rank"] = ep_rank;
  parallel_config["moe_tp_size"] = moe_tp_size;
  parallel_config["moe_tp_rank"] = moe_tp_rank;
  parallel_config["kv_split_size"] = kv_split_size;
  parallel_config["kv_split_rank"] = parallel_args.kv_split_rank();
  parallel_config["layerwise_split_size"] = layerwise_split_size;
  parallel_config["layerwise_split_rank"] = layerwise_split_rank;
  py::dict constructor_config = model_config.attr(/*key=*/"copy")();
  constructor_config["num_speculative_tokens"] =
      context.num_speculative_tokens();
  constructor_config["enable_engram_host_offload"] =
      ModelConfig::get_instance().enable_engram_host_offload();
  constructor_config["enable_dsa_multi_stream"] =
      context.enable_dsa_multi_stream();
  constructor_config["enable_eplb"] = eplb_config.enabled;
  constructor_config["enable_attn_dp_weight_sharding"] =
      context.enable_attn_dp_weight_sharding();
#if defined(USE_NPU)
  const auto& flash_comm1_options = context.get_flash_comm1_options();
  constructor_config["enable_flashcomm1"] =
      flash_comm1_options.enable_flashcomm1;
  constructor_config["flashcomm1_min_prefill_tokens"] =
      flash_comm1_options.min_prefill_tokens;
  constructor_config["enable_mmrs_fusion"] =
      flash_comm1_options.enable_mmrs_fusion;
  constructor_config["mmrs_comm_mode"] = flash_comm1_options.mmrs_comm_mode;
  constructor_config["enable_fused_mc2"] = kernel_config.enable_fused_mc2() > 0;
  if (is_v41 && kernel_config.enable_fused_mc2() == 1 &&
      parallel_args.mc2_group_ != nullptr) {
    constructor_config["v41_mc2_comm_name"] =
        parallel_args.mc2_group_->hccl_comm_name(/*init_comm=*/false);
  }
  if (is_glm5_next_target_model_type(model_type)) {
    parallel_config["expert_parallel_degree"] =
        EPLBConfig::get_instance().expert_parallel_degree();
  }
  if (mega_moe_comm_resource_ != nullptr) {
    constructor_config["enable_mega_moe"] = true;
    constructor_config["mega_moe_context"] =
        mega_moe_comm_resource_->context_tensor();
    constructor_config["mega_moe_ccl_buffer_size"] =
        mega_moe_comm_resource_->ccl_buffer_size();
    constructor_config["mega_moe_num_max_tokens_per_rank"] =
        mega_moe_comm_resource_->max_num_tokens_per_rank();
  }
#endif
  py_model_ = registry.attr(/*key=*/"get_model_class")(module_name)(
      constructor_config, parallel_config, model_device);
  if (model_type == "deepseek_v4" && !context.is_draft_engine() &&
      context.num_speculative_tokens() > 0) {
    py_model_.attr(/*key=*/"model").attr(/*key=*/"capture_pre_hc_head") = true;
  }
  if (uses_deepseek_v4_cache_layout(model_type)) {
    model_config["cache_history_ratios"] = context.cache_history_ratios();
  }
  model_config_ = std::move(model_config);
  parallel_config_ = std::move(parallel_config);
  py_model_.attr(/*key=*/"eval")();
}

PyCausalLM::~PyCausalLM() {
  clear_python_object(sampler_);
  clear_python_object(greedy_sampler_);
  clear_python_object(bias_sampler_);
  clear_python_object(py_model_);
  clear_python_object(model_config_);
  clear_python_object(parallel_config_);
}

bool PyCausalLM::has_mega_moe() const {
#if defined(USE_NPU)
  return mega_moe_comm_resource_ != nullptr;
#else
  return false;
#endif
}

std::vector<torch::Tensor> PyCausalLM::weight_parameters() {
  py::gil_scoped_acquire gil;
  return py::list(py_model_.attr("parameters")())
      .cast<std::vector<torch::Tensor>>();
}

void PyCausalLM::load_model(std::unique_ptr<ModelLoader> loader) {
  const auto& state_dicts = loader->get_state_dicts();
  load_d2t(state_dicts);
  py::gil_scoped_acquire gil;
  ensure_xllm_weight_loader_module();

  py::list py_state_dicts;
  for (const auto& sd : state_dicts) {
    py_state_dicts.append(
        py::cast(PyStateDict(sd.get()), py::return_value_policy::move));
  }

  py_model_.attr(/*key=*/"load_weights")(py_state_dicts);
}

ModelOutput PyCausalLM::forward(const torch::Tensor& tokens,
                                const torch::Tensor& positions,
                                std::vector<KVCache>& kv_caches,
                                const ModelParams& parameters) {
  LOG(FATAL) << "PyCausalLM::forward() must not be called directly. "
             << "Python model forward goes through PyExecutorImpl.";
  return ModelOutput(torch::Tensor());
}

torch::Tensor PyCausalLM::pooler(const torch::Tensor& hidden_states,
                                 const torch::Tensor& selected_idxes) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (py::hasattr(py_model_, "pooler")) {
    return py_model_
        .attr("pooler")(hidden_states, optional_tensor(selected_idxes))
        .cast<torch::Tensor>();
  }
  return CausalLM::pooler(hidden_states, selected_idxes);
}

torch::Tensor PyCausalLM::logits(const torch::Tensor& hidden_states,
                                 const torch::Tensor& seleted_idxes) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  py::object selected = optional_tensor(seleted_idxes);
  py::object out = py_model_.attr("compute_logits")(hidden_states, selected);
  return out.cast<torch::Tensor>();
}

torch::Tensor PyCausalLM::logits(const torch::Tensor& hidden_states,
                                 const torch::Tensor& seleted_idxes,
                                 torch::Tensor& out_hidden) {
  torch::NoGradGuard no_grad;
  // Select the draft's hidden rows once and reuse the two-argument
  // projection path, avoiding a second Python-side index_select.
  if (seleted_idxes.defined() && seleted_idxes.numel() > 0) {
    const auto idxes = seleted_idxes.to(
        torch::dtype(torch::kLong).device(hidden_states.device()));
    out_hidden = hidden_states.index_select(/*dim=*/0, idxes);
    return logits(out_hidden, /*seleted_idxes=*/torch::Tensor());
  }
  out_hidden = hidden_states;
  return logits(hidden_states, seleted_idxes);
}

DFlash2CandidateOutput PyCausalLM::dflash2_candidates(
    const torch::Tensor& hidden_states,
    const torch::Tensor& unary_logits,
    const torch::Tensor& anchor_token_ids) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  py::object output = py_model_.attr("dflash2_candidates")(
      hidden_states, unary_logits, anchor_token_ids);
  CHECK(py::isinstance<py::tuple>(output))
      << "Python DFlash2 candidate output must be a tuple";
  py::tuple tensors = output.cast<py::tuple>();
  CHECK_EQ(tensors.size(), 2)
      << "Python DFlash2 candidate output must contain ids and edge logits";

  DFlash2CandidateOutput candidates;
  candidates.candidate_ids = tensors[0].cast<torch::Tensor>();
  candidates.edge_logits = tensors[1].cast<torch::Tensor>();
  return candidates;
}

void PyCausalLM::bind_sampling(const py::object& executor) {
  sampler_ = executor.attr(/*key=*/"sample");
  greedy_sampler_ = executor.attr(/*key=*/"greedy_sample");
  bias_sampler_ = executor.attr(/*key=*/"greedy_sample_with_bias");
}

SampleOutput PyCausalLM::sample(torch::Tensor& logits,
                                const SamplingParameters& params,
                                const torch::Tensor& draft,
                                const torch::Tensor& proposal) {
  if (!draft.defined() && params.logprobs() &&
      ModelConfig::get_instance().enable_qwen3_reranker()) {
    return xllm::sample(logits, params);
  }
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  auto view = py::cast(&params, py::return_value_policy::reference);
  return sampler_(
             logits, view, optional_tensor(draft), optional_tensor(proposal))
      .cast<SampleOutput>();
}

bool PyCausalLM::can_sample_greedy(const SamplingParameters& params) {
  return params.is_all_greedy() && !params.is_embeddings() &&
         !params.logits_bias().defined() &&
         !params.frequency_penalties().defined() &&
         !params.repetition_penalties().defined() &&
         !params.filter_bitmask().defined() && !params.bad_words().defined();
}

torch::Tensor PyCausalLM::greedy_sample(const torch::Tensor& hidden,
                                        const SamplingParameters& params,
                                        const torch::Tensor& draft) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  set_active_instance(this);
  py::object min_tokens = py::none();
  if (params.min_token_ids().defined()) {
    min_tokens =
        py::make_tuple(params.min_token_ids(), params.min_tokens_remaining());
  }
  return greedy_sampler_(hidden, optional_tensor(draft), min_tokens)
      .cast<torch::Tensor>();
}

torch::Tensor PyCausalLM::greedy_sample_with_bias(
    const torch::Tensor& logits,
    const torch::Tensor& previous) {
  if (!bias_sampler_ || bias_sampler_.is_none()) {
    return {};
  }
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  return tensor_from_python(bias_sampler_(logits, previous));
}

torch::Tensor PyCausalLM::dspark_markov_bias(
    const torch::Tensor& previous_token_ids) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  return py_model_.attr(/*key=*/"markov_bias")(previous_token_ids)
      .cast<torch::Tensor>();
}

bool PyCausalLM::supports_eplb() const {
  py::gil_scoped_acquire gil;
  return py::hasattr(py_model_, "prepare_expert_weight") &&
         py::hasattr(py_model_, "update_expert_weight");
}

void PyCausalLM::prepare_expert_weight(int32_t layer_id,
                                       const std::vector<int32_t>& expert_ids) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "prepare_expert_weight")) {
    last_prepare_expert_weight_ok_[layer_id] = true;
    return;
  }
  const bool prepare_ok =
      py_model_.attr("prepare_expert_weight")(layer_id, expert_ids)
          .cast<bool>();
  last_prepare_expert_weight_ok_[layer_id] = prepare_ok;
}

void PyCausalLM::start_expert_weight_transfer(int32_t layer_id) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "start_expert_weight_transfer")) {
    return;
  }
  set_active_instance(this);
  py_model_.attr("start_expert_weight_transfer")(layer_id);
}

void PyCausalLM::update_expert_weight(int32_t layer_id) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "update_expert_weight")) {
    return;
  }
  set_active_instance(this);
  py_model_.attr("update_expert_weight")(layer_id);
}

bool PyCausalLM::last_prepare_expert_weight_ok(int32_t layer_id) const {
  const auto result = last_prepare_expert_weight_ok_.find(layer_id);
  return result == last_prepare_expert_weight_ok_.end() || result->second;
}

thread_local PyCausalLM* PyCausalLM::active_instance_ = nullptr;

PyCausalLM* PyCausalLM::active_instance() { return active_instance_; }

void PyCausalLM::set_active_instance(PyCausalLM* py_causal_lm) {
  active_instance_ = py_causal_lm;
}

void PyCausalLM::tp_all_reduce(torch::Tensor& tensor) {
  if (tp_group_ != nullptr) {
    tp_group_->allreduce(tensor);
  }
}

torch::Tensor PyCausalLM::tp_all_gather(const torch::Tensor& tensor,
                                        int64_t dim) {
  if (tp_group_ == nullptr) {
    return tensor;
  }
  const int64_t ndim = tensor.dim();
  if (dim < 0) {
    dim += ndim;
  }
  CHECK(dim >= 0 && dim < ndim)
      << "tensor-parallel gather dimension out of range: " << dim;
  auto gathered = tp_group_->allgather_base_sync(tensor);
  if (dim != 0) {
    gathered = gathered.movedim(/*source=*/0, dim);
  }
  return gathered.flatten(dim, dim + 1).contiguous();
}

torch::Tensor PyCausalLM::dp_all_gather(
    const torch::Tensor& tensor,
    const std::vector<int32_t>& execution_token_counts) {
  return parallel_state::gather(tensor, dp_group_, execution_token_counts);
}

void PyCausalLM::moe_tp_all_reduce(torch::Tensor& tensor) {
  if (moe_tp_group_ != nullptr) {
    moe_tp_group_->allreduce(tensor);
  }
}

void PyCausalLM::moe_ep_all_reduce(torch::Tensor& tensor) {
  if (moe_ep_group_ != nullptr) {
    moe_ep_group_->allreduce(tensor);
  }
}

void PyCausalLM::eplb_batch_isend_irecv(const py::list& operation_types,
                                        const py::list& tensors,
                                        const py::list& remote_ranks) {
  CHECK_EQ(operation_types.size(), tensors.size())
      << "EPLB P2P operation types and tensors must align.";
  CHECK_EQ(operation_types.size(), remote_ranks.size())
      << "EPLB P2P operation types and remote ranks must align.";
  if (tensors.size() == 0) {
    return;
  }
  CHECK(eplb_group_ != nullptr)
      << "EPLB P2P transfer requires a dedicated EPLB process group.";
#if defined(USE_NPU)
  CHECK(eplb_p2p_work_ == nullptr) << "EPLB P2P transfer is already in flight.";
  std::vector<std::string> native_operation_types =
      operation_types.cast<std::vector<std::string>>();
  std::vector<torch::Tensor> native_tensors =
      tensors.cast<std::vector<torch::Tensor>>();
  std::vector<int64_t> native_remote_ranks =
      remote_ranks.cast<std::vector<int64_t>>();
  eplb_p2p_work_ = eplb_group_->batch_isend_irecv(
      native_operation_types, native_tensors, native_remote_ranks);
  CHECK(eplb_p2p_work_ != nullptr)
      << "EPLB P2P transfer returned no work handle.";
#else
  LOG(FATAL) << "EPLB P2P transfer is supported only on NPU.";
#endif
}

void PyCausalLM::eplb_wait_batch_isend_irecv() {
#if defined(USE_NPU)
  if (eplb_p2p_work_ == nullptr) {
    return;
  }
  CHECK(eplb_p2p_work_->wait()) << "EPLB P2P transfer failed.";
  eplb_p2p_work_.reset();
#else
  LOG(FATAL) << "EPLB P2P transfer is supported only on NPU.";
#endif
}

bool PyCausalLM::has_own_lm_head() const {
  py::gil_scoped_acquire gil;
  return !py_model_.attr(/*key=*/"lm_head").is_none();
}

void PyCausalLM::rotate_context_projection(CausalLM& target) {
  call_draft_method(/*method=*/"rotate_context_projection", target);
}

void PyCausalLM::share_lm_head(CausalLM& target) {
  call_draft_method(/*method=*/"share_lm_head", target);
}

void PyCausalLM::share_embed_tokens(CausalLM& target) {
  call_draft_method(/*method=*/"share_embed_tokens", target);
}

void PyCausalLM::call_draft_method(const char* method, CausalLM& target) {
  auto* target_model = dynamic_cast<PyCausalLM*>(&target);
  if (target_model == nullptr) {
    LOG(WARNING) << "Cannot " << method << " with a native target.";
    return;
  }
  py::gil_scoped_acquire gil;
  py_model_.attr(method)(target_model->py_model_);
}

}  // namespace xllm
