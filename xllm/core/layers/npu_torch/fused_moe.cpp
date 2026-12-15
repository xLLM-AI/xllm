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

#include "fused_moe.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef TORCH_HIGHER_THAN_PTA6
#include <torch_npu/csrc/aten/CustomFunctions.h>
#else
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#endif
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include "core/framework/model/model_type.h"
#include "framework/config/eplb_config.h"
#include "framework/config/kernel_config.h"
#include "framework/config/scheduler_config.h"
#include "framework/parallel_state/mega_moe_comm_resource.h"
#include "framework/parallel_state/parallel_state.h"
#include "kernels/ops_api.h"
#include "layers/common/dp_utils.h"
#include "layers/npu_torch/deepseek_v4_eplb_load_utils.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "util/utils.h"

namespace xllm {
namespace layer {

namespace dsv4_eplb {

void stage_resident_expert_slots(const torch::Tensor& source,
                                 torch::Tensor& pending,
                                 const std::vector<int32_t>& source_slots) {
  std::vector<int32_t> changed_slots(source_slots.size());
  std::iota(changed_slots.begin(), changed_slots.end(), 0);
  stage_resident_expert_slots(source, pending, source_slots, changed_slots);
}

void stage_resident_expert_slots(const torch::Tensor& source,
                                 torch::Tensor& pending,
                                 const std::vector<int32_t>& source_slots,
                                 const std::vector<int32_t>& changed_slots) {
  CHECK(source.defined());
  CHECK(pending.defined());
  CHECK_EQ(source.sizes(), pending.sizes());
  CHECK_GT(source.dim(), 0);
  CHECK_EQ(source.size(0), static_cast<int64_t>(source_slots.size()));
  for (int32_t destination_slot : changed_slots) {
    CHECK_GE(destination_slot, 0);
    CHECK_LT(destination_slot, static_cast<int32_t>(source_slots.size()));
    const int32_t source_slot =
        source_slots[static_cast<size_t>(destination_slot)];
    if (source_slot < 0) {
      continue;
    }
    CHECK_LT(source_slot, source.size(0));
    pending[destination_slot].copy_(source[source_slot]);
  }
}

bool should_activate_full_expert_tensor(int64_t changed_slots,
                                        int64_t total_slots) {
  CHECK_GE(changed_slots, 0);
  CHECK_GE(total_slots, 0);
  CHECK_LE(changed_slots, total_slots);
  return total_slots > 0 && changed_slots >= (total_slots + 1) / 2;
}

void activate_expert_slots(torch::Tensor& active,
                           const torch::Tensor& pending,
                           const std::vector<int32_t>& changed_slots,
                           bool activate_full_tensor) {
  CHECK(active.defined());
  CHECK(pending.defined());
  CHECK_EQ(active.sizes(), pending.sizes());
  CHECK_GT(active.dim(), 0);
  if (activate_full_tensor) {
    active.copy_(pending);
    return;
  }
  for (int32_t slot : changed_slots) {
    CHECK_GE(slot, 0);
    CHECK_LT(slot, active.size(0));
    active[slot].copy_(pending[slot]);
  }
}

}  // namespace dsv4_eplb

namespace {

// Normalize dp_global_token_nums for MoE collectives. Under dp>1 an empty
// dp_rank is padded with a single fake token by worker_impl (see the empty
// shard padding path in WorkerImpl::execute_model) but dp_global_token_nums
// still reports 0 for that rank. Passing this list into
// parallel_state::gather (an allgather_base) would fail
// CHECK_EQ(local_rows, token_num_list[rank]) on the padded rank. All ranks
// apply the same 0->1 normalization so the token list stays consistent across
// the DP group; the fake row is later dropped by the per-rank slice back.
std::vector<int32_t> make_moe_dp_token_nums(
    const std::vector<int32_t>& dp_global_token_nums) {
  std::vector<int32_t> normalized = dp_global_token_nums;
  for (int32_t& token_num : normalized) {
    if (token_num == 0) {
      token_num = 1;
    }
  }
  return normalized;
}

constexpr int64_t kMegaMoeMaxTokens = 4096;

// Generic local tensor helpers.
torch::Tensor get_tensor_with_weight_suffix(const StateDict& state_dict,
                                            const std::string& tensor_name) {
  auto tensor = state_dict.get_tensor(tensor_name);
  if (!tensor.defined()) {
    tensor = state_dict.get_tensor(tensor_name + ".weight");
  }
  return tensor;
}

torch::Tensor slice_expert_weights(const torch::Tensor& weight,
                                   int64_t start_expert_id,
                                   int64_t num_experts_per_rank) {
  return weight
      .slice(0, start_expert_id, start_expert_id + num_experts_per_rank)
      .contiguous();
}

std::optional<std::string> resolve_moe_quant_method(
    const QuantArgs& quant_args,
    const StateDict& state_dict) {
  // resolve quant type by first expert.
  static const std::vector<std::vector<std::string>> kExpertPrefixGroups = {
      {"experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"},
      {"experts.0.w1", "experts.0.w3", "experts.0.w2"}};
  std::optional<std::string> first_quant;
  for (const auto& local_prefix_group : kExpertPrefixGroups) {
    if (auto quant = quant_args.get_quant_method_from_prefixes(
            state_dict.prefix(), local_prefix_group);
        quant.has_value()) {
      if (!first_quant.has_value()) {
        first_quant = quant;
      } else {
        CHECK_EQ(first_quant.value(), quant.value())
            << "Experts have different quant type in same layer: "
            << first_quant.value() << " vs " << quant.value();
      }
    }
  }
  if (!first_quant.has_value()) {
    const auto quantize_type = to_lower_copy(quant_args.quantize_type());
    if (quantize_type == "w4a8_dynamic") {
      first_quant = quantize_type;
    }
  }
  return first_quant;
}

bool is_w4a8_dynamic_quant_method(
    const std::optional<std::string>& quant_method) {
  return quant_method.has_value() && quant_method.value() == "w4a8_dynamic";
}

bool is_supported_dynamic_moe_quant_method(
    const std::optional<std::string>& quant_method) {
  return is_w8a8_dynamic_quant(quant_method) ||
         is_w4a8_dynamic_quant_method(quant_method);
}

bool has_effective_swiglu_limit(double swiglu_limit) {
  return std::isfinite(swiglu_limit) && swiglu_limit > 0.0 &&
         swiglu_limit < 1000000.0;
}

torch::ScalarType dynamic_quant_supported_dtype(
    torch::ScalarType preferred_dtype) {
  return (preferred_dtype == torch::kFloat16 ||
          preferred_dtype == torch::kBFloat16)
             ? preferred_dtype
             : torch::kBFloat16;
}

void apply_ds_v4_dequant_swiglu_quant_v2_params(
    xllm::kernel::DequantSwigluQuantParams& params,
    double swiglu_limit) {
  if (!has_effective_swiglu_limit(swiglu_limit)) {
    return;
  }
  params.swiglu_mode = 1;
  params.clamp_limit = swiglu_limit;
  params.glu_alpha = 1.0;
  params.glu_bias = 0.0;
}

torch::Tensor convert_fp32_scale_to_int64(const torch::Tensor& scale) {
  return scale.to(torch::kFloat32).view(torch::kInt32).to(torch::kInt64);
}

int64_t get_tensor_npu_format(const torch::Tensor& tensor) {
#ifdef TORCH_HIGHER_THAN_PTA6
  return at_npu::native::get_npu_format(tensor);
#else
  return at_npu::native::NPUNativeFunctions::get_npu_format(tensor);
#endif
}

torch::Tensor npu_format_cast(const torch::Tensor& tensor, int64_t format) {
#ifdef TORCH_HIGHER_THAN_PTA6
  return at_npu::native::npu_format_cast(tensor, format);
#else
  return at_npu::native::NPUNativeFunctions::npu_format_cast(tensor, format);
#endif
}

torch::Tensor empty_with_matching_npu_format(const torch::Tensor& tensor) {
  if (tensor.device().is_cpu()) {
    return torch::empty_like(tensor);
  }
  return at_npu::native::empty_with_format(
      tensor.sizes(), tensor.options(), get_tensor_npu_format(tensor));
}

dsv4_eplb::StagingBufferKey staging_buffer_key(const torch::Tensor& tensor,
                                               int64_t npu_format) {
  return {/*numel=*/tensor.numel(),
          /*scalar_type=*/static_cast<int32_t>(tensor.scalar_type()),
          /*npu_format=*/npu_format};
}

bool has_private_npu_format(const torch::Tensor& tensor) {
  return !tensor.device().is_cpu() &&
         get_tensor_npu_format(tensor) != ACL_FORMAT_ND;
}

struct EplbStagingReservation {
  int64_t storage_bytes = 0;
  std::vector<torch::Tensor> tensors;
};

std::mutex& eplb_staging_reservation_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<int32_t, EplbStagingReservation>&
eplb_staging_reservations() {
  static std::unordered_map<int32_t, EplbStagingReservation> reservations;
  return reservations;
}

torch::Tensor take_eplb_staging_tensor(const torch::Tensor& reference,
                                       int64_t npu_format) {
  if (!reference.device().is_cpu() && reference.device().index() >= 0) {
    const int32_t device_index =
        static_cast<int32_t>(reference.device().index());
    std::lock_guard<std::mutex> lock(eplb_staging_reservation_mutex());
    auto& tensors = eplb_staging_reservations()[device_index].tensors;
    const auto iter = std::find_if(
        tensors.begin(), tensors.end(), [&](const torch::Tensor& candidate) {
          return candidate.defined() &&
                 candidate.device() == reference.device() &&
                 candidate.scalar_type() == reference.scalar_type() &&
                 candidate.numel() == reference.numel() &&
                 get_tensor_npu_format(candidate) == npu_format;
        });
    if (iter != tensors.end()) {
      torch::Tensor staging_tensor = std::move(*iter);
      tensors.erase(iter);
      return staging_tensor.view(reference.sizes());
    }
  }
  if (reference.device().is_cpu()) {
    return torch::empty_like(reference);
  }
  return at_npu::native::empty_with_format(
      reference.sizes(), reference.options(), npu_format);
}

void recycle_eplb_staging_tensors(
    const torch::Device& device,
    std::unordered_map<std::string, torch::Tensor>& staging_tensors) {
  if (device.is_cpu() || device.index() < 0 || staging_tensors.empty()) {
    return;
  }
  const int32_t device_index = static_cast<int32_t>(device.index());
  std::lock_guard<std::mutex> lock(eplb_staging_reservation_mutex());
  auto& tensors = eplb_staging_reservations()[device_index].tensors;
  tensors.reserve(tensors.size() + staging_tensors.size());
  for (auto& [tensor_name, tensor] : staging_tensors) {
    (void)tensor_name;
    if (tensor.defined()) {
      tensors.emplace_back(std::move(tensor));
    }
  }
}

void empty_cache_for_tensor(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.device().is_cpu() ||
      tensor.device().index() < 0) {
    return;
  }
  xllm::Device::empty_cache(static_cast<int32_t>(tensor.device().index()));
}

bool maybe_trans_nz(torch::Tensor& weight) {
  if (weight.device().is_cpu() ||
      get_tensor_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ) {
    return false;
  }
  weight.set_data(npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ));
  empty_cache_for_tensor(weight);
  return true;
}

void ensure_contiguous_for_fused_mc2(torch::Tensor& weight) {
  if (weight.is_contiguous()) {
    return;
  }
  weight.set_data(weight.contiguous());
  empty_cache_for_tensor(weight);
}

bool should_apply_shared_expert_gate(
    const torch::nn::Linear& shared_expert_gate,
    bool is_deepseek_v4,
    bool shared_expert_gate_is_loaded) {
  if (!shared_expert_gate) {
    return false;
  }
  if (is_deepseek_v4) {
    return shared_expert_gate_is_loaded;
  }
  return true;
}

bool has_w_style_shared_expert_weights(const StateDict& state_dict) {
  static const std::vector<std::string> kSharedExpertWeightPrefixes = {
      "w1.", "w2.", "w3."};
  for (const auto& item : state_dict) {
    const std::string& name = item.first;
    for (const std::string& prefix : kSharedExpertWeightPrefixes) {
      if (name.rfind(prefix, 0) == 0) {
        return true;
      }
    }
  }
  return false;
}

torch::Tensor expert_weight_prefix(torch::Tensor& weight,
                                   int64_t checkpoint_expert_count) {
  CHECK(weight.defined());
  CHECK_GT(weight.dim(), 0);
  CHECK_GE(weight.size(0), checkpoint_expert_count);
  return weight.narrow(/*dim=*/0, /*start=*/0, checkpoint_expert_count);
}

// Qwen3.5-MoE fused checkpoint fallback helpers.
bool load_fused_gate_up_fallback(const StateDict& state_dict,
                                 int64_t rank,
                                 int64_t world_size,
                                 int64_t start_expert_id,
                                 int64_t num_experts_per_rank,
                                 torch::Tensor& w13) {
  auto fused_gate_up =
      get_tensor_with_weight_suffix(state_dict, "gate_up_proj");
  if (!fused_gate_up.defined()) {
    return false;
  }

  if (world_size > 1) {
    CHECK_EQ(fused_gate_up.size(1) % 2, 0)
        << "gate_up_proj dim1 must be even, got " << fused_gate_up.size(1);
    const int64_t full_intermediate = fused_gate_up.size(1) / 2;
    CHECK_EQ(full_intermediate % world_size, 0)
        << "gate_up_proj intermediate dim is not divisible by world_size";
    const int64_t inter_shard = full_intermediate / world_size;

    auto gate_full = fused_gate_up.slice(1, 0, full_intermediate);
    auto up_full =
        fused_gate_up.slice(1, full_intermediate, full_intermediate * 2);
    auto gate_shard =
        gate_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    auto up_shard =
        up_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    fused_gate_up = torch::cat({gate_shard, up_shard}, 1);
  }

  auto gate_up_slice = slice_expert_weights(
      fused_gate_up, start_expert_id, num_experts_per_rank);
  torch::Tensor load_target = expert_weight_prefix(w13, num_experts_per_rank);
  CHECK_EQ(load_target.sizes(), gate_up_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.gate_up_proj";
  load_target.copy_(gate_up_slice);
  return true;
}

bool load_fused_down_fallback(const StateDict& state_dict,
                              int64_t rank,
                              int64_t world_size,
                              int64_t start_expert_id,
                              int64_t num_experts_per_rank,
                              torch::Tensor& w2) {
  auto fused_down = get_tensor_with_weight_suffix(state_dict, "down_proj");
  if (!fused_down.defined()) {
    return false;
  }

  if (world_size > 1) {
    CHECK_EQ(fused_down.size(2) % world_size, 0)
        << "down_proj dim2 is not divisible by world_size";
    const int64_t down_shard = fused_down.size(2) / world_size;
    fused_down =
        fused_down.slice(2, rank * down_shard, (rank + 1) * down_shard);
  }

  auto down_slice =
      slice_expert_weights(fused_down, start_expert_id, num_experts_per_rank);
  torch::Tensor load_target = expert_weight_prefix(w2, num_experts_per_rank);
  CHECK_EQ(load_target.sizes(), down_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.down_proj";
  load_target.copy_(down_slice);
  return true;
}

bool load_fused_up_scale_fallback(const StateDict& state_dict,
                                  int64_t rank,
                                  int64_t world_size,
                                  int64_t start_expert_id,
                                  int64_t num_experts_per_rank,
                                  torch::Tensor& w13_scale) {
  auto fused_gate_up_scale = state_dict.get_tensor("gate_up_proj.weight_scale");
  if (!fused_gate_up_scale.defined()) {
    return false;
  }

  if (world_size > 1) {
    CHECK_GE(fused_gate_up_scale.dim(), 2)
        << "gate_up_proj.weight_scale dim must be >= 2, got "
        << fused_gate_up_scale.dim();
    CHECK_EQ(fused_gate_up_scale.size(1) % 2, 0)
        << "gate_up_proj.weight_scale dim1 must be even, got "
        << fused_gate_up_scale.size(1);
    const int64_t full_intermediate = fused_gate_up_scale.size(1) / 2;
    CHECK_EQ(full_intermediate % world_size, 0)
        << "gate_up_proj.weight_scale intermediate dim is not divisible by "
           "world_size";
    const int64_t inter_shard = full_intermediate / world_size;

    auto gate_full = fused_gate_up_scale.slice(1, 0, full_intermediate);
    auto up_full =
        fused_gate_up_scale.slice(1, full_intermediate, full_intermediate * 2);
    auto gate_shard =
        gate_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    auto up_shard =
        up_full.slice(1, rank * inter_shard, (rank + 1) * inter_shard);
    fused_gate_up_scale = torch::cat({gate_shard, up_shard}, 1);
  }

  auto gate_up_scale_slice = slice_expert_weights(
      fused_gate_up_scale, start_expert_id, num_experts_per_rank);
  torch::Tensor load_target =
      expert_weight_prefix(w13_scale, num_experts_per_rank);
  if (gate_up_scale_slice.sizes() != load_target.sizes() &&
      gate_up_scale_slice.numel() == load_target.numel()) {
    gate_up_scale_slice = gate_up_scale_slice.reshape(load_target.sizes());
  }
  CHECK_EQ(load_target.sizes(), gate_up_scale_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.gate_up_proj.weight_scale";
  load_target.copy_(gate_up_scale_slice);
  return true;
}

bool load_fused_down_scale_fallback(const StateDict& state_dict,
                                    int64_t start_expert_id,
                                    int64_t num_experts_per_rank,
                                    torch::Tensor& w2_scale) {
  auto fused_down_scale = state_dict.get_tensor("down_proj.weight_scale");
  if (!fused_down_scale.defined()) {
    return false;
  }

  auto down_scale_slice = slice_expert_weights(
      fused_down_scale, start_expert_id, num_experts_per_rank);
  torch::Tensor load_target =
      expert_weight_prefix(w2_scale, num_experts_per_rank);
  if (down_scale_slice.sizes() != load_target.sizes() &&
      down_scale_slice.numel() == load_target.numel()) {
    down_scale_slice = down_scale_slice.reshape(load_target.sizes());
  }
  CHECK_EQ(load_target.sizes(), down_scale_slice.sizes())
      << "weight size mismatch for " << state_dict.prefix()
      << "experts.down_proj.weight_scale";
  load_target.copy_(down_scale_slice);
  return true;
}

}  // namespace

namespace dsv4_eplb {

void update_dispatch_scale_slots(const torch::Tensor& source,
                                 torch::Tensor& dispatch_scale,
                                 const torch::Tensor& changed_slot_indices) {
  CHECK(source.defined());
  CHECK(dispatch_scale.defined());
  CHECK(changed_slot_indices.defined());
  CHECK_EQ(source.sizes(), dispatch_scale.sizes());
  CHECK_GT(source.dim(), 0);
  CHECK_EQ(changed_slot_indices.dim(), 1);
  CHECK_EQ(changed_slot_indices.scalar_type(), torch::kInt64);
  CHECK_EQ(changed_slot_indices.device(), source.device());
  CHECK_EQ(dispatch_scale.device(), source.device());
  if (changed_slot_indices.numel() == 0) {
    return;
  }
  if (changed_slot_indices.numel() * 2 >= source.size(0)) {
    dispatch_scale.copy_(convert_fp32_scale_to_int64(source).contiguous());
    return;
  }
  torch::Tensor updated_scale =
      convert_fp32_scale_to_int64(source.index_select(
                                      /*dim=*/0, changed_slot_indices))
          .contiguous();
  dispatch_scale.index_copy_(/*dim=*/0, changed_slot_indices, updated_scale);
}

}  // namespace dsv4_eplb

FusedMoEImpl::FusedMoEImpl(const ModelArgs& model_args,
                           const FusedMoEArgs& moe_args,
                           const QuantArgs& quant_args,
                           const ParallelArgs& parallel_args,
                           const torch::TensorOptions& options)
    : num_total_experts_(model_args.n_routed_experts()),
      topk_(model_args.num_experts_per_tok()),
      num_expert_group_(model_args.n_group()),
      topk_group_(model_args.topk_group()),
      hidden_size_(model_args.hidden_size()),
      n_shared_experts_(model_args.n_shared_experts()),
      is_gated_(moe_args.is_gated),
      skip_gate_load_(moe_args.skip_gate_load),
      is_deepseek_v4_(is_deepseek_v4_family(model_args.model_type())),
      renormalize_(model_args.norm_topk_prob() ? 1 : 0),
      swiglu_limit_(static_cast<double>(model_args.swiglu_limit())),
      hidden_act_(model_args.hidden_act()),
      scoring_func_(model_args.scoring_func().empty()
                        ? std::string("softmax")
                        : model_args.scoring_func()),
      is_smoothquant_(quant_args.quant_method() == "smoothquant"),
      quant_args_(quant_args),
      parallel_args_(parallel_args),
      options_(options),
      tp_pg_(parallel_args.tp_group_) {
  const int64_t num_experts = num_total_experts_;
  const int64_t intermediate_size =
      static_cast<int64_t>(model_args.moe_intermediate_size());
  const std::string& topk_method = model_args.topk_method();
  int64_t ep_size = parallel_args.ep_size();
  int64_t ep_rank = 0;
  if (parallel_args.moe_tp_group_ != nullptr) {
    tp_pg_ = parallel_args.moe_tp_group_;
  }
  CHECK(tp_pg_ != nullptr) << "FusedMoE requires a valid MoE TP group.";
  if (ep_size > 1) {
    CHECK(parallel_args.moe_ep_group_ != nullptr)
        << "FusedMoE requires a valid MoE EP group when ep_size > 1.";
    ep_rank = parallel_args.moe_ep_group_->rank();
  }

  CHECK_EQ(num_experts % ep_size, 0)
      << "FusedMoE requires routed experts to be divisible by ep_size.";
  // calculate the number of experts per rank
  num_experts_per_rank_ = num_experts / ep_size;
  start_expert_id_ = ep_rank * num_experts_per_rank_;
  redundant_experts_num_ =
      parallel_args_.eplb_worker_config().redundant_experts_num;
  CHECK_GE(redundant_experts_num_, 0)
      << "DeepSeek-V4 EPLB redundant_experts_num must be non-negative.";
  enable_eplb_ = is_deepseek_v4_ &&
                 parallel_args_.eplb_worker_config().enabled && ep_size > 1;
  reserve_eplb_staging_buffers_ = dsv4_eplb::should_reserve_staging_buffers(
      enable_eplb_, model_args.model_type());
  device_experts_num_ =
      num_experts_per_rank_ + (enable_eplb_ ? redundant_experts_num_ : 0);
  enable_ep2_dispatch_combine_ =
      is_deepseek_v4_ &&
      ::xllm::EPLBConfig::get_instance().expert_parallel_degree() == 2 &&
      ep_size > 1;
  enable_a3_cp_dispatch_ =
      enable_ep2_dispatch_combine_ && !enable_eplb_ &&
      parallel_args.prefill_only() && parallel_args.cp_size() > 1 && tp_pg_ &&
      tp_pg_->world_size() == 1 && Platform::is_ascend_a3();
  if (enable_ep2_dispatch_combine_) {
    CHECK(parallel_args_.moe_ep_group_ != nullptr)
        << "DeepSeek-V4 NPU EP2 dispatch/combine requires moe_ep_group.";
  }
  if (enable_eplb_) {
    CHECK(parallel_args_.eplb_group_ != nullptr)
        << "DeepSeek-V4 EPLB requires a dedicated EPLB process group.";
    CHECK_EQ(parallel_args_.eplb_group_->rank(),
             parallel_args_.moe_ep_group_->rank())
        << "EPLB and MoE EP groups must use the same rank ordering.";
    CHECK_EQ(parallel_args_.eplb_group_->world_size(),
             parallel_args_.moe_ep_group_->world_size())
        << "EPLB and MoE EP groups must use the same world size.";
    initialize_eplb_state();
  }

  if (topk_method == "noaux_tc") {
    e_score_correction_bias_ = register_parameter(
        "e_score_correction_bias", torch::empty({num_experts}, options), false);
  }

  gate_ = register_module(
      "gate_proj",
      ReplicatedLinear(hidden_size_, num_experts, false, quant_args, options));
  act_ =
      register_module("act", Activation(hidden_act_, is_gated_, swiglu_limit_));
  if (n_shared_experts_ > 0) {
    /*
    The shared_experts are usually implemented using the RowParallelLinear
    layer. Typically, this output serves as the enable_result_reduction results
    for the module. If only tensor parallelism is applied, immediate
    reduction of the shared_experts output isn't necessary; instead, we perform
    the reduction once at the end of the MoE operation.
    */
    shared_experts_ =
        register_module("shared_experts",
                        DenseMLP(hidden_size_,
                                 intermediate_size * n_shared_experts_,
                                 is_gated_,
                                 false,
                                 hidden_act_,
                                 /*enable_result_reduction=*/false,
                                 quant_args,
                                 tp_pg_,
                                 options,
                                 /*module_prefix=*/"",
                                 swiglu_limit_,
                                 /*apply_fc1_sequence_parallel=*/false));
    shared_expert_gate_ = register_module(
        "shared_expert_gate",
        torch::nn::Linear(
            torch::nn::LinearOptions(hidden_size_, 1).bias(false)));
    shared_expert_gate_->weight.set_data(
        shared_expert_gate_->weight.to(options));
  }

  // create weight buffer
  const int64_t world_size = tp_pg_->world_size();
  int64_t local_intermediate_size = intermediate_size / world_size;
  local_intermediate_size_ = local_intermediate_size;
  if (is_smoothquant_) {
    auto quant_option = options_.dtype(torch::kInt8);
    auto fp_option = options_.dtype(torch::kFloat32);
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {device_experts_num_, local_intermediate_size * 2, hidden_size_},
            quant_option),
        false);
    w13_scale_ = register_parameter(
        "w13_scale",
        torch::empty({device_experts_num_, local_intermediate_size * 2},
                     fp_option),
        false);
    input_smooth_ = register_parameter(
        "input_smooth",
        torch::empty({device_experts_num_, hidden_size_}, fp_option),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {device_experts_num_, hidden_size_, local_intermediate_size},
            quant_option),
        false);
    w2_scale_ = register_parameter(
        "w2_scale",
        torch::empty({device_experts_num_, hidden_size_}, fp_option),
        false);
    act_smooth_ = register_parameter(
        "act_smooth",
        torch::empty({device_experts_num_, local_intermediate_size}, fp_option),
        false);
  } else if (quant_args_.quant_method() == kQuantMethodAscendInt4) {
    CHECK_EQ(hidden_size_ % 2, 0)
        << "Ascend int4 FusedMoE expects even hidden_size, got "
        << hidden_size_;
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {device_experts_num_, local_intermediate_size, hidden_size_},
            options_.dtype(torch::kInt8)),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {device_experts_num_, hidden_size_ / 2, local_intermediate_size},
            options_.dtype(torch::kInt8)),
        false);
  } else if (quant_args_.quant_method() == kQuantMethodAscendInt8 ||
             !quant_args_.quant_descs().empty()) {
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {device_experts_num_, local_intermediate_size * 2, hidden_size_},
            options_.dtype(torch::kInt8)),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {device_experts_num_, hidden_size_, local_intermediate_size},
            options_.dtype(torch::kInt8)),
        false);
  } else {
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {device_experts_num_, local_intermediate_size * 2, hidden_size_},
            options_),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {device_experts_num_, hidden_size_, local_intermediate_size},
            options_),
        false);
  }
  initialize_mega_moe();
}

void FusedMoEImpl::validate_resolved_quant_method() const {
  if (!resolved_moe_quant_method_.has_value()) {
    return;
  }
  if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    if (!is_gated_ || (hidden_act_ != "silu" && hidden_act_ != "swiglu")) {
      LOG(WARNING) << "W8A8_DYNAMIC FusedMoE currently uses dequant+swiglu "
                      "path, but got is_gated="
                   << (is_gated_ ? "true" : "false")
                   << ", hidden_act=" << hidden_act_
                   << ". This may cause activation behavior mismatch.";
    }
  } else if (is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    CHECK(is_gated_ && (hidden_act_ == "silu" || hidden_act_ == "swiglu"))
        << "W4A8_DYNAMIC FusedMoE currently assumes gated SiLU/SwiGLU. "
        << "got is_gated=" << (is_gated_ ? "true" : "false")
        << ", hidden_act=" << hidden_act_;
    CHECK_GE(quant_args_.group_size(), 0)
        << "W4A8_DYNAMIC group_size must be >= 0, got "
        << quant_args_.group_size();
    CHECK_EQ(quant_args_.quant_version(), "1.0.0")
        << "W4A8_DYNAMIC only supports quant_version 1.0.0, got "
        << (quant_args_.quant_version().empty() ? "<empty>"
                                                : quant_args_.quant_version());
    CHECK_LE(tp_pg_->world_size(), 16)
        << "W4A8_DYNAMIC version 1.0.0 does not support MoE TP > 16, "
        << "got " << tp_pg_->world_size();
  } else {
    LOG(FATAL) << "Unsupported MoE quant_method for NPU FusedMoE: "
               << resolved_moe_quant_method_.value();
  }
}

void FusedMoEImpl::ensure_quant_weight_layout() {
  std::vector<weight::LazyParameterSpec> specs;
  specs.reserve(18);
  auto push = [&](torch::Tensor& tensor,
                  bool& tensor_is_loaded,
                  const char* name,
                  std::vector<int64_t> sizes,
                  const torch::TensorOptions& tensor_options) {
    specs.push_back(weight::LazyParameterSpec{
        &tensor, &tensor_is_loaded, name, std::move(sizes), tensor_options});
  };

  const auto fp32_options = options_.dtype(torch::kFloat32);
  if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    auto w2_scale_options = options_.dtype() == torch::kBFloat16
                                ? options_.dtype(torch::kBFloat16)
                                : options_.dtype(torch::kFloat32);
    push(w13_,
         w13_is_loaded_,
         "w13",
         {device_experts_num_, local_intermediate_size_ * 2, hidden_size_},
         options_.dtype(torch::kInt8));
    push(w2_,
         w2_is_loaded_,
         "w2",
         {device_experts_num_, hidden_size_, local_intermediate_size_},
         options_.dtype(torch::kInt8));
    push(w13_scale_,
         w13_scale_is_loaded_,
         "w13_scale",
         {device_experts_num_, local_intermediate_size_ * 2},
         fp32_options);
    push(w2_scale_,
         w2_scale_is_loaded_,
         "w2_scale",
         {device_experts_num_, hidden_size_},
         w2_scale_options);
    weight::ensure_parameter_storage(this, specs);
    return;
  }

  if (!is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    return;
  }

  const int64_t w13_weight_out = local_intermediate_size_;
  const int64_t w2_weight_out = hidden_size_ / 2;
  CHECK_EQ(hidden_size_ % 2, 0)
      << "W4A8_DYNAMIC version 1.0.0 expects even hidden_size, got "
      << hidden_size_;

  push(w13_,
       w13_is_loaded_,
       "w13",
       {device_experts_num_, w13_weight_out, hidden_size_},
       options_.dtype(torch::kInt8));
  push(w2_,
       w2_is_loaded_,
       "w2",
       {device_experts_num_, w2_weight_out, local_intermediate_size_},
       options_.dtype(torch::kInt8));

  push(w13_scale_,
       w13_scale_is_loaded_,
       "w13_scale",
       {device_experts_num_, local_intermediate_size_ * 2, 1},
       fp32_options);
  push(w2_scale_,
       w2_scale_is_loaded_,
       "w2_scale",
       {device_experts_num_, hidden_size_, 1},
       fp32_options);

  if (quant_args_.group_size() > 0) {
    CHECK_EQ(hidden_size_ % quant_args_.group_size(), 0)
        << "W4A8_DYNAMIC hidden_size must be divisible by group_size, got "
        << hidden_size_ << " and group_size=" << quant_args_.group_size();
    CHECK_EQ(local_intermediate_size_ % quant_args_.group_size(), 0)
        << "W4A8_DYNAMIC local_intermediate_size must be divisible by "
        << "group_size, got " << local_intermediate_size_
        << " and group_size=" << quant_args_.group_size();
    push(w13_scale_second_,
         w13_scale_second_is_loaded_,
         "w13_scale_second",
         {device_experts_num_,
          local_intermediate_size_ * 2,
          hidden_size_ / quant_args_.group_size()},
         fp32_options);
    push(w2_scale_second_,
         w2_scale_second_is_loaded_,
         "w2_scale_second",
         {device_experts_num_,
          hidden_size_,
          local_intermediate_size_ / quant_args_.group_size()},
         fp32_options);
  }

  push(w13_scale_bias_,
       w13_scale_bias_is_loaded_,
       "w13_scale_bias",
       {device_experts_num_, local_intermediate_size_ * 2, 1},
       fp32_options);
  push(w2_scale_bias_,
       w2_scale_bias_is_loaded_,
       "w2_scale_bias",
       {device_experts_num_, hidden_size_, 16 / tp_pg_->world_size()},
       fp32_options);

  weight::ensure_parameter_storage(this, specs);
}

void FusedMoEImpl::resolve_quant_method_from_state_dict(
    const StateDict& state_dict) {
  resolved_moe_quant_method_ =
      resolve_moe_quant_method(quant_args_, state_dict);
  if (w4a8_dynamic_preprocessed_ &&
      is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    // Preprocessed W4A8 routed weights are already in runtime-packed layout.
    // Later checkpoint shards must not restore the load-time tensor layout.
    return;
  }
  if (is_supported_dynamic_moe_quant_method(resolved_moe_quant_method_)) {
    validate_resolved_quant_method();
    ensure_quant_weight_layout();
  } else if (quant_args_.quant_method() == kQuantMethodAscendInt4 ||
             quant_args_.quant_method() == kQuantMethodAscendInt8 ||
             !quant_args_.quant_descs().empty()) {
    // The constructor may have used an Ascend quantized layout as a
    // model-level hint, but the actual per-weight method resolved to an
    // unsupported/non-quantized path. Restore the unquantized MoE layout so
    // load_experts can copy checkpoint weights correctly.
    std::vector<weight::LazyParameterSpec> specs;
    specs.reserve(2);
    auto push = [&](torch::Tensor& tensor,
                    bool& tensor_is_loaded,
                    const char* name,
                    std::vector<int64_t> sizes) {
      specs.push_back(weight::LazyParameterSpec{
          &tensor, &tensor_is_loaded, name, std::move(sizes), options_});
    };
    push(w13_,
         w13_is_loaded_,
         "w13",
         {device_experts_num_, local_intermediate_size_ * 2, hidden_size_});
    push(w2_,
         w2_is_loaded_,
         "w2",
         {device_experts_num_, hidden_size_, local_intermediate_size_});
    weight::ensure_parameter_storage(this, specs);
  }
}

void FusedMoEImpl::ensure_group_gemm_weight_layout(torch::Tensor& weight,
                                                   bool& prepared,
                                                   int64_t input_dim,
                                                   int64_t output_dim,
                                                   const char* name) {
  CHECK(weight.defined()) << name << " must be defined.";
  CHECK_EQ(weight.dim(), 3)
      << name << " must be 3D [expert, *, *], got " << weight.sizes();

  if (!prepared) {
    if (weight.size(1) == output_dim && weight.size(2) == input_dim) {
      weight.set_data(weight.transpose(1, 2));
    } else if (weight.size(1) == input_dim && weight.size(2) == output_dim) {
      // Already in grouped-matmul [expert, input, output] layout.
    } else {
      LOG(FATAL) << name << " shape " << weight.sizes()
                 << " is incompatible with grouped matmul input_dim="
                 << input_dim << " output_dim=" << output_dim;
    }
    prepared = true;
  }

  CHECK_EQ(weight.size(1), input_dim)
      << name << " grouped matmul input dim mismatch after layout prepare, got "
      << weight.sizes() << ", expected dim1=" << input_dim;
  CHECK_EQ(weight.size(2), output_dim)
      << name
      << " grouped matmul output dim mismatch after layout prepare, got "
      << weight.sizes() << ", expected dim2=" << output_dim;
}

void FusedMoEImpl::set_eplb_layer_id(int32_t layer_id) {
  eplb_layer_id_ = layer_id;
}

int64_t FusedMoEImpl::local_physical_experts_num() const {
  return enable_eplb_ ? device_experts_num_ : num_experts_per_rank_;
}

int64_t FusedMoEImpl::global_physical_experts_num() const {
  if (!enable_eplb_) {
    return num_total_experts_;
  }
  CHECK(parallel_args_.moe_ep_group_ != nullptr)
      << "DeepSeek-V4 EPLB requires moe_ep_group.";
  return device_experts_num_ * parallel_args_.moe_ep_group_->world_size();
}

void FusedMoEImpl::initialize_eplb_state() {
  CHECK(parallel_args_.moe_ep_group_ != nullptr)
      << "DeepSeek-V4 EPLB requires moe_ep_group.";
  const int32_t ep_world_size = parallel_args_.moe_ep_group_->world_size();
  const int32_t ep_rank = parallel_args_.moe_ep_group_->rank();
  CHECK_EQ(ep_world_size * num_experts_per_rank_, num_total_experts_)
      << "DeepSeek-V4 EPLB requires EP world size to cover all routed experts.";
  const std::vector<int32_t> initial_expert_ids =
      dsv4_eplb::build_initial_expert_ids(
          static_cast<int32_t>(num_total_experts_),
          ep_world_size,
          static_cast<int32_t>(device_experts_num_),
          static_cast<int32_t>(redundant_experts_num_));
  active_expert_ids_host_ = dsv4_eplb::slice_rank_expert_ids(
      initial_expert_ids, ep_rank, static_cast<int32_t>(device_experts_num_));
  CHECK_EQ(active_expert_ids_host_.size(),
           static_cast<size_t>(device_experts_num_))
      << "DeepSeek-V4 EPLB failed to build rank expert ids.";
  active_expert_ids_global_host_ = initial_expert_ids;
  // moe_tp_group_ is optional. When it is unset (pure EP) the rank collapses
  // to 0 so we keep the historical `ep_rank % duplicate_count` selection.
  const int32_t moe_tp_rank_in_group =
      parallel_args_.moe_tp_group_ != nullptr
          ? parallel_args_.moe_tp_group_->rank()
          : 0;
  const std::vector<int32_t> initial_log2phy_map =
      dsv4_eplb::build_log2phy_map(initial_expert_ids,
                                   static_cast<int32_t>(num_total_experts_),
                                   ep_rank,
                                   moe_tp_rank_in_group);
  CHECK_EQ(initial_log2phy_map.size(), static_cast<size_t>(num_total_experts_))
      << "DeepSeek-V4 EPLB log2phy map size mismatch.";
  CHECK(std::all_of(initial_log2phy_map.begin(),
                    initial_log2phy_map.end(),
                    [](int32_t physical_id) { return physical_id >= 0; }))
      << "DeepSeek-V4 EPLB initial log2phy map has unmapped experts.";
  auto int_options = torch::TensorOptions().dtype(torch::kInt32);
  active_expert_ids_ =
      torch::tensor(active_expert_ids_host_, int_options).to(options_.device());
  log2phy_map_ =
      torch::tensor(initial_log2phy_map, int_options).to(options_.device());
}

torch::Tensor FusedMoEImpl::remap_expert_ids_for_eplb(
    const torch::Tensor& ids_2d) const {
  if (!enable_eplb_) {
    return ids_2d;
  }
  CHECK(log2phy_map_.defined()) << "DeepSeek-V4 EPLB log2phy map is missing.";
  torch::Tensor flat_ids = ids_2d.reshape({-1}).to(torch::kInt64);
  torch::Tensor remapped =
      log2phy_map_.index_select(/*dim=*/0, flat_ids).reshape(ids_2d.sizes());
  return remapped.to(torch::kInt32).contiguous();
}

void FusedMoEImpl::record_eplb_expert_load(
    const torch::Tensor& ids_2d,
    const MoeExecutionInput& input_params,
    bool routed_tokens_are_dp_gathered) const {
  const bool is_eager_warmup = dsv4_eplb::is_eager_warmup(
      input_params.meta.is_graph_warmup, input_params.enable_graph);
  if (!enable_eplb_ || is_eager_warmup || eplb_layer_id_ < 0 ||
      !input_params.expert.expert_load_data.defined() || ids_2d.numel() == 0) {
    return;
  }
  const bool decode_only =
      parallel_args_.eplb_worker_config().use_decode_only_load;
  CHECK_GE(input_params.expert.expert_load_data.dim(), 2)
      << "DeepSeek-V4 EPLB expert_load_data must be 2D.";
  CHECK_GT(input_params.expert.expert_load_data.size(0), eplb_layer_id_)
      << "DeepSeek-V4 EPLB expert_load_data misses layer " << eplb_layer_id_;
  CHECK_EQ(input_params.expert.expert_load_data.size(1), device_experts_num_)
      << "DeepSeek-V4 EPLB expert_load_data local expert count mismatch.";
  CHECK(parallel_args_.moe_ep_group_ != nullptr)
      << "DeepSeek-V4 EPLB requires moe_ep_group.";
  const int64_t ep_rank = parallel_args_.moe_ep_group_->rank();
  const int64_t local_start = ep_rank * device_experts_num_;
  torch::Tensor flat_ids = ids_2d.reshape({-1}).to(torch::kInt64);
  // Histogram local physical experts with only fixed-shape ops. Shift ids into
  // local slot space; ids outside [0, device_experts_num_) are clamped to a
  // valid slot but contribute zero weight, so they do not affect the counts.
  // Avoiding masked_select keeps the output shape static, which removes the
  // per-layer device->host sync it forces and keeps this path ACL-graph
  // capturable.
  torch::Tensor local_ids = flat_ids - local_start;
  torch::Tensor valid = torch::logical_and(
      local_ids >= 0, local_ids < static_cast<int64_t>(device_experts_num_));
  torch::Tensor safe_ids =
      local_ids.clamp(0, static_cast<int64_t>(device_experts_num_) - 1);
  torch::Tensor weights = valid.to(torch::kInt64);
  const int32_t dp_rank = parallel_args_.dp_local_process_group_ == nullptr
                              ? 0
                              : parallel_args_.dp_local_process_group_->rank();
  torch::Tensor load_token_mask = dsv4_eplb::select_recorded_load_token_mask(
      input_params.expert.eplb_decode_token_mask,
      ids_2d.size(0),
      input_params.parallel.dp_global_token_nums,
      dp_rank,
      routed_tokens_are_dp_gathered,
      decode_only,
      input_params.enable_graph);
  if (load_token_mask.defined()) {
    weights = dsv4_eplb::apply_decode_token_mask(
        weights, load_token_mask, ids_2d.size(1));
  }
  torch::Tensor counts = torch::zeros({device_experts_num_},
                                      flat_ids.options().dtype(torch::kInt64));
  counts.scatter_add_(/*dim=*/0, safe_ids, weights);
  torch::Tensor prefix_counts = counts.cumsum(/*dim=*/0);
  input_params.expert.expert_load_data.select(/*dim=*/0, eplb_layer_id_)
      .copy_(prefix_counts);
}

void FusedMoEImpl::record_eplb_dispatch_expert_load(
    const torch::Tensor& expert_token_counts,
    const MoeExecutionInput& input_params) const {
  const bool is_eager_warmup = dsv4_eplb::is_eager_warmup(
      input_params.meta.is_graph_warmup, input_params.enable_graph);
  if (!enable_eplb_ || is_eager_warmup || eplb_layer_id_ < 0 ||
      !input_params.expert.expert_load_data.defined()) {
    return;
  }
  const bool decode_only =
      parallel_args_.eplb_worker_config().use_decode_only_load;
  if (decode_only && !all_dp_ranks_are_decode(input_params)) {
    return;
  }
  dsv4_eplb::record_dispatch_expert_load(expert_token_counts,
                                         input_params.expert.expert_load_data,
                                         eplb_layer_id_);
}

void FusedMoEImpl::expand_eplb_tensor_storage(torch::Tensor& tensor) {
  if (!enable_eplb_ || !tensor.defined() || tensor.dim() == 0 ||
      device_experts_num_ == num_experts_per_rank_) {
    return;
  }
  CHECK_GT(num_experts_per_rank_, 0)
      << "DeepSeek-V4 EPLB expects at least one routed expert per rank.";
  CHECK_EQ(tensor.size(0), device_experts_num_)
      << "DeepSeek-V4 EPLB weights must allocate final physical expert "
         "capacity before loading.";
  for (int64_t slot = num_experts_per_rank_; slot < device_experts_num_;
       ++slot) {
    tensor[slot].copy_(tensor[num_experts_per_rank_ - 1]);
  }
}

void FusedMoEImpl::expand_eplb_weight_storage() {
  if (!enable_eplb_) {
    return;
  }
  expand_eplb_tensor_storage(w13_);
  expand_eplb_tensor_storage(w1_);
  expand_eplb_tensor_storage(w3_);
  expand_eplb_tensor_storage(w2_);
  expand_eplb_tensor_storage(w13_scale_);
  expand_eplb_tensor_storage(w1_scale_);
  expand_eplb_tensor_storage(w3_scale_);
  expand_eplb_tensor_storage(w2_scale_);
  expand_eplb_tensor_storage(w1_scale_second_);
  expand_eplb_tensor_storage(w3_scale_second_);
  expand_eplb_tensor_storage(w13_scale_second_);
  expand_eplb_tensor_storage(w2_scale_second_);
  expand_eplb_tensor_storage(w1_scale_bias_);
  expand_eplb_tensor_storage(w3_scale_bias_);
  expand_eplb_tensor_storage(w13_scale_bias_);
  expand_eplb_tensor_storage(w2_scale_bias_);
  expand_eplb_tensor_storage(input_smooth_);
  expand_eplb_tensor_storage(act_smooth_);
}

void FusedMoEImpl::reserve_eplb_staging_memory() {
  if (!reserve_eplb_staging_buffers_ || options_.device().is_cpu() ||
      options_.device().index() < 0) {
    return;
  }
  static const std::array<std::pair<const char*, torch::Tensor FusedMoEImpl::*>,
                          18>
      kEplbTensorTable = {{
          {"w13", &FusedMoEImpl::w13_},
          {"w1", &FusedMoEImpl::w1_},
          {"w3", &FusedMoEImpl::w3_},
          {"w2", &FusedMoEImpl::w2_},
          {"w13_scale", &FusedMoEImpl::w13_scale_},
          {"w1_scale", &FusedMoEImpl::w1_scale_},
          {"w3_scale", &FusedMoEImpl::w3_scale_},
          {"w2_scale", &FusedMoEImpl::w2_scale_},
          {"w1_scale_second", &FusedMoEImpl::w1_scale_second_},
          {"w3_scale_second", &FusedMoEImpl::w3_scale_second_},
          {"w13_scale_second", &FusedMoEImpl::w13_scale_second_},
          {"w2_scale_second", &FusedMoEImpl::w2_scale_second_},
          {"w1_scale_bias", &FusedMoEImpl::w1_scale_bias_},
          {"w3_scale_bias", &FusedMoEImpl::w3_scale_bias_},
          {"w13_scale_bias", &FusedMoEImpl::w13_scale_bias_},
          {"w2_scale_bias", &FusedMoEImpl::w2_scale_bias_},
          {"input_smooth", &FusedMoEImpl::input_smooth_},
          {"act_smooth", &FusedMoEImpl::act_smooth_},
      }};
  std::vector<dsv4_eplb::StagingTensorSpec> tensor_specs;
  tensor_specs.reserve(kEplbTensorTable.size());
  for (const auto& [tensor_name, member_ptr] : kEplbTensorTable) {
    const torch::Tensor& tensor = this->*member_ptr;
    if (!tensor.defined() || tensor.dim() == 0) {
      continue;
    }
    const int64_t storage_bytes =
        tensor.numel() * static_cast<int64_t>(tensor.element_size());
    tensor_specs.emplace_back(dsv4_eplb::StagingTensorSpec{
        storage_bytes, has_private_npu_format(tensor)});
  }
  const int64_t required_bytes =
      dsv4_eplb::calculate_staging_reservation_bytes(tensor_specs);
  if (required_bytes <= 0) {
    return;
  }

  std::lock_guard<std::mutex> lock(eplb_staging_reservation_mutex());
  auto& reservations = eplb_staging_reservations();
  const int32_t device_index = static_cast<int32_t>(options_.device().index());
  EplbStagingReservation& reservation = reservations[device_index];
  std::vector<dsv4_eplb::StagingBufferKey> available_buffers;
  available_buffers.reserve(reservation.tensors.size() +
                            tensor_specs.size() * 2);
  for (const torch::Tensor& tensor : reservation.tensors) {
    available_buffers.emplace_back(
        staging_buffer_key(tensor, get_tensor_npu_format(tensor)));
  }
  reservation.tensors.reserve(reservation.tensors.size() +
                              tensor_specs.size() * 2);
  const int64_t previous_storage_bytes = reservation.storage_bytes;
  for (const auto& [tensor_name, member_ptr] : kEplbTensorTable) {
    const torch::Tensor& tensor = this->*member_ptr;
    if (!tensor.defined() || tensor.dim() == 0) {
      continue;
    }
    const bool needs_format_cast = has_private_npu_format(tensor);
    const int64_t staging_format =
        needs_format_cast ? ACL_FORMAT_ND : get_tensor_npu_format(tensor);
    const int32_t required_count = needs_format_cast ? 2 : 1;
    const dsv4_eplb::StagingBufferKey required_buffer =
        staging_buffer_key(tensor, staging_format);
    const int32_t missing_count = dsv4_eplb::missing_staging_buffer_count(
        available_buffers, required_buffer, required_count);
    for (int32_t copy_index = 0; copy_index < missing_count; ++copy_index) {
      torch::Tensor staging_tensor =
          needs_format_cast
              ? at_npu::native::empty_with_format(
                    tensor.sizes(), tensor.options(), ACL_FORMAT_ND)
              : empty_with_matching_npu_format(tensor);
      reservation.storage_bytes +=
          staging_tensor.numel() *
          static_cast<int64_t>(staging_tensor.element_size());
      reservation.tensors.emplace_back(std::move(staging_tensor));
      available_buffers.emplace_back(required_buffer);
    }
  }
  const int64_t added_bytes =
      reservation.storage_bytes - previous_storage_bytes;
  if (added_bytes > 0) {
    LOG(INFO) << "EPLB staging reservation warmed | device=" << device_index
              << " | requested_bytes=" << required_bytes
              << " | added_bytes=" << added_bytes
              << " | pooled_bytes=" << reservation.storage_bytes
              << " | tensors=" << reservation.tensors.size();
  }
}

bool FusedMoEImpl::prepare_eplb_tensor_slots(
    const torch::Tensor& tensor,
    const std::string& tensor_name,
    const std::vector<int32_t>& source_slots) {
  if (!tensor.defined() || tensor.dim() == 0) {
    return true;
  }
  torch::Tensor transfer_source = tensor;
  torch::Tensor pending_tensor;
  if (has_private_npu_format(tensor)) {
    // Let format-cast reuse the exact-size source reservation instead of
    // retaining a third full-layer tensor behind copy_.
    torch::Tensor source_reservation =
        take_eplb_staging_tensor(tensor, ACL_FORMAT_ND);
    source_reservation = torch::Tensor();
    transfer_source = npu_format_cast(tensor, ACL_FORMAT_ND).contiguous();
    pending_tensor = take_eplb_staging_tensor(tensor, ACL_FORMAT_ND);
    pending_eplb_source_tensors_[tensor_name] = transfer_source;
  } else {
    pending_tensor =
        take_eplb_staging_tensor(tensor, get_tensor_npu_format(tensor));
  }
  CHECK_EQ(get_tensor_npu_format(pending_tensor), ACL_FORMAT_ND)
      << "DeepSeek-V4 EPLB pending tensor format mismatch for " << tensor_name;
  if (pending_full_tensor_activation_) {
    dsv4_eplb::stage_resident_expert_slots(
        transfer_source, pending_tensor, source_slots);
  } else {
    dsv4_eplb::stage_resident_expert_slots(
        transfer_source, pending_tensor, source_slots, pending_changed_slots_);
  }
  pending_eplb_tensors_[tensor_name] = pending_tensor;
  return true;
}

void FusedMoEImpl::update_eplb_tensor_slots(torch::Tensor& tensor,
                                            const std::string& tensor_name) {
  if (!tensor.defined()) {
    return;
  }
  const auto iter = pending_eplb_tensors_.find(tensor_name);
  if (iter == pending_eplb_tensors_.end()) {
    return;
  }
  dsv4_eplb::activate_expert_slots(tensor,
                                   iter->second,
                                   pending_changed_slots_,
                                   pending_full_tensor_activation_);
}

void FusedMoEImpl::clear_pending_eplb_state() {
  recycle_eplb_staging_tensors(options_.device(), pending_eplb_tensors_);
  recycle_eplb_staging_tensors(options_.device(), pending_eplb_source_tensors_);
  pending_expert_ids_host_.clear();
  pending_expert_ids_global_host_.clear();
  pending_expert_ids_ = torch::Tensor();
  pending_log2phy_map_ = torch::Tensor();
  pending_changed_slot_indices_ = torch::Tensor();
  pending_eplb_tensors_.clear();
  pending_eplb_source_tensors_.clear();
  pending_changed_slots_.clear();
  pending_source_slots_.clear();
  pending_eplb_recv_ops_.clear();
  pending_eplb_send_ops_.clear();
  pending_eplb_work_.reset();
  pending_eplb_tensors_materialized_ = false;
  pending_eplb_weights_ready_ = false;
  pending_full_tensor_activation_ = false;
}

bool FusedMoEImpl::prepare_eplb_pending_weights(
    const std::vector<int32_t>& source_slots) {
  pending_eplb_tensors_.clear();
  pending_eplb_source_tensors_.clear();

  const bool ok =
      prepare_eplb_tensor_slots(w13_, "w13", source_slots) &&
      prepare_eplb_tensor_slots(w1_, "w1", source_slots) &&
      prepare_eplb_tensor_slots(w3_, "w3", source_slots) &&
      prepare_eplb_tensor_slots(w2_, "w2", source_slots) &&
      prepare_eplb_tensor_slots(w13_scale_, "w13_scale", source_slots) &&
      prepare_eplb_tensor_slots(w1_scale_, "w1_scale", source_slots) &&
      prepare_eplb_tensor_slots(w3_scale_, "w3_scale", source_slots) &&
      prepare_eplb_tensor_slots(w2_scale_, "w2_scale", source_slots) &&
      prepare_eplb_tensor_slots(
          w1_scale_second_, "w1_scale_second", source_slots) &&
      prepare_eplb_tensor_slots(
          w3_scale_second_, "w3_scale_second", source_slots) &&
      prepare_eplb_tensor_slots(
          w13_scale_second_, "w13_scale_second", source_slots) &&
      prepare_eplb_tensor_slots(
          w2_scale_second_, "w2_scale_second", source_slots) &&
      prepare_eplb_tensor_slots(
          w1_scale_bias_, "w1_scale_bias", source_slots) &&
      prepare_eplb_tensor_slots(
          w3_scale_bias_, "w3_scale_bias", source_slots) &&
      prepare_eplb_tensor_slots(
          w13_scale_bias_, "w13_scale_bias", source_slots) &&
      prepare_eplb_tensor_slots(
          w2_scale_bias_, "w2_scale_bias", source_slots) &&
      prepare_eplb_tensor_slots(input_smooth_, "input_smooth", source_slots) &&
      prepare_eplb_tensor_slots(act_smooth_, "act_smooth", source_slots);
  if (!ok) {
    pending_eplb_tensors_.clear();
    pending_eplb_source_tensors_.clear();
  }
  return ok;
}

void FusedMoEImpl::update_eplb_active_weights() {
  update_eplb_tensor_slots(w13_, "w13");
  update_eplb_tensor_slots(w1_, "w1");
  update_eplb_tensor_slots(w3_, "w3");
  update_eplb_tensor_slots(w2_, "w2");
  update_eplb_tensor_slots(w13_scale_, "w13_scale");
  update_eplb_tensor_slots(w1_scale_, "w1_scale");
  update_eplb_tensor_slots(w3_scale_, "w3_scale");
  update_eplb_tensor_slots(w2_scale_, "w2_scale");
  update_eplb_tensor_slots(w1_scale_second_, "w1_scale_second");
  update_eplb_tensor_slots(w3_scale_second_, "w3_scale_second");
  update_eplb_tensor_slots(w13_scale_second_, "w13_scale_second");
  update_eplb_tensor_slots(w2_scale_second_, "w2_scale_second");
  update_eplb_tensor_slots(w1_scale_bias_, "w1_scale_bias");
  update_eplb_tensor_slots(w3_scale_bias_, "w3_scale_bias");
  update_eplb_tensor_slots(w13_scale_bias_, "w13_scale_bias");
  update_eplb_tensor_slots(w2_scale_bias_, "w2_scale_bias");
  update_eplb_tensor_slots(input_smooth_, "input_smooth");
  update_eplb_tensor_slots(act_smooth_, "act_smooth");
}

void FusedMoEImpl::prepare_expert_weight(
    const std::vector<int32_t>& expert_ids) {
  last_prepare_expert_weight_ok_ = true;
  if (!enable_eplb_) {
    return;
  }
  CHECK_GE(eplb_layer_id_, 0)
      << "DeepSeek-V4 EPLB prepare_expert_weight called before eplb_layer_id "
         "is bound.";
  CHECK(parallel_args_.moe_ep_group_ != nullptr)
      << "DeepSeek-V4 EPLB requires moe_ep_group.";
  const int64_t expected_ids =
      num_total_experts_ +
      static_cast<int64_t>(parallel_args_.moe_ep_group_->world_size()) *
          redundant_experts_num_;
  CHECK_EQ(static_cast<int64_t>(expert_ids.size()), expected_ids)
      << "DeepSeek-V4 EPLB expert_ids size mismatch: expected " << expected_ids
      << " (num_total_experts + ep_world_size * redundant_experts_num), got "
      << expert_ids.size() << ".";
  const int32_t ep_rank = parallel_args_.moe_ep_group_->rank();
  // moe_tp_group_ is optional. When it is unset (pure EP) the rank collapses
  // to 0 so we keep the historical `ep_rank % duplicate_count` selection.
  const int32_t moe_tp_rank_in_group =
      parallel_args_.moe_tp_group_ != nullptr
          ? parallel_args_.moe_tp_group_->rank()
          : 0;
  // expert_ids is the EP-wide global distribution broadcast by the driver;
  // cache it directly so commit_pending_eplb_transfer no longer needs to
  // allgather it back on every layer switch.
  pending_expert_ids_global_host_ = expert_ids;
  pending_expert_ids_host_ = dsv4_eplb::slice_rank_expert_ids(
      expert_ids, ep_rank, static_cast<int32_t>(device_experts_num_));
  CHECK_EQ(pending_expert_ids_host_.size(),
           static_cast<size_t>(device_experts_num_))
      << "DeepSeek-V4 EPLB expert distribution size mismatch.";
  pending_changed_slots_ = dsv4_eplb::collect_changed_slots(
      active_expert_ids_host_, pending_expert_ids_host_);
  pending_full_tensor_activation_ =
      dsv4_eplb::should_activate_full_expert_tensor(
          static_cast<int64_t>(pending_changed_slots_.size()),
          device_experts_num_);
  pending_changed_slot_indices_ =
      torch::tensor(pending_changed_slots_, torch::kInt64)
          .to(options_.device());
  const std::vector<int32_t> pending_log2phy_map =
      dsv4_eplb::build_log2phy_map(expert_ids,
                                   static_cast<int32_t>(num_total_experts_),
                                   ep_rank,
                                   moe_tp_rank_in_group);
  CHECK(std::all_of(pending_log2phy_map.begin(),
                    pending_log2phy_map.end(),
                    [](int32_t physical_id) { return physical_id >= 0; }))
      << "DeepSeek-V4 EPLB pending log2phy map has unmapped experts.";
  auto int_options = torch::TensorOptions().dtype(torch::kInt32);
  pending_expert_ids_ = torch::tensor(pending_expert_ids_host_, int_options)
                            .to(options_.device());
  pending_log2phy_map_ =
      torch::tensor(pending_log2phy_map, int_options).to(options_.device());
  pending_source_slots_ = dsv4_eplb::find_slot_sources(
      active_expert_ids_host_, pending_expert_ids_host_);
  // Precompute the EP-wide P2P plan on the worker thread. The plan only depends
  // on the global active / pending views (identical across ranks by
  // construction), so no collective is needed. The main forward thread later
  // replays this plan against every weight tensor via a single batched HCCL
  // call over the HCCS super-node fabric.
  pending_eplb_recv_ops_.clear();
  pending_eplb_send_ops_.clear();
  CHECK(!active_expert_ids_global_host_.empty())
      << "DeepSeek-V4 EPLB active_expert_ids_global_host_ must be initialized "
         "before prepare_expert_weight.";
  dsv4_eplb::EplbP2PBucketStats round_stats;
  const bool plan_ok_p2p = dsv4_eplb::compute_p2p_transfer_plan(
      active_expert_ids_global_host_,
      pending_expert_ids_global_host_,
      ep_rank,
      static_cast<int32_t>(device_experts_num_),
      pending_eplb_recv_ops_,
      pending_eplb_send_ops_,
      &round_stats);
  if (!plan_ok_p2p) {
    LOG(ERROR) << "DeepSeek-V4 EPLB cannot resolve P2P transfer plan for layer "
               << eplb_layer_id_;
    clear_pending_eplb_state();
    last_prepare_expert_weight_ok_ = false;
    return;
  }
  // Accumulate per-round bucket counts into the process-wide monotonic counter
  // and drop a heartbeat every 60s so on-call can watch local copies versus
  // HCCS migration volume without an all-gather.
  eplb_p2p_stats_total_.unchanged += round_stats.unchanged;
  eplb_p2p_stats_total_.same_gpu += round_stats.same_gpu;
  eplb_p2p_stats_total_.hccs += round_stats.hccs;
  const std::chrono::steady_clock::time_point now =
      std::chrono::steady_clock::now();
  if (now - eplb_p2p_heartbeat_last_ >= std::chrono::seconds(60)) {
    const int64_t d_unchanged = eplb_p2p_stats_total_.unchanged -
                                eplb_p2p_stats_last_heartbeat_.unchanged;
    const int64_t d_same_gpu = eplb_p2p_stats_total_.same_gpu -
                               eplb_p2p_stats_last_heartbeat_.same_gpu;
    const int64_t d_hccs =
        eplb_p2p_stats_total_.hccs - eplb_p2p_stats_last_heartbeat_.hccs;
    LOG(INFO) << "EPLB heartbeat | p2p_bucket | layer=" << eplb_layer_id_
              << " | rank=" << ep_rank << " | delta_unchanged=" << d_unchanged
              << " | delta_same_gpu=" << d_same_gpu
              << " | delta_hccs=" << d_hccs
              << " | total_hccs=" << eplb_p2p_stats_total_.hccs;
    eplb_p2p_stats_last_heartbeat_ = eplb_p2p_stats_total_;
    eplb_p2p_heartbeat_last_ = now;
  }
  // Keep the worker thread limited to host-side planning. Materializing a
  // private-format NPU weight while the forward stream is reading it can race
  // with QuantMatmul. start_expert_weight_transfer performs the materialization
  // at the forward boundary, ordered between two model executions.
  pending_eplb_tensors_materialized_ = false;
  pending_eplb_weights_ready_ = false;
  // The plan is committed unconditionally on the main forward thread so every
  // rank participates in the same set of collectives, regardless of whether
  // this rank happens to have only local hits. Keep this flag false; commit
  // flips it after the batched P2P completes.
  last_prepare_expert_weight_ok_ = true;
}

void FusedMoEImpl::start_expert_weight_transfer() {
  if (!enable_eplb_ || pending_expert_ids_host_.empty()) {
    return;
  }
  if (pending_eplb_weights_ready_) {
    return;
  }
  CHECK(parallel_args_.eplb_group_ != nullptr)
      << "DeepSeek-V4 EPLB transfer requires eplb_group.";
  CHECK(pending_eplb_work_ == nullptr)
      << "DeepSeek-V4 EPLB transfer is already in flight for layer "
      << eplb_layer_id_;
  if (!pending_eplb_tensors_materialized_) {
    const std::chrono::steady_clock::time_point materialize_start =
        std::chrono::steady_clock::now();
    CHECK(prepare_eplb_pending_weights(pending_source_slots_))
        << "DeepSeek-V4 EPLB failed to materialize pending weights for layer "
        << eplb_layer_id_;
    pending_eplb_tensors_materialized_ = true;
    const int64_t materialize_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - materialize_start)
            .count();
    LOG(INFO) << "materialize_expert_weight | layer=" << eplb_layer_id_
              << " | duration=" << materialize_ms << "ms";
  }
  // Every rank enters commit unconditionally (regardless of whether its own
  // slots happen to be all-local) so participation in the batched P2P is
  // symmetric across the EP group. Otherwise a rank that only receives would
  // stall waiting for a rank that only sends, and vice versa.
  if (pending_eplb_recv_ops_.empty() && pending_eplb_send_ops_.empty()) {
    pending_eplb_weights_ready_ = true;
    return;
  }
  static const std::array<std::pair<const char*, torch::Tensor FusedMoEImpl::*>,
                          18>
      kEplbTensorTable = {{
          {"w13", &FusedMoEImpl::w13_},
          {"w1", &FusedMoEImpl::w1_},
          {"w3", &FusedMoEImpl::w3_},
          {"w2", &FusedMoEImpl::w2_},
          {"w13_scale", &FusedMoEImpl::w13_scale_},
          {"w1_scale", &FusedMoEImpl::w1_scale_},
          {"w3_scale", &FusedMoEImpl::w3_scale_},
          {"w2_scale", &FusedMoEImpl::w2_scale_},
          {"w1_scale_second", &FusedMoEImpl::w1_scale_second_},
          {"w3_scale_second", &FusedMoEImpl::w3_scale_second_},
          {"w13_scale_second", &FusedMoEImpl::w13_scale_second_},
          {"w2_scale_second", &FusedMoEImpl::w2_scale_second_},
          {"w1_scale_bias", &FusedMoEImpl::w1_scale_bias_},
          {"w3_scale_bias", &FusedMoEImpl::w3_scale_bias_},
          {"w13_scale_bias", &FusedMoEImpl::w13_scale_bias_},
          {"w2_scale_bias", &FusedMoEImpl::w2_scale_bias_},
          {"input_smooth", &FusedMoEImpl::input_smooth_},
          {"act_smooth", &FusedMoEImpl::act_smooth_},
      }};
  const size_t tensor_op_count =
      pending_eplb_recv_ops_.size() + pending_eplb_send_ops_.size();
  std::vector<std::string> op_types;
  std::vector<torch::Tensor> op_tensors;
  std::vector<int64_t> remote_ranks;
  op_types.reserve(kEplbTensorTable.size() * tensor_op_count);
  op_tensors.reserve(kEplbTensorTable.size() * tensor_op_count);
  remote_ranks.reserve(kEplbTensorTable.size() * tensor_op_count);
  for (const auto& [tensor_name_cstr, member_ptr] : kEplbTensorTable) {
    torch::Tensor& local_tensor = this->*member_ptr;
    if (!local_tensor.defined() || local_tensor.dim() == 0) {
      continue;
    }
    auto pending_iter =
        pending_eplb_tensors_.find(std::string(tensor_name_cstr));
    CHECK(pending_iter != pending_eplb_tensors_.end())
        << "DeepSeek-V4 EPLB pending tensor missing for " << tensor_name_cstr;
    torch::Tensor& pending_tensor = pending_iter->second;
    torch::Tensor* transfer_source = &local_tensor;
    const auto source_iter =
        pending_eplb_source_tensors_.find(std::string(tensor_name_cstr));
    if (source_iter != pending_eplb_source_tensors_.end()) {
      transfer_source = &source_iter->second;
    }
    for (const dsv4_eplb::P2POp& op : pending_eplb_recv_ops_) {
      torch::Tensor recv_view = pending_tensor[op.local_slot];
      op_types.emplace_back("recv");
      op_tensors.emplace_back(recv_view);
      remote_ranks.emplace_back(static_cast<int64_t>(op.peer_rank));
    }
    for (const dsv4_eplb::P2POp& op : pending_eplb_send_ops_) {
      torch::Tensor send_view = (*transfer_source)[op.local_slot];
      op_types.emplace_back("send");
      op_tensors.emplace_back(send_view);
      remote_ranks.emplace_back(static_cast<int64_t>(op.peer_rank));
    }
  }
  c10::intrusive_ptr<c10d::Work> work =
      parallel_args_.eplb_group_->batch_isend_irecv(
          op_types, op_tensors, remote_ranks);
  CHECK(work != nullptr)
      << "DeepSeek-V4 EPLB transfer returned no work for non-empty P2P plan.";
  pending_eplb_work_ = std::move(work);
}

void FusedMoEImpl::commit_pending_eplb_transfer() {
  if (!enable_eplb_ || pending_expert_ids_host_.empty()) {
    return;
  }
  if (pending_eplb_weights_ready_) {
    return;
  }
  if (pending_eplb_recv_ops_.empty() && pending_eplb_send_ops_.empty()) {
    pending_eplb_weights_ready_ = true;
    return;
  }
  if (pending_eplb_work_ == nullptr) {
    start_expert_weight_transfer();
  }
  CHECK(pending_eplb_work_ != nullptr)
      << "DeepSeek-V4 EPLB transfer was not started for layer "
      << eplb_layer_id_;
  CHECK(pending_eplb_work_->wait())
      << "DeepSeek-V4 EPLB transfer failed for layer " << eplb_layer_id_;
  pending_eplb_work_.reset();
  // At this point every non-resident pending slot has been filled by the recv
  // side of the dedicated EPLB P2P group. Locally-resident slots were already
  // copied in prepare_eplb_pending_weights on the worker thread.
  pending_eplb_weights_ready_ = true;
}

void FusedMoEImpl::update_expert_weight() {
  if (!enable_eplb_ || pending_expert_ids_host_.empty()) {
    return;
  }
  const std::chrono::steady_clock::time_point update_start =
      std::chrono::steady_clock::now();
  const size_t recv_slot_count = pending_eplb_recv_ops_.size();
  const size_t send_slot_count = pending_eplb_send_ops_.size();
  const size_t tensor_count = pending_eplb_tensors_.size();
  const size_t changed_slot_count = pending_changed_slots_.size();
  const bool full_tensor_activation = pending_full_tensor_activation_;
  const int32_t ep_rank = parallel_args_.moe_ep_group_->rank();
  const int32_t mc2_mode = fused_mc2_mode();
  commit_pending_eplb_transfer();
  if (!pending_eplb_weights_ready_) {
    LOG(ERROR) << "DeepSeek-V4 EPLB update skipped because pending weights "
                  "were not prepared.";
    return;
  }
  const std::chrono::steady_clock::time_point transfer_end =
      std::chrono::steady_clock::now();
  update_eplb_active_weights();
  log2phy_map_.copy_(pending_log2phy_map_);
  active_expert_ids_.copy_(pending_expert_ids_);
  active_expert_ids_host_ = pending_expert_ids_host_;
  active_expert_ids_global_host_ = pending_expert_ids_global_host_;
  if (dispatch_ffn_combine_prepared_) {
    dsv4_eplb::update_dispatch_scale_slots(
        w13_scale_, dispatch_ffn_w13_scale_, pending_changed_slot_indices_);
    dsv4_eplb::update_dispatch_scale_slots(
        w2_scale_, dispatch_ffn_w2_scale_, pending_changed_slot_indices_);
  }
  const int32_t synchronize_result =
      Device(options_.device()).synchronize_default_stream();
  CHECK_EQ(synchronize_result, 0)
      << "DeepSeek-V4 EPLB failed to synchronize active weight updates.";
  const std::chrono::steady_clock::time_point update_end =
      std::chrono::steady_clock::now();
  clear_pending_eplb_state();

  const int64_t transfer_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(transfer_end -
                                                            update_start)
          .count();
  const int64_t activation_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(update_end -
                                                            transfer_end)
          .count();
  const int64_t total_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(update_end -
                                                            update_start)
          .count();
  const size_t p2p_operation_count =
      (recv_slot_count + send_slot_count) * tensor_count;
  LOG(INFO) << "update_expert_weight | layer=" << eplb_layer_id_
            << " | rank=" << ep_rank << " | mc2_mode=" << mc2_mode
            << " | tensor_count=" << tensor_count
            << " | changed_slots=" << changed_slot_count
            << " | activation_mode="
            << (full_tensor_activation ? "full" : "slots")
            << " | recv_slots=" << recv_slot_count
            << " | send_slots=" << send_slot_count
            << " | p2p_operations=" << p2p_operation_count
            << " | transfer_ms=" << transfer_ms
            << " | activation_ms=" << activation_ms
            << " | total_ms=" << total_ms;
}

std::pair<torch::Tensor, torch::Tensor> FusedMoEImpl::select_global_experts(
    const torch::Tensor& hidden_states_2d,
    const torch::Tensor& router_logits_2d) {
  torch::Tensor topk_weights;
  torch::Tensor topk_ids;
  std::optional<torch::Tensor> e_score_correction_bias = std::nullopt;
  if (e_score_correction_bias_.defined()) {
    e_score_correction_bias = e_score_correction_bias_;
  }
  if (preselected_experts_.has_value()) {
    const auto& selected = preselected_experts_.value();
    topk_weights = selected.first.reshape({-1, topk_});
    topk_ids = selected.second.reshape({-1, topk_}).to(torch::kInt32);
    CHECK_EQ(topk_weights.size(0), hidden_states_2d.size(0))
        << "preselected topk_weights token count mismatch, expected "
        << hidden_states_2d.size(0) << ", got " << topk_weights.size(0);
    CHECK_EQ(topk_ids.size(0), hidden_states_2d.size(0))
        << "preselected topk_ids token count mismatch, expected "
        << hidden_states_2d.size(0) << ", got " << topk_ids.size(0);
    topk_weights = topk_weights.to(hidden_states_2d.dtype());
  } else {
    // Use NPU fused kernel for simple softmax routing without bias.
    if (scoring_func_ == "softmax" && !e_score_correction_bias_.defined()) {
      xllm::kernel::MoeFusedTopkParams moe_active_topk_params;
      moe_active_topk_params.input = router_logits_2d;
      moe_active_topk_params.topk = topk_;
      moe_active_topk_params.normalize = static_cast<bool>(renormalize_);
      moe_active_topk_params.scoring_func = scoring_func_;
      std::tie(topk_weights, topk_ids) =
          xllm::kernel::moe_active_topk(moe_active_topk_params);
      topk_ids = topk_ids.to(torch::kInt32);
    } else {
      // PyTorch-based routing for sigmoid scoring, routing bias, etc.
      auto logits_f32 = router_logits_2d.to(torch::kFloat32);
      torch::Tensor routing_scores;
      if (scoring_func_ == "sigmoid") {
        routing_scores = torch::sigmoid(logits_f32);
      } else {
        routing_scores = torch::softmax(logits_f32, /*dim=*/-1);
      }

      auto choice_scores = routing_scores;
      if (e_score_correction_bias_.defined()) {
        choice_scores = choice_scores + e_score_correction_bias_;
      }

      auto topk_result = torch::topk(choice_scores,
                                     topk_,
                                     /*dim=*/-1,
                                     /*largest=*/true,
                                     /*sorted=*/false);
      topk_ids = std::get<1>(topk_result).to(torch::kInt32).contiguous();
      topk_weights = routing_scores.gather(
          /*dim=*/1, topk_ids.to(torch::kLong).contiguous());

      if (renormalize_) {
        topk_weights = topk_weights / (topk_weights.sum(-1, true) + 1e-6);
      }
      topk_weights = topk_weights.contiguous();
    }
  }

  return std::make_pair(topk_weights.contiguous(), topk_ids.contiguous());
}

torch::Tensor FusedMoEImpl::select_experts(
    const torch::Tensor& hidden_states_2d,
    const torch::Tensor& router_logits_2d,
    SelectedExpertInfo& selected_expert_info,
    const MoeExecutionInput& input_params) {
  auto [topk_weights, topk_ids] =
      select_global_experts(hidden_states_2d, router_logits_2d);

  if (enable_eplb_) {
    topk_ids = remap_expert_ids_for_eplb(topk_ids);
    record_eplb_expert_load(
        topk_ids, input_params, /*routed_tokens_are_dp_gathered=*/true);
  }

  const int64_t local_expert_start =
      enable_eplb_ ? parallel_args_.moe_ep_group_->rank() * device_experts_num_
                   : start_expert_id_;
  const int64_t local_expert_end =
      local_expert_start + local_physical_experts_num();
  if (parallel_args_.ep_size() > 1) {
    // The routing op uses global expert ids, but this rank only contributes
    // outputs for its active expert range.
    auto local_expert_mask = torch::logical_and(topk_ids >= local_expert_start,
                                                topk_ids < local_expert_end);
    topk_weights = topk_weights * local_expert_mask.to(topk_weights.dtype());
  }

  xllm::kernel::MoeInitRoutingV2Params moe_init_routing_params;
  moe_init_routing_params.x = hidden_states_2d;
  moe_init_routing_params.expert_idx = topk_ids;
  moe_init_routing_params.scale = std::nullopt;
  moe_init_routing_params.offset = std::nullopt;
  moe_init_routing_params.active_num = hidden_states_2d.size(0) * topk_;
  moe_init_routing_params.expert_capacity = 0;
  moe_init_routing_params.expert_num = global_physical_experts_num();
  moe_init_routing_params.drop_pad_mode = 0;
  moe_init_routing_params.expert_tokens_num_type = 1;
  moe_init_routing_params.expert_tokens_num_flag = true;
  moe_init_routing_params.row_idx_type = 0;
  std::vector<int64_t> expert_range = {local_expert_start, local_expert_end};
  moe_init_routing_params.active_expert_range = expert_range;
  moe_init_routing_params.quant_mode = -1;
  // TODO: NPU moe_init_routing_v2 is equivalent to moe_gen_idx +
  // moe_expand_input (and the token_count/cusum outputs) on other backends.
  auto [expand_hidden_states, expand_row_ids, group_list, dynamic_scale] =
      xllm::kernel::moe_init_routing_v2(moe_init_routing_params);
  (void)dynamic_scale;
  CHECK_EQ(group_list.size(0), local_physical_experts_num())
      << "npu_moe_init_routing_v2 returned " << group_list.size(0)
      << " groups, expected local experts " << local_physical_experts_num()
      << " for active expert range [" << local_expert_start << ", "
      << local_expert_end << ")";

  // collect the selected tensor
  selected_expert_info.reduce_weight = topk_weights;
  selected_expert_info.combine_idx = expand_row_ids.abs();
  selected_expert_info.token_count_slice = group_list.to(torch::kInt64);
  selected_expert_info.cusum_token_count = group_list;
  return expand_hidden_states;
}

void FusedMoEImpl::initialize_mega_moe() {
  // MegaMoE does not support EPLB's physical expert remapping.
  if (!::xllm::KernelConfig::get_instance().enable_mega_moe() || enable_eplb_) {
    return;
  }
  CHECK_GT(parallel_args_.ep_size(), 1) << "mega_moe requires ep_size > 1";
  CHECK(parallel_args_.moe_ep_group_ != nullptr)
      << "mega_moe requires moe_ep_group";
  CHECK(xllm::kernel::has_mega_moe()) << "aclnnMegaMoe symbol not available";
  CHECK(quant_args_.quant_method().empty() && quant_args_.quant_descs().empty())
      << "mega_moe only supports unquantized weights";
  CHECK_EQ(options_.dtype(), torch::kBFloat16) << "mega_moe requires bf16";

  ProcessGroup* ep_group = parallel_args_.moe_ep_group_;
  MegaMoeCommSpec comm_spec;
  comm_spec.group_name = ep_group->hccl_comm_name(/*init_comm=*/true);
  comm_spec.hccl_comm = ep_group->hccl_comm();
  comm_spec.ep_world_size = ep_group->world_size();
  comm_spec.device_index = options_.device().index();
  comm_spec.max_num_tokens_per_rank =
      ::xllm::SchedulerConfig::get_instance().max_tokens_per_batch();
  mega_moe_comm_resource_ = ep_group->acquire_mega_moe_comm_resource(comm_spec);
  mega_moe_enabled_ = true;
}

void FusedMoEImpl::ensure_mega_moe_weights() {
  if (mega_moe_w1_storage_.defined() && mega_moe_w2_storage_.defined()) {
    return;
  }
  CHECK(w13_is_loaded_ && w2_is_loaded_)
      << "MegaMoe weights must be loaded before first execution.";
  mega_moe_w1_storage_ = (w13_.size(1) == hidden_size_)
                             ? w13_.contiguous()
                             : w13_.transpose(1, 2).contiguous();
  mega_moe_w2_storage_ = (w2_.size(2) == hidden_size_)
                             ? w2_.contiguous()
                             : w2_.transpose(1, 2).contiguous();
  mega_moe_w1_list_.reserve(static_cast<size_t>(num_experts_per_rank_));
  mega_moe_w2_list_.reserve(static_cast<size_t>(num_experts_per_rank_));
  for (int64_t i = 0; i < num_experts_per_rank_; ++i) {
    mega_moe_w1_list_.push_back(mega_moe_w1_storage_.select(0, i));
    mega_moe_w2_list_.push_back(mega_moe_w2_storage_.select(0, i));
  }
}

torch::Tensor FusedMoEImpl::forward_mega_moe(
    const torch::Tensor& hidden_states,
    const torch::Tensor& router_logits,
    const MoeExecutionInput& input_params) {
  CHECK(mega_moe_enabled_);
  auto comm = mega_moe_comm_resource_.lock();
  CHECK(comm != nullptr)
      << "MegaMoe communication resource expired before collective launch.";

  ensure_mega_moe_weights();
  const auto hidden_states_shape = hidden_states.sizes();
  auto input_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)}).contiguous();
  auto router_logits_2d = router_logits.reshape({-1, router_logits.size(-1)});

  // Expert selection always runs on the real rows; padded rows never take
  // part in routing.
  auto [topk_weights, topk_ids] =
      select_global_experts(input_2d, router_logits_2d);
  topk_weights = topk_weights.to(torch::kFloat32).contiguous();
  topk_ids = topk_ids.to(torch::kInt32).contiguous();

  // Unmasked EP ranks derive the per-rank token budget from global DP
  // metadata, never from the local batch size.
  const auto& dp_nums = input_params.parallel.dp_global_token_nums;
  int64_t num_max_tokens_per_rank = input_2d.size(0);
  if (!dp_nums.empty() && !input_params.parallel.mega_active_mask.defined()) {
    num_max_tokens_per_rank =
        static_cast<int64_t>(*std::max_element(dp_nums.begin(), dp_nums.end()));
  }
  // max_recv_token_num must be identical on every EP rank; the kernel's
  // dispatch clamps use it as the receive capacity on both sides. Leaving
  // it at 0 auto-resolves it from the LOCAL bs, which breaks mixed DP
  // steps where per-rank token counts differ.
  const int64_t ep_world_size = parallel_args_.ep_size();
  const int64_t recv_topk = std::min<int64_t>(topk_, num_experts_per_rank_);
  std::optional<torch::Tensor> x_active_mask = std::nullopt;
  bool mega_padded = false;
  int64_t mega_real_tokens = 0;
  if (input_params.parallel.mega_active_mask.defined()) {
    // ACL graph capture: the executor hands the persistent mask slice
    // (length = padded bucket tokens) and the input is already padded to
    // the same bucket, so pass the mask straight through. This covers any
    // dp size: bucket padding separates real from padded rows regardless
    // of the DP topology.
    x_active_mask = input_params.parallel.mega_active_mask;
    // The operator's max_recv_token_num freezes at capture time; it must
    // cover the full padded bucket width (input_2d.size(0)), not the
    // capture step's actual token count. dp_global_token_nums for DP=1
    // is the real token count (not padded), so keep the initialized
    // bucket-aligned size.
  } else if (dp_nums.size() > 1) {
    // Eager non-uniform or empty DP shards zero-pad x and the routing
    // results to the global max token count and hand aclnnMegaMoe an
    // int8 x_active_mask marking the real rows; the kernel excludes
    // masked rows from dispatch/combine (validated at the operator
    // level). This replaces the legacy allgather fallback. Uniform
    // steps pass no mask so ACL graph capture keeps the stable no-mask
    // op sequence.
    const bool dp_uniform = std::all_of(
        dp_nums.begin(),
        dp_nums.end(),
        [first_num = dp_nums.front()](int32_t n) { return n == first_num; });
    const int64_t n_local = input_2d.size(0);
    if (!dp_uniform || n_local != num_max_tokens_per_rank ||
        input_params.meta.num_sequences == 0) {
      const int64_t pad_rows = num_max_tokens_per_rank - n_local;
      if (pad_rows > 0) {
        input_2d = torch::constant_pad_nd(
                       input_2d, /*pad=*/{0, 0, 0, pad_rows}, /*value=*/0)
                       .contiguous();
        topk_ids = torch::constant_pad_nd(
                       topk_ids, /*pad=*/{0, 0, 0, pad_rows}, /*value=*/0)
                       .contiguous();
        topk_weights = torch::constant_pad_nd(topk_weights,
                                              /*pad=*/{0, 0, 0, pad_rows},
                                              /*value=*/0)
                           .contiguous();
      }
      auto mask = torch::zeros(
          {num_max_tokens_per_rank},
          torch::TensorOptions().dtype(torch::kInt8).device(input_2d.device()));
      // An empty DP shard carries a single fake token; keep it masked off
      // so the mega kernel skips it entirely.
      if (input_params.meta.num_sequences != 0) {
        mask.slice(/*dim=*/0, /*start=*/0, /*end=*/n_local).fill_(1);
      }
      x_active_mask = mask;
      mega_padded = true;
      mega_real_tokens = n_local;
    }
  }

  xllm::kernel::MegaMoeParams params;
  params.context = comm->context_tensor();
  params.x = input_2d;
  params.topk_ids = topk_ids;
  params.topk_weights = topk_weights;
  params.weight1 = torch::TensorList(mega_moe_w1_list_);
  params.weight2 = torch::TensorList(mega_moe_w2_list_);
  params.moe_expert_num = num_total_experts_;
  params.ep_world_size = ep_world_size;
  params.ccl_buffer_size = comm->ccl_buffer_size();
  params.num_max_tokens_per_rank = num_max_tokens_per_rank;
  params.max_recv_token_num =
      num_max_tokens_per_rank * ep_world_size * recv_topk;
  params.x_active_mask = x_active_mask;

  auto [y, expert_token_nums] = xllm::kernel::mega_moe(params);

  (void)expert_token_nums;
  if (mega_padded) {
    y = y.slice(/*dim=*/0, /*start=*/0, /*end=*/mega_real_tokens);
  }
  return y.reshape(hidden_states_shape);
}

bool FusedMoEImpl::should_use_mega_moe(const MoeExecutionInput& input_params,
                                       int64_t input_size) const {
  if (!mega_moe_enabled_) {
    return false;
  }
  // MegaMoE fused kernel is not validated under MoE tensor parallelism; fall
  // back to the per-expert path so TP>1 keeps the correct weight layout.
  if (tp_pg_->world_size() > 1) {
    return false;
  }
  const auto& dp_nums = input_params.parallel.dp_global_token_nums;
  if (dp_nums.empty()) {
    return input_size <= kMegaMoeMaxTokens;
  }
  const int64_t max_dp_tokens =
      static_cast<int64_t>(*std::max_element(dp_nums.begin(), dp_nums.end()));
  // aclnnMegaMoe requires uniform token counts per EP rank; non-uniform and
  // empty DP shards are handled by padding to max(dp) plus an int8
  // x_active_mask in forward_mega_moe() (operator-level validated), so only
  // the token budget gates the mega path here.
  if (max_dp_tokens <= 0) {
    return false;
  }
  return max_dp_tokens <= kMegaMoeMaxTokens;
}

torch::Tensor FusedMoEImpl::forward_expert(
    const torch::Tensor& hidden_states,
    const torch::Tensor& router_logits,
    const std::optional<torch::Tensor>& shared_output,
    const MoeExecutionInput& input_params,
    bool use_mega_moe) {
  if (use_mega_moe) {
    auto output = forward_mega_moe(hidden_states, router_logits, input_params);
    if (shared_output.has_value()) {
      auto shared = shared_output.value();
      if (tp_pg_->world_size() > 1) {
        shared = parallel_state::reduce(shared, tp_pg_);
      }
      output = output + shared;
    }
    return output;
  }
  // prepare the parameters for MoE computation
  torch::IntArrayRef hidden_states_shape = hidden_states.sizes();
  torch::ScalarType hidden_states_dtype = hidden_states.dtype().toScalarType();
  torch::Tensor hidden_states_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)});
  torch::Tensor router_logits_2d =
      router_logits.reshape({-1, router_logits.size(-1)});

  // Step 1-3: select experts
  SelectedExpertInfo selected_expert_info;
  torch::Tensor expand_hidden_states = select_experts(
      hidden_states_2d, router_logits_2d, selected_expert_info, input_params);

  torch::Tensor gemm1_out;
  torch::Tensor gemm2_out;
  if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    CHECK(w13_scale_is_loaded_ && w13_scale_.defined())
        << "w13_scale is required for W8A8 fused MoE.";
    CHECK(w2_scale_is_loaded_ && w2_scale_.defined())
        << "w2_scale is required for W8A8 fused MoE.";

    // Step 4: dynamic quant on expanded inputs.
    xllm::kernel::NpuQuantizeParams quant_params;
    quant_params.input = expand_hidden_states;
    torch::Tensor quantized_expand_hidden_states;
    std::optional<torch::Tensor> pertoken_scale;
    std::tie(quantized_expand_hidden_states, pertoken_scale) =
        xllm::kernel::dynamic_quant(quant_params);
    CHECK(pertoken_scale.has_value() && pertoken_scale->defined())
        << "dynamic_quant must return per-token scale for W8A8 fused MoE.";

    // Step 5: first grouped matmul (int32 output expected for dequant+swiglu).
    ensure_group_gemm_weight_layout(w13_,
                                    w13_group_gemm_layout_prepared_,
                                    quantized_expand_hidden_states.size(1),
                                    local_intermediate_size_ * 2,
                                    "w13");

    // Step 5-6: first grouped matmul + dequant + swiglu + quant.
    torch::Tensor act_quantized;
    torch::Tensor act_scale;
    std::vector<torch::Tensor> x_list = {quantized_expand_hidden_states};
    std::vector<torch::Tensor> weight_list = {w13_};
    xllm::kernel::GroupGemmParams group_gemm_params;
    group_gemm_params.x_list = torch::TensorList(x_list);
    group_gemm_params.weight_list = torch::TensorList(weight_list);
    group_gemm_params.group_list = selected_expert_info.token_count_slice;
    group_gemm_params.split_item = 2;
    group_gemm_params.group_type = 0;
    group_gemm_params.group_list_type = 1;
    group_gemm_params.output_dtype = torch::kInt32;
    gemm1_out = xllm::kernel::group_gemm(group_gemm_params);

    xllm::kernel::DequantSwigluQuantParams params;
    params.x = gemm1_out;
    params.weight_scale = w13_scale_;
    params.activation_scale = pertoken_scale.value();
    params.group_index = selected_expert_info.token_count_slice;
    params.activate_left = true;
    params.quant_mode = 1;
    apply_ds_v4_dequant_swiglu_quant_v2_params(params, swiglu_limit_);
    std::tie(act_quantized, act_scale) =
        xllm::kernel::dequant_swiglu_quant(params);

    // Step 7: second grouped matmul (dequant to hidden dtype).
    ensure_group_gemm_weight_layout(w2_,
                                    w2_group_gemm_layout_prepared_,
                                    act_quantized.size(1),
                                    hidden_size_,
                                    "w2");
    {
      std::vector<torch::Tensor> x_list = {act_quantized};
      std::vector<torch::Tensor> weight_list = {w2_};
      std::vector<torch::Tensor> scale_list = {w2_scale_};
      std::vector<torch::Tensor> per_token_scale_list = {act_scale};
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.x_list = torch::TensorList(x_list);
      group_gemm_params.weight_list = torch::TensorList(weight_list);
      group_gemm_params.scale_list = torch::TensorList(scale_list);
      group_gemm_params.per_token_scale_list =
          torch::TensorList(per_token_scale_list);
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      group_gemm_params.output_dtype = hidden_states_dtype;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  } else if (is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    preprocess_w4a8_dynamic_weights();
    CHECK(w4a8_dynamic_preprocessed_)
        << "W4A8_DYNAMIC fused MoE weights were not preprocessed. Check "
        << "whether all W4A8 weight/scale tensors have been loaded and "
        << "whether the NPU preprocess implementation completed.";
    CHECK(w13_scale_is_loaded_ && w13_scale_.defined())
        << "w13_scale is required for W4A8_DYNAMIC fused MoE.";
    CHECK(w2_scale_is_loaded_ && w2_scale_.defined())
        << "w2_scale is required for W4A8_DYNAMIC fused MoE.";
    CHECK(w13_scale_bias_is_loaded_ && w13_scale_bias_.defined())
        << "w13_scale_bias is required for W4A8_DYNAMIC fused MoE.";
    CHECK(w2_scale_bias_is_loaded_ && w2_scale_bias_.defined())
        << "w2_scale_bias is required for W4A8_DYNAMIC fused MoE.";
    // Match vllm-ascend's current W4A8_DYNAMIC TODO path. Revisit once the
    // real grouped matmul operator contract can report the desired dtype.
    const auto w4a8_group_gemm_output_dtype = torch::kBFloat16;

    xllm::kernel::NpuQuantizeParams quant_params;
    quant_params.input = expand_hidden_states;
    torch::Tensor quantized_expand_hidden_states;
    std::optional<torch::Tensor> pertoken_scale;
    std::tie(quantized_expand_hidden_states, pertoken_scale) =
        xllm::kernel::dynamic_quant(quant_params);
    CHECK(pertoken_scale.has_value() && pertoken_scale->defined())
        << "dynamic_quant must return per-token scale for W4A8_DYNAMIC "
        << "fused MoE.";

    // W4A8_DYNAMIC weights are expected to be transposed/NZ-converted and
    // packed by preprocess_w4a8_dynamic_weights(), matching vllm-ascend's
    // process_weights_after_loading path. Do not do the ad-hoc transpose used
    // by the unquantized/W8A8 layout fallback.
    {
      std::vector<torch::Tensor> x_list = {quantized_expand_hidden_states};
      std::vector<torch::Tensor> weight_list = {w13_};
      std::vector<torch::Tensor> scale_list = {w13_scale_};
      std::vector<torch::Tensor> per_token_scale_list = {
          pertoken_scale.value()};
      std::vector<torch::Tensor> bias_list = {w13_scale_bias_};
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.x_list = torch::TensorList(x_list);
      group_gemm_params.weight_list = torch::TensorList(weight_list);
      group_gemm_params.scale_list = torch::TensorList(scale_list);
      group_gemm_params.bias_list = torch::TensorList(bias_list);
      group_gemm_params.per_token_scale_list =
          torch::TensorList(per_token_scale_list);
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      group_gemm_params.output_dtype = w4a8_group_gemm_output_dtype;
      gemm1_out = xllm::kernel::group_gemm(group_gemm_params);
    }

    torch::Tensor act_out;
    act_->forward(gemm1_out, act_out);
    const auto w4a8_quant_input_dtype =
        dynamic_quant_supported_dtype(w4a8_group_gemm_output_dtype);
    if (act_out.scalar_type() != w4a8_quant_input_dtype) {
      act_out = act_out.to(w4a8_quant_input_dtype);
    }

    torch::Tensor act_quantized;
    std::optional<torch::Tensor> act_scale;
    quant_params = xllm::kernel::NpuQuantizeParams{};
    quant_params.input = act_out;
    std::tie(act_quantized, act_scale) =
        xllm::kernel::dynamic_quant(quant_params);
    CHECK(act_scale.has_value() && act_scale->defined())
        << "dynamic_quant must return activation scale after W4A8_DYNAMIC "
        << "SwiGLU.";

    {
      std::vector<torch::Tensor> x_list = {act_quantized};
      std::vector<torch::Tensor> weight_list = {w2_};
      std::vector<torch::Tensor> scale_list = {w2_scale_};
      std::vector<torch::Tensor> per_token_scale_list = {act_scale.value()};
      std::vector<torch::Tensor> bias_list = {w2_scale_bias_};
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.x_list = torch::TensorList(x_list);
      group_gemm_params.weight_list = torch::TensorList(weight_list);
      group_gemm_params.scale_list = torch::TensorList(scale_list);
      group_gemm_params.bias_list = torch::TensorList(bias_list);
      group_gemm_params.per_token_scale_list =
          torch::TensorList(per_token_scale_list);
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      group_gemm_params.output_dtype = w4a8_group_gemm_output_dtype;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  } else {
    // Step 4: group gemm 1
    {
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.a = expand_hidden_states;
      ensure_group_gemm_weight_layout(w13_,
                                      w13_group_gemm_layout_prepared_,
                                      expand_hidden_states.size(1),
                                      local_intermediate_size_ * 2,
                                      "w13");
      group_gemm_params.b = w13_;
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      gemm1_out = xllm::kernel::group_gemm(group_gemm_params);
    }

    // Step 5: activation
    torch::Tensor act_out;
    act_->forward(gemm1_out, act_out);

    // Step 6: group gemm 2
    {
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.a = act_out;
      ensure_group_gemm_weight_layout(w2_,
                                      w2_group_gemm_layout_prepared_,
                                      act_out.size(1),
                                      hidden_size_,
                                      "w2");
      group_gemm_params.b = w2_;
      group_gemm_params.group_list = selected_expert_info.token_count_slice;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  }

  // Step 8: combine the intermediate results and get the final hidden states.
  xllm::kernel::MoeCombineResultParams moe_combine_params;
  moe_combine_params.input = gemm2_out;
  moe_combine_params.reduce_weight = selected_expert_info.reduce_weight;
  moe_combine_params.gather_ids = selected_expert_info.combine_idx;
  torch::Tensor final_hidden_states =
      xllm::kernel::moe_combine_result(moe_combine_params);
  // reshape the final hidden states to the original shape
  final_hidden_states = final_hidden_states.reshape(hidden_states_shape);

  if (shared_output.has_value()) {
    if (parallel_args_.ep_size() == 1) {
      // reduce(a) + reduce(b) == reduce(a + b). Combining the routed and shared
      // partial outputs avoids one small TP allreduce in each MoE decode layer.
      final_hidden_states.add_(shared_output.value());
      if (tp_pg_->world_size() > 1) {
        final_hidden_states =
            parallel_state::reduce(final_hidden_states, tp_pg_);
      }
    } else {
      if (tp_pg_->world_size() > 1) {
        final_hidden_states =
            parallel_state::reduce(final_hidden_states, tp_pg_);
      }
      final_hidden_states = parallel_state::reduce(
          final_hidden_states, parallel_args_.moe_ep_group_);

      auto reduced_shared_output = shared_output.value();
      if (tp_pg_->world_size() > 1) {
        reduced_shared_output =
            parallel_state::reduce(reduced_shared_output, tp_pg_);
      }
      final_hidden_states = final_hidden_states + reduced_shared_output;
    }
  } else {
    if (tp_pg_->world_size() > 1) {
      final_hidden_states = parallel_state::reduce(final_hidden_states, tp_pg_);
    }
    if (parallel_args_.ep_size() > 1) {
      final_hidden_states = parallel_state::reduce(
          final_hidden_states, parallel_args_.moe_ep_group_);
    }
  }
  return final_hidden_states;
}

torch::Tensor FusedMoEImpl::forward(const torch::Tensor& hidden_states,
                                    const MoeExecutionInput& input_params) {
  auto input = hidden_states;
  bool need_slice = false;
  std::vector<int32_t> moe_dp_token_nums;
  const bool use_mega_moe = should_use_mega_moe(input_params, input.size(0));
  if (should_gather_dp_inputs_for_moe() && !use_mega_moe) {
    moe_dp_token_nums =
        make_moe_dp_token_nums(input_params.parallel.dp_global_token_nums);
    input = parallel_state::gather(
        input, parallel_args_.dp_local_process_group_, moe_dp_token_nums);
    need_slice = true;
  }

  std::optional<torch::Tensor> shared_output = std::nullopt;
  if (n_shared_experts_ > 0) {
    shared_output = shared_experts_(input);
    if (should_apply_shared_expert_gate(shared_expert_gate_,
                                        is_deepseek_v4_,
                                        shared_expert_gate_is_loaded_)) {
      torch::Tensor gate = torch::sigmoid(shared_expert_gate_->forward(input));
      if (shared_output.has_value()) {
        torch::Tensor res = gate * shared_output.value();
        shared_output = res;
      }
    }
  }
  auto router_logits = gate_(input);
  auto output = forward_expert(
      input, router_logits, shared_output, input_params, use_mega_moe);

  if (need_slice) {
    const int64_t dp_rank = parallel_args_.dp_local_process_group_->rank();
    auto start = std::accumulate(
        moe_dp_token_nums.begin(), moe_dp_token_nums.begin() + dp_rank, 0);
    auto end = start + moe_dp_token_nums[dp_rank];
    output = output.slice(0, start, end);
  }
  return output;
}

bool FusedMoEImpl::should_gather_dp_inputs_for_moe() const {
  return parallel_args_.dp_size() > 1;
}

bool FusedMoEImpl::use_prefill_cp_dispatch(
    const MoeExecutionInput& input_params) const {
  const auto& parallel = input_params.parallel;
  const size_t ranks = static_cast<size_t>(parallel_args_.dp_size());
  return enable_a3_cp_dispatch_ && fused_mc2_mode() == 1 &&
         parallel.raw_dp_global_token_nums.size() == ranks &&
         parallel.dp_global_sequence_nums.size() == ranks &&
         std::any_of(parallel.dp_global_sequence_nums.begin(),
                     parallel.dp_global_sequence_nums.end(),
                     [](int32_t count) { return count > 0; });
}

bool FusedMoEImpl::can_dispatch_prefill_cp_shard(
    const torch::Tensor& hidden_states,
    const MoeExecutionInput& input_params) {
  return use_prefill_cp_dispatch(input_params) &&
         can_use_ep2_dispatch_combine(input_params, hidden_states) &&
         prepare_dispatch_ffn_combine_inputs();
}

bool FusedMoEImpl::can_use_ep2_dispatch_combine(
    const MoeExecutionInput& input_params,
    const torch::Tensor& hidden_states) const {
  if (!enable_ep2_dispatch_combine_) {
    return false;
  }
  if (hidden_states.scalar_type() != torch::kHalf &&
      hidden_states.scalar_type() != torch::kBFloat16) {
    return false;
  }
  if (!parallel_args_.moe_ep_group_ ||
      parallel_args_.moe_ep_group_->world_size() <= 1) {
    return false;
  }
  if (!tp_pg_ || tp_pg_->world_size() != 1) {
    return false;
  }
  if (is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    return false;
  }
  const int32_t mode = fused_mc2_mode();
  if (mode == 1) {
    if (input_params.enable_graph && !dispatch_ffn_combine_prepared_) {
      return false;
    }
    return is_w8a8_dynamic_quant(resolved_moe_quant_method_) &&
           xllm::kernel::has_dispatch_ffn_combine() && w13_is_loaded_ &&
           w2_is_loaded_ && w13_scale_is_loaded_ && w2_scale_is_loaded_ &&
           hidden_act_ == xllm::kernel::kActModeSilu && is_gated_;
  }
  if (!all_dp_ranks_are_decode(input_params)) {
    return false;
  }
  if (mode == 2) {
    if (input_params.enable_graph && !dispatch_gmm_combine_decode_prepared_) {
      return false;
    }
    return is_w8a8_dynamic_quant(resolved_moe_quant_method_) &&
           xllm::kernel::has_dispatch_gmm_combine_decode() && w13_is_loaded_ &&
           w2_is_loaded_ && w13_scale_is_loaded_ && w2_scale_is_loaded_ &&
           hidden_act_ == xllm::kernel::kActModeSilu && is_gated_;
  }
  return xllm::kernel::has_moe_distribute_dispatch_combine_v2();
}

int32_t FusedMoEImpl::fused_mc2_mode() const {
  const int32_t mode = ::xllm::KernelConfig::get_instance().enable_fused_mc2();
  CHECK_GE(mode, 0) << "--enable_fused_mc2 must be 0, 1, or 2.";
  CHECK_LE(mode, 2) << "--enable_fused_mc2 must be 0, 1, or 2.";
  return mode;
}

bool FusedMoEImpl::prepare_dispatch_ffn_combine_inputs() {
  if (fused_mc2_mode() != 1) {
    return false;
  }
  if (!is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    return false;
  }
  if (!xllm::kernel::has_dispatch_ffn_combine()) {
    return false;
  }
  if (!(w13_is_loaded_ && w2_is_loaded_ && w13_scale_is_loaded_ &&
        w2_scale_is_loaded_)) {
    return false;
  }
  if (hidden_act_ != xllm::kernel::kActModeSilu || !is_gated_) {
    return false;
  }
  if (dispatch_ffn_combine_prepared_) {
    return true;
  }

  ensure_group_gemm_weight_layout(w13_,
                                  w13_group_gemm_layout_prepared_,
                                  hidden_size_,
                                  local_intermediate_size_ * 2,
                                  "w13");
  ensure_group_gemm_weight_layout(w2_,
                                  w2_group_gemm_layout_prepared_,
                                  local_intermediate_size_,
                                  hidden_size_,
                                  "w2");
  ensure_contiguous_for_fused_mc2(w13_);
  ensure_contiguous_for_fused_mc2(w2_);
  empty_cache_for_tensor(w13_);
  empty_cache_for_tensor(w2_);
  maybe_trans_nz(w13_);
  maybe_trans_nz(w2_);
  w13_group_gemm_layout_prepared_ = false;
  w2_group_gemm_layout_prepared_ = false;
  dispatch_ffn_w13_scale_ =
      convert_fp32_scale_to_int64(w13_scale_).contiguous();
  dispatch_ffn_w2_scale_ = convert_fp32_scale_to_int64(w2_scale_).contiguous();
  empty_cache_for_tensor(dispatch_ffn_w13_scale_);
  empty_cache_for_tensor(dispatch_ffn_w2_scale_);
  dispatch_ffn_combine_prepared_ = true;
  return true;
}

bool FusedMoEImpl::prepare_dispatch_gmm_combine_decode_inputs() {
  if (fused_mc2_mode() != 2) {
    return false;
  }
  if (!is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    return false;
  }
  if (!xllm::kernel::has_dispatch_gmm_combine_decode()) {
    return false;
  }
  if (!(w13_is_loaded_ && w2_is_loaded_ && w13_scale_is_loaded_ &&
        w2_scale_is_loaded_)) {
    return false;
  }
  if (hidden_act_ != xllm::kernel::kActModeSilu || !is_gated_) {
    return false;
  }
  if (dispatch_gmm_combine_decode_prepared_) {
    return true;
  }

  ensure_group_gemm_weight_layout(w13_,
                                  w13_group_gemm_layout_prepared_,
                                  hidden_size_,
                                  local_intermediate_size_ * 2,
                                  "w13");
  ensure_group_gemm_weight_layout(w2_,
                                  w2_group_gemm_layout_prepared_,
                                  local_intermediate_size_,
                                  hidden_size_,
                                  "w2");
  ensure_contiguous_for_fused_mc2(w13_);
  ensure_contiguous_for_fused_mc2(w2_);
  empty_cache_for_tensor(w13_);
  empty_cache_for_tensor(w2_);
  maybe_trans_nz(w13_);
  maybe_trans_nz(w2_);
  w13_group_gemm_layout_prepared_ = false;
  w2_group_gemm_layout_prepared_ = false;
  w13_scale_ = w13_scale_.to(torch::kFloat32).contiguous();
  w2_scale_ = w2_scale_.contiguous();
  empty_cache_for_tensor(w13_scale_);
  empty_cache_for_tensor(w2_scale_);
  dispatch_gmm_combine_decode_prepared_ = true;
  return true;
}

torch::Tensor FusedMoEImpl::forward_with_dispatch_ffn_combine(
    const torch::Tensor& input_2d,
    const torch::Tensor& weights_2d,
    const torch::Tensor& ids_2d,
    const torch::Tensor& active_token_mask,
    at::IntArrayRef hidden_states_shape,
    const MoeExecutionInput& input_params) {
  std::vector<torch::Tensor> weight1_list = {w13_};
  std::vector<torch::Tensor> weight2_list = {w2_};
  std::vector<torch::Tensor> scale1_list = {dispatch_ffn_w13_scale_};
  std::vector<torch::Tensor> scale2_list = {dispatch_ffn_w2_scale_};

  xllm::kernel::DispatchFFNCombineParams params;
  params.x = input_2d;
  params.weight1 = torch::TensorList(weight1_list);
  params.weight2 = torch::TensorList(weight2_list);
  params.expert_ids = ids_2d;
  params.scale1 = torch::TensorList(scale1_list);
  params.scale2 = torch::TensorList(scale2_list);
  params.probs = weights_2d;
  params.x_active_mask = active_token_mask;
  params.group = get_mc2_group_name();
  params.max_output_size = dsv4_eplb::dispatch_ffn_max_output_size(
      input_2d.size(0), topk_, parallel_args_.moe_ep_group_->world_size());
  if (use_prefill_cp_dispatch(input_params)) {
    constexpr int64_t kPrefillDispatchCapacity = 65536;
    params.max_output_size =
        std::max<int64_t>(params.max_output_size, kPrefillDispatchCapacity);
  }
  CHECK_GT(params.max_output_size, 0)
      << "DispatchFFNCombine requires a valid token capacity.";
  params.swiglu_limit = swiglu_limit_;
  params.output = torch::empty_like(input_2d);
  params.expert_token_nums = torch::empty(
      {local_physical_experts_num()}, ids_2d.options().dtype(torch::kInt32));

  torch::Tensor final_hidden_states_2d;
  torch::Tensor expert_token_nums;
  std::tie(final_hidden_states_2d, expert_token_nums) =
      xllm::kernel::dispatch_ffn_combine(params);
  record_eplb_dispatch_expert_load(expert_token_nums, input_params);
  return final_hidden_states_2d.reshape(hidden_states_shape);
}

torch::Tensor FusedMoEImpl::forward_with_dispatch_gmm_combine_decode(
    const torch::Tensor& input_2d,
    const torch::Tensor& weights_2d,
    const torch::Tensor& ids_2d,
    const torch::Tensor& active_token_mask,
    at::IntArrayRef hidden_states_shape,
    int64_t global_bs,
    const MoeExecutionInput& input_params) {
  std::vector<torch::Tensor> weight1_list = {w13_};
  std::vector<torch::Tensor> weight2_list = {w2_};
  std::vector<torch::Tensor> scale1_list = {w13_scale_};
  std::vector<torch::Tensor> scale2_list = {w2_scale_};

  xllm::kernel::DispatchGmmCombineDecodeParams params;
  params.x = input_2d;
  params.expert_ids = ids_2d;
  params.gmm1_permuted_weight = torch::TensorList(weight1_list);
  params.gmm1_permuted_weight_scale = torch::TensorList(scale1_list);
  params.gmm2_weight = torch::TensorList(weight2_list);
  params.gmm2_weight_scale = torch::TensorList(scale2_list);
  params.expert_scales = weights_2d;
  params.x_active_mask = active_token_mask;
  params.group_ep = get_mc2_group_name();
  params.ep_rank_size = parallel_args_.moe_ep_group_->world_size();
  params.ep_rank_id = parallel_args_.moe_ep_group_->rank();
  params.moe_expert_num = global_physical_experts_num();
  params.shared_expert_num = 0;
  params.shared_expert_rank_num = 0;
  params.quant_mode = 0;
  params.global_bs = global_bs;

  torch::Tensor final_hidden_states_2d;
  torch::Tensor expert_token_nums;
  std::tie(final_hidden_states_2d, expert_token_nums) =
      xllm::kernel::dispatch_gmm_combine_decode(params);
  record_eplb_dispatch_expert_load(expert_token_nums, input_params);
  return final_hidden_states_2d.reshape(hidden_states_shape);
}

const std::string& FusedMoEImpl::get_mc2_group_name() {
  if (mc2_group_name_.empty()) {
    CHECK(parallel_args_.mc2_group_ != nullptr)
        << "DeepSeek-V4 fused MC2 requires a dedicated MC2 process group.";
    mc2_group_name_ = parallel_args_.mc2_group_->hccl_comm_name();
    CHECK(!mc2_group_name_.empty())
        << "DeepSeek-V4 fused MC2 requires a valid HCCL process-group name.";
  }
  return mc2_group_name_;
}

const std::string& FusedMoEImpl::get_moe_ep_process_group_name() {
  if (moe_ep_process_group_name_.empty()) {
    CHECK(parallel_args_.moe_ep_group_ != nullptr)
        << "DeepSeek-V4 NPU EP2 dispatch/combine requires moe_ep_group.";
    moe_ep_process_group_name_ = parallel_args_.moe_ep_group_->hccl_comm_name();
    CHECK(!moe_ep_process_group_name_.empty())
        << "DeepSeek-V4 NPU EP2 dispatch/combine requires a valid HCCL "
           "process-group name.";
  }
  return moe_ep_process_group_name_;
}

torch::Tensor FusedMoEImpl::forward_with_selected_experts_ep2(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    const MoeExecutionInput& input_params) {
  const auto hidden_states_shape = hidden_states.sizes();
  auto input_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)}).contiguous();
  auto weights_2d =
      topk_weights.reshape({-1, topk_}).to(torch::kFloat32).contiguous();
  auto ids_2d = remap_expert_ids_for_eplb(
      topk_ids.reshape({-1, topk_}).to(torch::kInt32).contiguous());
  CHECK_EQ(weights_2d.size(0), input_2d.size(0))
      << "topk_weights token count mismatch, expected " << input_2d.size(0)
      << ", got " << weights_2d.size(0);
  CHECK_EQ(ids_2d.size(0), input_2d.size(0))
      << "topk_ids token count mismatch, expected " << input_2d.size(0)
      << ", got " << ids_2d.size(0);

  const auto ep_world_size = parallel_args_.moe_ep_group_->world_size();
  const auto ep_rank_id = parallel_args_.moe_ep_group_->rank();
  torch::Tensor active_token_mask;
  if (enable_eplb_) {
    const int32_t dp_rank =
        parallel_args_.dp_local_process_group_ == nullptr
            ? 0
            : parallel_args_.dp_local_process_group_->rank();
    active_token_mask = dsv4_eplb::select_ep2_active_token_mask(
        input_params.expert.eplb_decode_token_mask,
        input_2d.size(0),
        input_params.parallel.dp_global_token_nums,
        dp_rank,
        all_dp_ranks_are_decode(input_params));
  }
  const bool decode_only =
      parallel_args_.eplb_worker_config().use_decode_only_load;
  if (decode_only && !all_dp_ranks_are_decode(input_params)) {
    record_eplb_expert_load(
        ids_2d, input_params, /*routed_tokens_are_dp_gathered=*/false);
  }
  int64_t global_bs = input_2d.size(0) * ep_world_size;
  if (parallel_args_.dp_size() > 1 &&
      !input_params.parallel.dp_global_token_nums.empty()) {
    // The dispatch/combine operators accept 0 as auto global batch size.
    // Explicit sums are wrong for uneven DP batches such as graph warmup with
    // one active DP rank and one empty DP rank.
    global_bs = 0;
  }

  if (dispatch_ffn_combine_prepared_) {
    const auto& dp_tokens = input_params.parallel.raw_dp_global_token_nums;
    if (use_prefill_cp_dispatch(input_params)) {
      const auto& sequence_counts =
          input_params.parallel.dp_global_sequence_nums;
      const int64_t real_rows = input_2d.size(0);
      const int64_t cp_size = parallel_args_.cp_size();
      const int64_t max_batch_rows = std::max<int64_t>(
          *std::max_element(dp_tokens.begin(), dp_tokens.end()), 1);
      const int64_t padded_rows = dsv4_eplb::prefill_cp_padded_rows(
          max_batch_rows,
          *std::max_element(sequence_counts.begin(), sequence_counts.end()),
          cp_size);
      CHECK_LE(real_rows, padded_rows);
      const int32_t dp_rank =
          parallel_args_.dp_local_process_group_ == nullptr
              ? 0
              : parallel_args_.dp_local_process_group_->rank();
      CHECK_GE(dp_rank, 0);
      CHECK_LT(static_cast<size_t>(dp_rank), dp_tokens.size());
      const int64_t active_rows = dp_tokens[dp_rank] > 0 ? real_rows : 0;
      const int64_t padding = padded_rows - real_rows;
      if (padding > 0) {
        input_2d = torch::constant_pad_nd(input_2d, {0, 0, 0, padding}, 0);
        ids_2d = torch::constant_pad_nd(ids_2d, {0, 0, 0, padding}, 0);
        weights_2d = torch::constant_pad_nd(weights_2d, {0, 0, 0, padding}, 0);
      }
      active_token_mask =
          torch::arange(padded_rows, ids_2d.options()).lt(active_rows);
      auto output = forward_with_dispatch_ffn_combine(input_2d,
                                                      weights_2d,
                                                      ids_2d,
                                                      active_token_mask,
                                                      input_2d.sizes(),
                                                      input_params);
      if (active_rows == 0) {
        return torch::zeros_like(hidden_states);
      }
      return output.slice(0, 0, real_rows).reshape(hidden_states_shape);
    }
    return forward_with_dispatch_ffn_combine(input_2d,
                                             weights_2d,
                                             ids_2d,
                                             active_token_mask,
                                             hidden_states_shape,
                                             input_params);
  }
  if (dispatch_gmm_combine_decode_prepared_) {
    return forward_with_dispatch_gmm_combine_decode(input_2d,
                                                    weights_2d,
                                                    ids_2d,
                                                    active_token_mask,
                                                    hidden_states_shape,
                                                    global_bs,
                                                    input_params);
  }
  xllm::kernel::MoeDistributeDispatchV2Params dispatch_params;
  dispatch_params.x = input_2d;
  dispatch_params.expert_ids = ids_2d;
  dispatch_params.expert_scales = weights_2d;
  dispatch_params.x_active_mask = active_token_mask;
  dispatch_params.group_ep = get_moe_ep_process_group_name();
  dispatch_params.ep_world_size = ep_world_size;
  dispatch_params.ep_rank_id = ep_rank_id;
  dispatch_params.moe_expert_num = global_physical_experts_num();
  dispatch_params.tp_world_size = 0;
  dispatch_params.tp_rank_id = 0;
  dispatch_params.expert_shard_type = 0;
  dispatch_params.shared_expert_num = 1;
  dispatch_params.shared_expert_rank_num = 0;
  dispatch_params.quant_mode = 0;
  dispatch_params.global_bs = global_bs;
  dispatch_params.expert_token_nums_type = 1;

  auto [expand_hidden_states,
        dynamic_scale,
        assist_info_for_combine,
        group_list,
        ep_send_counts,
        tp_send_counts,
        expand_scales] =
      xllm::kernel::moe_distribute_dispatch_v2(dispatch_params);
  (void)dynamic_scale;
  record_eplb_dispatch_expert_load(group_list, input_params);

  torch::Tensor gemm1_out;
  torch::Tensor gemm2_out;
  const auto hidden_states_dtype = hidden_states.dtype().toScalarType();
  if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
    CHECK(w13_scale_is_loaded_ && w13_scale_.defined())
        << "w13_scale is required for W8A8 EP2 dispatch/combine.";
    CHECK(w2_scale_is_loaded_ && w2_scale_.defined())
        << "w2_scale is required for W8A8 EP2 dispatch/combine.";

    xllm::kernel::NpuQuantizeParams quant_params;
    quant_params.input = expand_hidden_states;
    torch::Tensor quantized_expand_hidden_states;
    std::optional<torch::Tensor> pertoken_scale;
    std::tie(quantized_expand_hidden_states, pertoken_scale) =
        xllm::kernel::dynamic_quant(quant_params);
    CHECK(pertoken_scale.has_value() && pertoken_scale->defined())
        << "dynamic_quant must return per-token scale for W8A8 EP2 MoE.";

    ensure_group_gemm_weight_layout(w13_,
                                    w13_group_gemm_layout_prepared_,
                                    quantized_expand_hidden_states.size(1),
                                    local_intermediate_size_ * 2,
                                    "w13");

    torch::Tensor act_quantized;
    torch::Tensor act_scale;
    auto group_list_i64 = group_list.to(torch::kInt64);
    std::vector<torch::Tensor> x_list = {quantized_expand_hidden_states};
    std::vector<torch::Tensor> weight_list = {w13_};
    xllm::kernel::GroupGemmParams group_gemm_params;
    group_gemm_params.x_list = torch::TensorList(x_list);
    group_gemm_params.weight_list = torch::TensorList(weight_list);
    group_gemm_params.group_list = group_list_i64;
    group_gemm_params.split_item = 2;
    group_gemm_params.group_type = 0;
    group_gemm_params.group_list_type = 1;
    group_gemm_params.output_dtype = torch::kInt32;
    gemm1_out = xllm::kernel::group_gemm(group_gemm_params);

    xllm::kernel::DequantSwigluQuantParams params;
    params.x = gemm1_out;
    params.weight_scale = w13_scale_;
    params.activation_scale = pertoken_scale.value();
    params.group_index = group_list_i64;
    params.activate_left = true;
    params.quant_mode = 1;
    apply_ds_v4_dequant_swiglu_quant_v2_params(params, swiglu_limit_);
    std::tie(act_quantized, act_scale) =
        xllm::kernel::dequant_swiglu_quant(params);

    ensure_group_gemm_weight_layout(w2_,
                                    w2_group_gemm_layout_prepared_,
                                    act_quantized.size(1),
                                    hidden_size_,
                                    "w2");
    {
      std::vector<torch::Tensor> x_list = {act_quantized};
      std::vector<torch::Tensor> weight_list = {w2_};
      std::vector<torch::Tensor> scale_list = {w2_scale_};
      std::vector<torch::Tensor> per_token_scale_list = {act_scale};
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.x_list = torch::TensorList(x_list);
      group_gemm_params.weight_list = torch::TensorList(weight_list);
      group_gemm_params.scale_list = torch::TensorList(scale_list);
      group_gemm_params.per_token_scale_list =
          torch::TensorList(per_token_scale_list);
      group_gemm_params.group_list = group_list_i64;
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      group_gemm_params.output_dtype = hidden_states_dtype;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  } else {
    {
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.a = expand_hidden_states;
      ensure_group_gemm_weight_layout(w13_,
                                      w13_group_gemm_layout_prepared_,
                                      expand_hidden_states.size(1),
                                      local_intermediate_size_ * 2,
                                      "w13");
      group_gemm_params.b = w13_;
      group_gemm_params.group_list = group_list.to(torch::kInt64);
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      gemm1_out = xllm::kernel::group_gemm(group_gemm_params);
    }

    torch::Tensor act_out;
    act_->forward(gemm1_out, act_out);

    {
      xllm::kernel::GroupGemmParams group_gemm_params;
      group_gemm_params.a = act_out;
      ensure_group_gemm_weight_layout(w2_,
                                      w2_group_gemm_layout_prepared_,
                                      act_out.size(1),
                                      hidden_size_,
                                      "w2");
      group_gemm_params.b = w2_;
      group_gemm_params.group_list = group_list.to(torch::kInt64);
      group_gemm_params.split_item = 2;
      group_gemm_params.group_type = 0;
      group_gemm_params.group_list_type = 1;
      gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
    }
  }

  xllm::kernel::MoeDistributeCombineV2Params combine_params;
  combine_params.expand_x = gemm2_out;
  combine_params.expert_ids = ids_2d;
  combine_params.assist_info_for_combine = assist_info_for_combine;
  combine_params.ep_send_counts = ep_send_counts;
  combine_params.expert_scales = weights_2d;
  combine_params.tp_send_counts = tp_send_counts;
  combine_params.x_active_mask = active_token_mask;
  combine_params.expand_scales = expand_scales;
  combine_params.group_ep = get_moe_ep_process_group_name();
  combine_params.ep_world_size = ep_world_size;
  combine_params.ep_rank_id = ep_rank_id;
  combine_params.moe_expert_num = global_physical_experts_num();
  combine_params.tp_world_size = 0;
  combine_params.tp_rank_id = 0;
  combine_params.expert_shard_type = 0;
  combine_params.shared_expert_num = 1;
  combine_params.shared_expert_rank_num = 0;
  combine_params.global_bs = global_bs;
  auto final_hidden_states_2d =
      xllm::kernel::moe_distribute_combine_v2(combine_params);

  return final_hidden_states_2d.reshape(hidden_states_shape);
}

torch::Tensor FusedMoEImpl::forward_with_selected_experts(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    const MoeExecutionInput& input_params) {
  torch::Tensor input = hidden_states;
  torch::Tensor selected_topk_weights = topk_weights;
  torch::Tensor selected_topk_ids = topk_ids;
  prepare_dispatch_ffn_combine_inputs();
  prepare_dispatch_gmm_combine_decode_inputs();
  const bool use_ep2_dispatch_combine =
      can_use_ep2_dispatch_combine(input_params, input);
  if (use_ep2_dispatch_combine) {
    std::optional<torch::Tensor> shared_output = std::nullopt;
    if (n_shared_experts_ > 0) {
      shared_output = shared_experts_(input);
      if (should_apply_shared_expert_gate(shared_expert_gate_,
                                          is_deepseek_v4_,
                                          shared_expert_gate_is_loaded_)) {
        auto gate = torch::sigmoid(shared_expert_gate_->forward(input));
        if (shared_output.has_value()) {
          torch::Tensor res = gate * shared_output.value();
          shared_output = res;
        }
      }
    }
    auto output = forward_with_selected_experts_ep2(
        input, selected_topk_weights, selected_topk_ids, input_params);
    if (shared_output.has_value()) {
      output = output + shared_output.value();
    }
    return output;
  }

  bool need_slice = false;
  const bool use_mega_moe = should_use_mega_moe(input_params, input.size(0));
  if (should_gather_dp_inputs_for_moe() && !use_mega_moe) {
    input = parallel_state::gather(input,
                                   parallel_args_.dp_local_process_group_,
                                   input_params.parallel.dp_global_token_nums);
    selected_topk_weights =
        parallel_state::gather(selected_topk_weights,
                               parallel_args_.dp_local_process_group_,
                               input_params.parallel.dp_global_token_nums);
    selected_topk_ids =
        parallel_state::gather(selected_topk_ids,
                               parallel_args_.dp_local_process_group_,
                               input_params.parallel.dp_global_token_nums);
    need_slice = true;
  }

  int64_t hidden_rows = input.reshape({-1, input.size(-1)}).size(0);
  torch::Tensor weights_2d = selected_topk_weights.reshape({-1, topk_});
  torch::Tensor ids_2d = selected_topk_ids.reshape({-1, topk_});
  CHECK_EQ(weights_2d.size(0), hidden_rows)
      << "topk_weights token count mismatch, expected " << hidden_rows
      << ", got " << weights_2d.size(0);
  CHECK_EQ(ids_2d.size(0), hidden_rows)
      << "topk_ids token count mismatch, expected " << hidden_rows << ", got "
      << ids_2d.size(0);

  preselected_experts_ =
      std::make_pair(weights_2d.to(input.dtype()), ids_2d.to(torch::kInt32));

  std::optional<torch::Tensor> shared_output = std::nullopt;
  if (n_shared_experts_ > 0) {
    shared_output = shared_experts_(input);
    if (should_apply_shared_expert_gate(shared_expert_gate_,
                                        is_deepseek_v4_,
                                        shared_expert_gate_is_loaded_)) {
      torch::Tensor gate = torch::sigmoid(shared_expert_gate_->forward(input));
      if (shared_output.has_value()) {
        torch::Tensor res = gate * shared_output.value();
        shared_output = res;
      }
    }
  }

  std::vector<int64_t> router_shape = input.sizes().vec();
  router_shape.back() = num_total_experts_;
  torch::Tensor router_logits = torch::empty(router_shape, input.options());
  torch::Tensor output = forward_expert(
      input, router_logits, shared_output, input_params, use_mega_moe);
  preselected_experts_ = std::nullopt;

  if (need_slice) {
    const std::vector<int32_t>& dp_tokens =
        input_params.parallel.dp_global_token_nums;
    int64_t dp_rank = parallel_args_.dp_local_process_group_->rank();
    int64_t start = std::accumulate(
        dp_tokens.begin(), dp_tokens.begin() + dp_rank, int64_t{0});
    int64_t end = start + dp_tokens[dp_rank];
    output = output.slice(0, start, end);
  }
  return output;
}

void FusedMoEImpl::load_e_score_correction_bias(const StateDict& state_dict) {
  if (e_score_correction_bias_.defined() &&
      !e_score_correction_bias_is_loaded_) {
    LOAD_WEIGHT(e_score_correction_bias);
  }
}

void FusedMoEImpl::preprocess_w4a8_dynamic_weights() {
  if (w4a8_dynamic_preprocessed_ ||
      !is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    return;
  }

  CHECK_EQ(quant_args_.quant_version(), "1.0.0")
      << "W4A8_DYNAMIC only supports quant_version 1.0.0, got "
      << (quant_args_.quant_version().empty() ? "<empty>"
                                              : quant_args_.quant_version());
  const bool base_loaded = w13_is_loaded_ && w2_is_loaded_ &&
                           w13_scale_is_loaded_ && w2_scale_is_loaded_;
  if (!base_loaded) {
    return;
  }
  if (quant_args_.group_size() > 0 &&
      !(w13_scale_second_is_loaded_ && w2_scale_second_is_loaded_)) {
    return;
  }
  if (!(w13_scale_bias_is_loaded_ && w2_scale_bias_is_loaded_)) {
    return;
  }

  xllm::kernel::W4A8DynamicMoePreprocessParams params;
  params.w13_weight = w13_;
  params.w2_weight = w2_;
  params.w13_weight_scale = w13_scale_;
  params.w2_weight_scale = w2_scale_;
  params.w13_weight_scale_second =
      w13_scale_second_is_loaded_
          ? std::optional<torch::Tensor>(w13_scale_second_)
          : std::nullopt;
  params.w2_weight_scale_second =
      w2_scale_second_is_loaded_
          ? std::optional<torch::Tensor>(w2_scale_second_)
          : std::nullopt;
  params.w13_scale_bias = w13_scale_bias_is_loaded_
                              ? std::optional<torch::Tensor>(w13_scale_bias_)
                              : std::nullopt;
  params.w2_scale_bias = w2_scale_bias_is_loaded_
                             ? std::optional<torch::Tensor>(w2_scale_bias_)
                             : std::nullopt;
  params.group_size = quant_args_.group_size();

  torch::Tensor processed_w13;
  torch::Tensor processed_w2;
  torch::Tensor processed_w13_scale;
  torch::Tensor processed_w2_scale;
  std::optional<torch::Tensor> processed_w13_scale_bias;
  std::optional<torch::Tensor> processed_w2_scale_bias;
  std::tie(processed_w13,
           processed_w2,
           processed_w13_scale,
           processed_w2_scale,
           processed_w13_scale_bias,
           processed_w2_scale_bias) =
      xllm::kernel::w4a8_dynamic_moe_preprocess(params);

  w13_.set_data(processed_w13);
  w2_.set_data(processed_w2);
  w13_scale_.set_data(processed_w13_scale);
  w2_scale_.set_data(processed_w2_scale);
  if (processed_w13_scale_bias.has_value() &&
      processed_w13_scale_bias->defined()) {
    w13_scale_bias_.set_data(processed_w13_scale_bias.value());
    w13_scale_bias_is_loaded_ = true;
  }
  if (processed_w2_scale_bias.has_value() &&
      processed_w2_scale_bias->defined()) {
    w2_scale_bias_.set_data(processed_w2_scale_bias.value());
    w2_scale_bias_is_loaded_ = true;
  }
  w4a8_dynamic_preprocessed_ = true;
  clear_w4a8_dynamic_source_weight_cache();
}

void FusedMoEImpl::clear_w4a8_dynamic_source_weight_cache() {
  w1_ = torch::Tensor();
  w3_ = torch::Tensor();
  w1_scale_ = torch::Tensor();
  w3_scale_ = torch::Tensor();
  w1_scale_second_ = torch::Tensor();
  w3_scale_second_ = torch::Tensor();
  w1_scale_bias_ = torch::Tensor();
  w3_scale_bias_ = torch::Tensor();
  w13_scale_second_ = torch::Tensor();
  w2_scale_second_ = torch::Tensor();

  w1_is_loaded_ = false;
  w3_is_loaded_ = false;
  w1_scale_is_loaded_ = false;
  w3_scale_is_loaded_ = false;
  w1_scale_second_is_loaded_ = false;
  w3_scale_second_is_loaded_ = false;
  w1_scale_bias_is_loaded_ = false;
  w3_scale_bias_is_loaded_ = false;
  w13_scale_second_is_loaded_ = false;
  w2_scale_second_is_loaded_ = false;

  w1_list_.clear();
  w3_list_.clear();
  w1_scale_list_.clear();
  w3_scale_list_.clear();
  w1_scale_second_list_.clear();
  w3_scale_second_list_.clear();
  w1_scale_bias_list_.clear();
  w3_scale_bias_list_.clear();
  w13_scale_second_list_.clear();
  w2_scale_second_list_.clear();
}

void FusedMoEImpl::load_experts(const StateDict& state_dict) {
  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();
  const int64_t start_expert_id = start_expert_id_;
  const int64_t num_experts_per_rank = num_experts_per_rank_;
  if (w4a8_dynamic_preprocessed_ &&
      is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    // Routed expert weights have been fully materialized and packed.
    // Subsequent shards may still carry shared-expert tensors only.
    return;
  }
  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  if (is_smoothquant_) {
    LOAD_MOE_FUSED_WEIGHT("qweight", w1, w3, w13);
    LOAD_MOE_FUSED_WEIGHT("per_channel_scale", w1_scale, w3_scale, w13_scale);
    LOAD_MOE_WEIGHT("up_proj.", "smooth", input_smooth, -1);
    LOAD_MOE_WEIGHT("down_proj.", "qweight", w2, 1);
    LOAD_MOE_WEIGHT("down_proj.", "per_channel_scale", w2_scale, -1);
    LOAD_MOE_WEIGHT("down_proj.", "smooth", act_smooth, 0);
    expand_eplb_weight_storage();
    return;
  }

  LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
  if (!w13_is_loaded_) {
    prefixes = {"w1.", "w3."};
    LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
  }
  LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
  if (!w2_is_loaded_) {
    LOAD_MOE_WEIGHT("w2.", "weight", w2, 1);
  }
  // Some Qwen3.5-MoE checkpoints store expert weights in fused tensors
  // (gate_up_proj / down_proj). Fall back to this format when split
  // gate_proj/up_proj tensors are absent.
  if (!w13_is_loaded_) {
    w13_is_loaded_ = load_fused_gate_up_fallback(state_dict,
                                                 rank,
                                                 world_size,
                                                 start_expert_id,
                                                 num_experts_per_rank,
                                                 w13_);
  }
  if (!w2_is_loaded_) {
    w2_is_loaded_ = load_fused_down_fallback(state_dict,
                                             rank,
                                             world_size,
                                             start_expert_id,
                                             num_experts_per_rank,
                                             w2_);
  }

  if (is_supported_dynamic_moe_quant_method(resolved_moe_quant_method_)) {
    prefixes = {"gate_proj.", "up_proj."};
    LOAD_MOE_FUSED_WEIGHT("weight_scale", w1_scale, w3_scale, w13_scale);
    if (!w13_scale_is_loaded_) {
      prefixes = {"w1.", "w3."};
      LOAD_MOE_FUSED_WEIGHT("weight_scale", w1_scale, w3_scale, w13_scale);
    }
    LOAD_MOE_WEIGHT("down_proj.", "weight_scale", w2_scale, -1);
    if (!w2_scale_is_loaded_) {
      LOAD_MOE_WEIGHT("w2.", "weight_scale", w2_scale, -1);
    }
    if (is_w8a8_dynamic_quant(resolved_moe_quant_method_)) {
      if (!w13_scale_is_loaded_) {
        w13_scale_is_loaded_ =
            load_fused_up_scale_fallback(state_dict,
                                         rank,
                                         world_size,
                                         start_expert_id,
                                         num_experts_per_rank,
                                         w13_scale_);
      }
      if (!w2_scale_is_loaded_) {
        w2_scale_is_loaded_ = load_fused_down_scale_fallback(
            state_dict, start_expert_id, num_experts_per_rank, w2_scale_);
      }
    }
  }

  if (is_w4a8_dynamic_quant_method(resolved_moe_quant_method_)) {
    if (quant_args_.group_size() > 0) {
      prefixes = {"gate_proj.", "up_proj."};
      LOAD_MOE_FUSED_WEIGHT("weight_scale_second",
                            w1_scale_second,
                            w3_scale_second,
                            w13_scale_second);
      if (!w13_scale_second_is_loaded_) {
        prefixes = {"w1.", "w3."};
        LOAD_MOE_FUSED_WEIGHT("weight_scale_second",
                              w1_scale_second,
                              w3_scale_second,
                              w13_scale_second);
      }
      LOAD_MOE_WEIGHT("down_proj.", "weight_scale_second", w2_scale_second, 1);
      if (!w2_scale_second_is_loaded_) {
        LOAD_MOE_WEIGHT("w2.", "weight_scale_second", w2_scale_second, 1);
      }
    }

    prefixes = {"gate_proj.", "up_proj."};
    LOAD_MOE_FUSED_WEIGHT(
        "scale_bias", w1_scale_bias, w3_scale_bias, w13_scale_bias);
    if (!w13_scale_bias_is_loaded_) {
      prefixes = {"w1.", "w3."};
      LOAD_MOE_FUSED_WEIGHT(
          "scale_bias", w1_scale_bias, w3_scale_bias, w13_scale_bias);
    }
    LOAD_MOE_WEIGHT("down_proj.", "scale_bias", w2_scale_bias, 1);
    if (!w2_scale_bias_is_loaded_) {
      LOAD_MOE_WEIGHT("w2.", "scale_bias", w2_scale_bias, 1);
    }
  }
  expand_eplb_weight_storage();
}

void FusedMoEImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }
  resolve_quant_method_from_state_dict(state_dict);

  if (n_shared_experts_ > 0) {
    StateDict shared_expert_state =
        state_dict.get_dict_with_prefix("shared_expert.");
    if (shared_expert_state.size() == 0) {
      shared_expert_state = state_dict.get_dict_with_prefix("shared_experts.");
    }
    if (shared_expert_state.size() > 0) {
      if (has_w_style_shared_expert_weights(shared_expert_state)) {
        shared_experts_->load_state_dict(
            shared_expert_state, {"w1.", "w3."}, "w2.");
      } else {
        shared_experts_->load_state_dict(shared_expert_state);
      }
    }
    torch::Tensor weight = state_dict.get_tensor("shared_expert_gate.weight");
    if (!weight.defined()) {
      weight = state_dict.get_tensor("shared_experts_gate.weight");
    }
    if (weight.defined()) {
      weight = weight.reshape({weight.size(0), -1});
      DCHECK_EQ(shared_expert_gate_->weight.sizes(), weight.sizes())
          << "proj weight size mismatch for " << name();
      shared_expert_gate_->weight.data().copy_(weight);
      shared_expert_gate_is_loaded_ = true;
    }
  }

  // Skip internal gate loading when an external gate module (e.g.
  // DeepseekV4Gate) already handles expert routing. In that path the decoder
  // layer calls forward_with_selected_experts(), so this internal gate_ is
  // never executed and loading its weights would be redundant.
  if (!skip_gate_load_) {
    gate_->load_state_dict(state_dict.get_dict_with_prefix("gate."));
    load_e_score_correction_bias(state_dict.get_dict_with_prefix("gate."));
  }
  load_experts(state_dict.get_dict_with_prefix("experts."));
  preprocess_w4a8_dynamic_weights();
  reserve_eplb_staging_memory();
}

}  // namespace layer
}  // namespace xllm
