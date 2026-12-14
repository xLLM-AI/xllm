// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include <glog/logging.h>
#include <torch/library.h>
#include <torch/types.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "csrc/npu/ascendc_api.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

using Tensor = torch::Tensor;

// Geometry of the Ascend 910_93 KDA ReplaySSM operators.
constexpr int64_t kVerifyWidth = 8;
constexpr int64_t kNumHeads = 8;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kFeatures = kNumHeads * kHeadDim;
constexpr int64_t kCorrectionMaxElements = std::numeric_limits<int32_t>::max();

const auto& replayssm_apis() {
  static const std::array apis = {
      std::pair{"aclnnXllmKernelKdaReplayssmVerifyRecord",
                find_ascendc_api(
                    "aclnnXllmKernelKdaReplayssmVerifyRecord",
                    "aclnnXllmKernelKdaReplayssmVerifyRecordGetWorkspaceSize")},
      std::pair{
          "aclnnXllmKernelKdaReplayssmCorrectionFold",
          find_ascendc_api(
              "aclnnXllmKernelKdaReplayssmCorrectionFold",
              "aclnnXllmKernelKdaReplayssmCorrectionFoldGetWorkspaceSize")},
  };
  return apis;
}

void GetApiFunc(const char* name,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  for (const auto& [api_name, api] : replayssm_apis()) {
    if (std::string_view(name) == api_name) {
      CHECK(api.launch && api.workspace)
          << name << " is not available in this xllm-kernel OPP build";
      launch = api.launch;
      workspace = api.workspace;
      return;
    }
  }
  LOG(FATAL) << "Unknown KDA ReplaySSM ACLNN entry point: " << name;
}

bool prepare_ascendc_kda_replayssm() {
  for (const auto& [_, api] : replayssm_apis()) {
    if (!api.launch || !api.workspace) {
      return false;
    }
  }
  return true;
}

torch::Device correction_device(const Tensor& tensor) {
  CHECK(tensor.defined());
  const torch::Device device = tensor.device();
  CHECK(device.is_privateuseone()) << "ReplaySSM requires an NPU device";
  return device;
}

void check_correction_tensor(const Tensor& tensor,
                             torch::ScalarType dtype,
                             const torch::Device& device,
                             bool require_contiguous = true,
                             bool allow_empty = false) {
  CHECK(tensor.defined());
  CHECK_EQ(tensor.device(), device);
  CHECK_EQ(tensor.scalar_type(), dtype);
  const int64_t elements = tensor.numel();
  CHECK((allow_empty || elements > 0) && elements <= kCorrectionMaxElements)
      << "Invalid ReplaySSM tensor element count: " << elements;
  CHECK(!require_contiguous || tensor.is_contiguous());
  const int64_t format = at_npu::native::custom_ops::get_npu_format(tensor);
  CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCL ||
        format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW)
      << "ReplaySSM requires base NPU storage format, got " << format;
}

int64_t check_correction_state_shape(const Tensor& state) {
  constexpr int64_t trailing_dims[] = {kNumHeads, kHeadDim, kHeadDim};
  CHECK(state.dim() == 4 &&
        state.sizes().slice(1) == torch::IntArrayRef(trailing_dims))
      << "Invalid ReplaySSM state shape: " << state.sizes();
  return state.size(0);
}

struct CorrectionAddressRange {
  uintptr_t begin;
  uintptr_t end;
};

CorrectionAddressRange correction_address_range(const Tensor& tensor,
                                                int64_t span) {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(tensor.data_ptr());
  const uint64_t bytes = span * tensor.element_size();
  CHECK_LE(bytes, std::numeric_limits<uintptr_t>::max() - begin);
  return {begin, begin + bytes};
}

CorrectionAddressRange correction_address_range(const Tensor& tensor) {
  return correction_address_range(tensor, tensor.numel());
}

CorrectionAddressRange correction_record_range(const Tensor& record,
                                               int64_t num_slots) {
  const int64_t shape[] = {num_slots, kVerifyWidth, kNumHeads, kHeadDim};
  CHECK_EQ(record.sizes(), torch::IntArrayRef(shape));
  return correction_address_range(record);
}

void check_correction_disjoint(CorrectionAddressRange first,
                               CorrectionAddressRange second) {
  CHECK(first.end <= second.begin || second.end <= first.begin)
      << "ReplaySSM writable record storage must be disjoint";
}

void check_fold_disjoint(std::vector<CorrectionAddressRange>& states,
                         const std::vector<CorrectionAddressRange>& inputs) {
  std::sort(states.begin(), states.end(), [](const auto& a, const auto& b) {
    return a.begin < b.begin;
  });
  for (size_t i = 1; i < states.size(); ++i) {
    CHECK_LE(states[i - 1].end, states[i].begin)
        << "KDA correction mutable states must not overlap";
  }
  for (const CorrectionAddressRange& input : inputs) {
    auto next = std::lower_bound(
        states.begin(),
        states.end(),
        input.end,
        [](const auto& state, uintptr_t end) { return state.begin < end; });
    CHECK(next == states.begin() || std::prev(next)->end <= input.begin)
        << "KDA correction mutable state and read-only inputs must not overlap";
  }
}

void record_correction_stream(const Tensor& tensor, c10_npu::NPUStream stream) {
  c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(),
                                             stream);
}

Tensor kda_replayssm_verify_record(const Tensor& query,
                                   const Tensor& key,
                                   const Tensor& value,
                                   const Tensor& gate,
                                   const Tensor& beta,
                                   const Tensor& state,
                                   const Tensor& a_log,
                                   const Tensor& dt_bias,
                                   const Tensor& state_indices,
                                   Tensor normalized_keys,
                                   Tensor corrections,
                                   Tensor decays,
                                   double scale) {
  const torch::Device device = correction_device(query);
  check_correction_tensor(
      query, torch::kBFloat16, device, /*require_contiguous=*/false);
  CHECK_EQ(query.dim(), 3);
  const int64_t num_tokens = query.size(0);
  const int64_t token_stride = query.stride(0);
  const int64_t qkv_shape[] = {num_tokens, kNumHeads, kHeadDim};
  const int64_t qkv_strides[] = {token_stride, kHeadDim, 1};
  CHECK_EQ(query.sizes(), torch::IntArrayRef(qkv_shape));
  CHECK_EQ(query.strides(), torch::IntArrayRef(qkv_strides));
  CHECK(token_stride == kFeatures || token_stride == 3 * kFeatures);
  CHECK_EQ(num_tokens % kVerifyWidth, 0);
  for (const Tensor& tensor : {key, value}) {
    check_correction_tensor(
        tensor, torch::kBFloat16, device, /*require_contiguous=*/false);
    CHECK_EQ(tensor.sizes(), query.sizes());
    CHECK_EQ(tensor.strides(), query.strides());
  }
  const int64_t qkv_span = (num_tokens - 1) * token_stride + kFeatures;
  CHECK_LE(qkv_span, kCorrectionMaxElements);
  const int64_t num_seqs = num_tokens / kVerifyWidth;
  check_correction_tensor(state_indices, torch::kInt32, device);
  CHECK_EQ(state_indices.sizes(), torch::IntArrayRef(num_seqs));
  check_correction_tensor(gate, torch::kBFloat16, device);
  check_correction_tensor(beta, torch::kBFloat16, device);
  CHECK_EQ(gate.sizes(), query.sizes());
  const int64_t beta_shape[] = {num_tokens, kNumHeads};
  CHECK_EQ(beta.sizes(), torch::IntArrayRef(beta_shape));
  for (const Tensor& tensor :
       {state, a_log, dt_bias, normalized_keys, corrections, decays}) {
    check_correction_tensor(tensor, torch::kFloat32, device);
  }
  const int64_t num_slots = check_correction_state_shape(state);
  CHECK_EQ(a_log.sizes(), torch::IntArrayRef(kNumHeads));
  CHECK_EQ(dt_bias.sizes(), torch::IntArrayRef(kFeatures));
  const float kernel_scale = static_cast<float>(scale);
  CHECK(std::isfinite(kernel_scale) && kernel_scale > 0.0f)
      << "Invalid ReplaySSM scale: " << scale;

  const CorrectionAddressRange inputs[] = {
      correction_address_range(query, qkv_span),
      correction_address_range(key, qkv_span),
      correction_address_range(value, qkv_span),
      correction_address_range(gate),
      correction_address_range(beta),
      correction_address_range(state),
      correction_address_range(a_log),
      correction_address_range(dt_bias),
      correction_address_range(state_indices)};
  const CorrectionAddressRange records[] = {
      correction_record_range(normalized_keys, num_slots),
      correction_record_range(corrections, num_slots),
      correction_record_range(decays, num_slots)};
  for (size_t i = 0; i < std::size(records); ++i) {
    for (const CorrectionAddressRange input : inputs) {
      check_correction_disjoint(records[i], input);
    }
    for (size_t j = 0; j < i; ++j) {
      check_correction_disjoint(records[i], records[j]);
    }
  }

  Tensor output = torch::empty(query.sizes(), query.options());
  const c10::DeviceGuard device_guard(device);
  const c10_npu::NPUStream stream =
      c10_npu::getCurrentNPUStream(device.index());
  for (const Tensor& tensor : {query,
                               key,
                               value,
                               gate,
                               beta,
                               state,
                               a_log,
                               dt_bias,
                               state_indices,
                               normalized_keys,
                               corrections,
                               decays,
                               output}) {
    record_correction_stream(tensor, stream);
  }
  EXEC_NPU_CMD_EXT(aclnnXllmKernelKdaReplayssmVerifyRecord,
                   query,
                   key,
                   value,
                   gate,
                   beta,
                   state,
                   a_log,
                   dt_bias,
                   state_indices,
                   scale,
                   token_stride,
                   normalized_keys,
                   corrections,
                   decays,
                   output);
  return output;
}

void kda_replayssm_correction_fold(const std::vector<Tensor>& states,
                                   const std::vector<Tensor>& normalized_keys,
                                   const std::vector<Tensor>& corrections,
                                   const std::vector<Tensor>& decays,
                                   const Tensor& state_indices,
                                   const Tensor& accepted_lengths) {
  CHECK(!states.empty());
  CHECK_EQ(normalized_keys.size(), states.size());
  CHECK_EQ(corrections.size(), states.size());
  CHECK_EQ(decays.size(), states.size());
  const torch::Device device = correction_device(states.front());
  check_correction_tensor(state_indices,
                          torch::kInt32,
                          device,
                          /*require_contiguous=*/true,
                          /*allow_empty=*/true);
  check_correction_tensor(accepted_lengths,
                          torch::kInt32,
                          device,
                          /*require_contiguous=*/true,
                          /*allow_empty=*/true);
  CHECK_EQ(state_indices.dim(), 1);
  CHECK_EQ(accepted_lengths.sizes(), state_indices.sizes());
  const int64_t num_seqs = state_indices.numel();
  if (num_seqs == 0) {
    return;
  }
  CHECK_LE(states.size(), kCorrectionMaxElements / kNumHeads / num_seqs);
  const int64_t num_layers = static_cast<int64_t>(states.size());
  const c10::DeviceGuard device_guard(device);
  const c10_npu::NPUStream stream =
      c10_npu::getCurrentNPUStream(device.index());
  std::vector<CorrectionAddressRange> state_ranges;
  std::vector<CorrectionAddressRange> input_ranges;
  state_ranges.reserve(states.size());
  input_ranges.reserve(3 * states.size() + 2);
  input_ranges.emplace_back(correction_address_range(state_indices));
  input_ranges.emplace_back(correction_address_range(accepted_lengths));
  for (int64_t layer = 0; layer < num_layers; ++layer) {
    const Tensor* tensors[] = {&states[layer],
                               &normalized_keys[layer],
                               &corrections[layer],
                               &decays[layer]};
    for (const Tensor* tensor : tensors) {
      check_correction_tensor(*tensor, torch::kFloat32, device);
      record_correction_stream(*tensor, stream);
    }
    const Tensor& state = states[layer];
    const int64_t num_slots = check_correction_state_shape(state);
    state_ranges.emplace_back(correction_address_range(state));
    for (const Tensor& record :
         {normalized_keys[layer], corrections[layer], decays[layer]}) {
      input_ranges.emplace_back(correction_record_range(record, num_slots));
    }
  }
  check_fold_disjoint(state_ranges, input_ranges);
  record_correction_stream(state_indices, stream);
  record_correction_stream(accepted_lengths, stream);
  const torch::TensorList state_list(states);
  const torch::TensorList key_list(normalized_keys);
  const torch::TensorList correction_list(corrections);
  const torch::TensorList decay_list(decays);
  EXEC_NPU_CMD_EXT(aclnnXllmKernelKdaReplayssmCorrectionFold,
                   state_list,
                   key_list,
                   correction_list,
                   decay_list,
                   state_indices,
                   accepted_lengths,
                   state_list);
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("prepare_ascendc_kda_replayssm() -> bool",
        TORCH_FN(prepare_ascendc_kda_replayssm));
  m.def(
      "kda_replayssm_verify_record(Tensor query, Tensor key, Tensor value, "
      "Tensor gate, Tensor beta, Tensor state, Tensor a_log, Tensor dt_bias, "
      "Tensor state_indices, Tensor(a!) normalized_keys, "
      "Tensor(b!) corrections, Tensor(c!) decays, float scale) -> Tensor");
  m.def(
      "kda_replayssm_correction_fold(Tensor(a!)[] states, "
      "Tensor[] normalized_keys, Tensor[] corrections, Tensor[] decays, "
      "Tensor state_indices, Tensor accepted_lengths) -> ()");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("kda_replayssm_verify_record", TORCH_FN(kda_replayssm_verify_record));
  m.impl("kda_replayssm_correction_fold",
         TORCH_FN(kda_replayssm_correction_fold));
}

}  // namespace
}  // namespace xllm_kernel
