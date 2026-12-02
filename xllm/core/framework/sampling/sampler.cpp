/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/sampling/sampler.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <optional>

#if defined(USE_NPU)
#include <torch_npu/csrc/aten/NPUGeneratorImpl.h>
#endif

#include "core/framework/config/model_config.h"
#include "core/framework/sampling/logits_processor.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/util/tensor_helper.h"

namespace xllm {
namespace {

uint64_t sampling_seed(int64_t seed, int64_t offset) {
  uint64_t value = static_cast<uint64_t>(seed) +
                   static_cast<uint64_t>(offset) * 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

torch::Generator make_sampling_generator(const torch::Device& device) {
#if defined(USE_NPU)
  if (device.type() == torch::kPrivateUse1) {
    // Native execution does not register the generic default-generator hook.
    return at_npu::detail::createNPUGenerator(device.index());
  }
#endif
  auto generator = torch::globalContext().defaultGenerator(device);
  std::lock_guard<std::mutex> lock(generator.mutex());
  return generator.clone();
}

torch::Tensor gumbel_noise_impl(const SamplingParameters* params,
                                torch::IntArrayRef sizes,
                                const torch::Device& device) {
  torch::Tensor noise = torch::empty(
      sizes, torch::TensorOptions().dtype(torch::kFloat32).device(device));
  const bool mixed = params && params->sampling_mode() == SamplingMode::MIXED;
  if (params && params->seeds().defined()) {
    CHECK(sizes.size() == 2 || sizes.size() == 3);
    const auto seeds = params->seeds().to(/*device=*/torch::kCPU);
    const auto offsets = params->seed_offsets().to(/*device=*/torch::kCPU);
    const auto random_rows =
        mixed ? params->do_sample().to(/*device=*/torch::kCPU)
              : torch::Tensor();
    const auto seed_values = seeds.accessor<const int64_t, 1>();
    const auto offset_values = offsets.accessor<const int64_t, 1>();
    const auto do_sample =
        mixed ? std::make_optional(random_rows.accessor<const bool, 1>())
              : std::nullopt;
    const int64_t num_reqs = sizes.front();
    CHECK_GE(seed_values.size(/*dim=*/0), num_reqs);
    CHECK_GE(offset_values.size(/*dim=*/0), num_reqs);
    CHECK(!do_sample || do_sample->size(/*dim=*/0) == num_reqs);
    const auto grouped_noise =
        noise.dim() == 3 ? noise : noise.unsqueeze(/*dim=*/1);
    const int64_t columns = grouped_noise.size(/*dim=*/1);
    torch::Generator generator = make_sampling_generator(device);
    for (int64_t req = 0; req < num_reqs; ++req) {
      const auto request_noise = grouped_noise[req];
      if (do_sample && !(*do_sample)[req]) {
        request_noise.fill_(/*value=*/1.0);
        continue;
      }
      const int64_t seed = seed_values[req];
      const auto row_generator =
          seed == -1 ? std::nullopt : std::optional{generator};
      const int64_t offset = row_generator ? offset_values[req] : 0;
      for (int64_t column = 0; column < columns; ++column) {
        if (row_generator) {
          generator.set_current_seed(sampling_seed(seed, offset + column));
        }
        request_noise[column].exponential_(/*lambd=*/1.0, row_generator);
      }
    }
  } else {
    noise.exponential_(/*lambd=*/1.0);
    if (mixed) {
      noise.masked_fill_(
          params->do_sample()
              .to(device, /*non_blocking=*/true)
              .logical_not()
              .view(batch_broadcast_shape(noise.size(/*dim=*/0), noise.dim())),
          /*value=*/1.0);
    }
  }
  return noise.clamp_min_(std::numeric_limits<float>::min()).log_();
}

}  // namespace

torch::Tensor gumbel_noise(const SamplingParameters& params,
                           torch::IntArrayRef sizes,
                           const torch::Device& device) {
  return gumbel_noise_impl(&params, sizes, device);
}

torch::Tensor gumbel_sample(const SamplingParameters& params,
                            const torch::Tensor& logits) {
  auto noise = gumbel_noise(params, logits.sizes(), logits.device());
  return torch::sub_out(noise, logits, noise).argmax(/*dim=*/-1);
}

torch::Tensor gumbel_sample(const torch::Tensor& logits) {
  auto noise =
      gumbel_noise_impl(/*params=*/nullptr, logits.sizes(), logits.device());
  return torch::sub_out(noise, logits, noise).argmax(/*dim=*/-1);
}

SampleOutput sample(torch::Tensor& logits, const SamplingParameters& params) {
  SampleOutput output;
  const bool return_logprobs = params.logprobs();
  const bool reranker =
      return_logprobs && ModelConfig::get_instance().enable_qwen3_reranker();
  const torch::Tensor raw_logprobs =
      return_logprobs && !reranker
          ? torch::log_softmax(logits, /*dim=*/-1, torch::kFloat32)
          : torch::Tensor();

  process_logits(logits, params);

  const auto mode = params.sampling_mode();
  output.next_tokens = mode == SamplingMode::GREEDY
                           ? logits.argmax(/*dim=*/-1)
                           : gumbel_sample(params, logits);

  if (return_logprobs) {
    if (reranker) {
      constexpr int64_t kNoTokenId = 2152;
      constexpr int64_t kYesTokenId = 9693;
      logits = torch::stack({logits.select(/*dim=*/1, kNoTokenId),
                             logits.select(/*dim=*/1, kYesTokenId)},
                            /*dim=*/1);
      output.logprobs =
          torch::log_softmax(logits, /*dim=*/1, /*dtype=*/torch::kFloat32)
              .select(/*dim=*/1, /*index=*/1)
              .exp();
      return output;
    }
    output.logprobs =
        index_select_2d(raw_logprobs, /*dim=*/-1, output.next_tokens);

    if (params.max_top_logprobs() > 0) {
      // max_top_logprobs is the batch-wide max, so one request asking for
      // more than the vocabulary would fail every request in the batch. The
      // factories reject this up front; clamp as a last line of defense —
      // every consumer sizes by the returned row width.
      const int64_t k =
          std::min(params.max_top_logprobs(), raw_logprobs.size(/*dim=*/-1));
      auto [values, indices] = raw_logprobs.topk(k, /*dim=*/-1);
      output.top_logprobs = values;
      output.top_tokens = indices;
    }
  }

  return output;
}

}  // namespace xllm
