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

#include "scheduler/profile/decode_graph_warmup_plan.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>

#include "core/framework/config/speculative_config.h"
#include "core/runtime/decode_graph_bucket.h"
#include "platform/platform.h"
#include "runtime/acl_graph_bucket_policy.h"

namespace xllm {
namespace {

constexpr int32_t kCompatibilityBatchStep = 16;
constexpr std::array<int32_t, 5> kCompatibilitySmallBatchSizes = {1,
                                                                  2,
                                                                  4,
                                                                  8,
                                                                  16};

std::vector<int32_t> compatibility_batch_sizes(int32_t max_global_batch_size,
                                               int32_t dp_size) {
  std::vector<int32_t> batch_sizes;
  if (dp_size <= 0 || max_global_batch_size < dp_size) {
    return batch_sizes;
  }

  const size_t max_bucket_count =
      kCompatibilitySmallBatchSizes.size() +
      static_cast<size_t>(max_global_batch_size) /
          static_cast<size_t>(kCompatibilityBatchStep) +
      1;
  batch_sizes.reserve(max_bucket_count);
  std::copy_if(kCompatibilitySmallBatchSizes.begin(),
               kCompatibilitySmallBatchSizes.end(),
               std::back_inserter(batch_sizes),
               [=](int32_t batch_size) {
                 return batch_size >= dp_size &&
                        batch_size <= max_global_batch_size;
               });

  for (int32_t batch_size = kCompatibilityBatchStep * 2;
       batch_size <= max_global_batch_size;
       batch_size += kCompatibilityBatchStep) {
    if (batch_size >= dp_size) {
      batch_sizes.emplace_back(batch_size);
    }
  }

  if (batch_sizes.empty() || batch_sizes.back() != max_global_batch_size) {
    batch_sizes.emplace_back(max_global_batch_size);
  }

  return batch_sizes;
}

template <typename Bucket>
std::vector<int32_t> select_graph_capture_batches(
    int32_t max_local_batch_size,
    int32_t dp_size,
    Bucket bucket_for_local_batch) {
  std::vector<int32_t> batch_sizes;
  int64_t previous_bucket = 0;
  for (int32_t local = max_local_batch_size; local > 0; --local) {
    const int64_t bucket = bucket_for_local_batch(local);
    if (bucket != 0 && bucket != previous_bucket) {
      batch_sizes.emplace_back(local * dp_size);
      previous_bucket = bucket;
    }
  }
  std::reverse(batch_sizes.begin(), batch_sizes.end());
  return batch_sizes;
}

}  // namespace

std::vector<int32_t> build_decode_graph_warmup_plan(
    const DecodeGraphWarmupConfig& warmup_config,
    int32_t max_global_batch_size,
    int32_t dp_size) {
  const bool no_padding = warmup_config.enable_graph_mode_decode_no_padding;
  const int32_t local_graph_batch_limit = warmup_config.max_graph_batch_size;
  if (!Platform::supports_mtp_decode_graph_warmup() ||
      warmup_config.num_speculative_tokens <= 0 || dp_size <= 0 ||
      max_global_batch_size < dp_size ||
      (no_padding && local_graph_batch_limit <= 0)) {
    return compatibility_batch_sizes(max_global_batch_size, dp_size);
  }

  const int32_t full_local_batch_size = max_global_batch_size / dp_size;
  const int32_t max_local_batch_size =
      local_graph_batch_limit > 0
          ? std::min(full_local_batch_size, local_graph_batch_limit)
          : full_local_batch_size;
  const int32_t num_decode_tokens_per_req =
      SpeculativeConfig::num_decode_tokens_per_req(
          warmup_config.num_speculative_tokens);
  const auto target_bucket = [num_decode_tokens_per_req,
                              no_padding](int32_t local) {
    return runtime::get_decode_graph_token_bucket(
        static_cast<int64_t>(local) * num_decode_tokens_per_req, no_padding);
  };
  const int64_t max_target_tokens =
      static_cast<int64_t>(max_local_batch_size) * num_decode_tokens_per_req;
  std::vector<int32_t> target_batches = select_graph_capture_batches(
      max_local_batch_size, dp_size, [&](int32_t local) {
        const int64_t bucket = target_bucket(local);
        return !no_padding || npu::is_acl_graph_compatibility_batch_size(
                                  bucket, max_target_tokens)
                   ? bucket
                   : 0;
      });
  if (local_graph_batch_limit > 0) {
    const int32_t max_graph_global_batch_size =
        static_cast<int32_t>(npu::acl_graph_max_global_batch_size(
            static_cast<uint32_t>(max_global_batch_size),
            static_cast<uint32_t>(local_graph_batch_limit),
            static_cast<uint32_t>(dp_size)));
    const std::vector<int32_t> compatibility_batches =
        compatibility_batch_sizes(max_global_batch_size, dp_size);
    const auto first = no_padding
                           ? compatibility_batches.begin()
                           : std::lower_bound(compatibility_batches.begin(),
                                              compatibility_batches.end(),
                                              max_graph_global_batch_size);
    target_batches.insert(
        target_batches.end(), first, compatibility_batches.end());
    std::sort(target_batches.begin(), target_batches.end());
    target_batches.erase(
        std::unique(target_batches.begin(), target_batches.end()),
        target_batches.end());
  } else if (max_global_batch_size % dp_size != 0) {
    target_batches.emplace_back(max_global_batch_size);
  }

  // DSpark on NPU also captures draft graphs by request count.
  const auto& algorithm = warmup_config.speculative_algorithm;
  if (no_padding || (!SpeculativeConfig::is_mtp_algorithm(algorithm) &&
                     !(Platform::is_npu() &&
                       SpeculativeConfig::is_dspark_algorithm(algorithm)))) {
    return target_batches;
  }

  std::vector<int32_t> joint_batches = select_graph_capture_batches(
      max_local_batch_size, dp_size, [max_local_batch_size](int32_t local) {
        return std::min(runtime::get_decode_graph_token_bucket(
                            local, /*enable_no_padding=*/false),
                        static_cast<int64_t>(max_local_batch_size));
      });
  const size_t num_draft_batches = joint_batches.size();
  joint_batches.reserve(num_draft_batches + target_batches.size());
  const int32_t max_full_global_batch_size = max_local_batch_size * dp_size;
  size_t draft_index = 0;
  int64_t draft_target_bucket = 0;
  int64_t previous_target_bucket = 0;
  for (const int32_t batch_size : target_batches) {
    const int64_t bucket = target_bucket(batch_size / dp_size);
    while (draft_target_bucket < bucket && draft_index < num_draft_batches) {
      draft_target_bucket =
          target_bucket(joint_batches[draft_index++] / dp_size);
    }
    if (batch_size % dp_size != 0 || batch_size > max_full_global_batch_size ||
        (bucket != previous_target_bucket && bucket != draft_target_bucket)) {
      joint_batches.emplace_back(batch_size);
    }
    previous_target_bucket = bucket;
  }
  std::sort(joint_batches.begin(), joint_batches.end());
  return joint_batches;
}

}  // namespace xllm
