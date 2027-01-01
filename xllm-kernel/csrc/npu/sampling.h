// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#pragma once

#include <torch/types.h>

namespace xllm::kernel::npu {

void top_k_top_p(torch::Tensor& logits,
                 const torch::Tensor& top_k,
                 const torch::Tensor& top_p);

void replace_token(torch::Tensor& dst,
                   torch::Tensor& src,
                   bool synchronize_stream = true);

// Draft and target have shape [batch, width], bonus has shape [batch, 1].
// Strided int32 and int64 inputs on one NPU must contain int32-range IDs.
// The int32 output keeps the first replacement and pads the rest with -1,
// or appends the bonus when the whole draft matches.
torch::Tensor greedy_rejection_sample(const torch::Tensor& draft_token_ids,
                                      const torch::Tensor& target_token_ids,
                                      const torch::Tensor& bonus_token_ids);

}  // namespace xllm::kernel::npu
