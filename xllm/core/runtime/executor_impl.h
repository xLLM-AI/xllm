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

#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/kv_cache/storage/kv_cache.h"
#include "framework/model/causal_lm.h"
#include "framework/model/model_output.h"
#include "framework/model/model_params.h"
#include "options.h"
#include "platform/stream.h"
#include "platform/stream_event.h"

namespace xllm {

#if defined(USE_CUDA) || defined(USE_MUSA)
struct ModelArgs;
void copy_graph_aux_hidden_states(torch::Tensor& storage,
                                  const torch::Tensor& value,
                                  int64_t capacity,
                                  const ModelArgs& args,
                                  const torch::Device& device);
#endif

class ProcessGroup;

struct DecodeGraphTaskSignal {
  int64_t linear_state_id = 0;
  int64_t num_accepted_tokens = 1;
  int64_t max_kv_seq_len = 0;
};

class ExecutorImpl {
 public:
  virtual ~ExecutorImpl() = default;

  virtual void set_dp_process_group(ProcessGroup* /*group*/) {}

  virtual void clear_multimodal_cache() {}

  virtual ModelOutput run(const torch::Tensor& tokens,
                          const torch::Tensor& positions,
                          std::vector<KVCache>& kv_caches,
                          ModelParams& params) = 0;

  virtual void write_context_kv(const torch::Tensor& target_hidden,
                                const torch::Tensor& positions,
                                const torch::Tensor& slots,
                                const std::vector<KVCache>& kv_caches,
                                const ModelParams& params);

  virtual void prepare_graph_input(const torch::Tensor& /*tokens*/,
                                   const torch::Tensor& /*positions*/,
                                   std::vector<KVCache>& /*kv_caches*/,
                                   ModelParams& /*params*/) {}

  virtual void prepare_decode_graph_tasks(const DecodeGraphTaskSignal& signal,
                                          const Stream& signal_stream);
};

}  // namespace xllm
