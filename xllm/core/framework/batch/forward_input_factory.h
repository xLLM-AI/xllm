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
#include <string>
#include <type_traits>
#include <vector>

#include "core/runtime/forward_params.h"
#include "core/runtime/vlm_forward_params.h"

namespace xllm {

class BatchGroup;
class EplbController;
class ThreadPool;
struct ModelArgs;
class SharedKVMappingTracker;

struct ForwardInputFactoryOptions {
  uint32_t dp_size = 1;
  uint32_t cp_size = 1;
  // Zero inherits CP width; positive values select the KV transfer shard width.
  int32_t kv_split_size = 1;
  int64_t max_tokens_per_batch = 0;
  bool enable_graph = false;
  bool enable_dp_global_json_object_active = false;
  // Requires acknowledgment after every target worker accepts the input.
  bool enable_shared_kv_cache_deltas = false;
};

// One engine-owned instance retains rank identities and reuses preparation
// threads across scheduler steps. Calls must be serialized by its owner.
template <typename Input>
class ForwardInputFactory final {
 public:
  explicit ForwardInputFactory(ForwardInputFactoryOptions options);
  ~ForwardInputFactory();
  ForwardInputFactory(const ForwardInputFactory&) = delete;
  ForwardInputFactory& operator=(const ForwardInputFactory&) = delete;
  ForwardInputFactory(ForwardInputFactory&&) noexcept;
  ForwardInputFactory& operator=(ForwardInputFactory&&) noexcept;

  // Advances Batch/Sequence preparation state; prepare each group only once.
  // Returns whether this step contains graph warmup input.
  bool create_inputs(BatchGroup& batches,
                     const ModelArgs& model_args,
                     std::vector<Input>& inputs);

  // Call only after every TP/CP worker has successfully accepted its DP input.
  void acknowledge_shared_kv_cache();
  // Reset after allocating/replacing worker cache storage.
  void reset_shared_kv_mapping_tracker();

  // The controller remains owned by LLMEngine and must outlive this factory.
  void set_eplb_controller(EplbController* controller)
    requires std::is_same_v<Input, LlmForwardInput>;

 private:
  struct PreparationState {
    std::vector<Input> inputs;
    std::vector<int32_t> dp_token_counts;
    std::vector<int32_t> dp_sequence_counts;
    std::vector<int32_t> dp_kv_max_seq_lens;
    std::vector<int32_t> dp_global_json_object_active;
    std::vector<int32_t> dp_is_decode;
    BatchForwardType batch_forward_type;
    bool has_non_empty_batch = false;
    bool all_non_empty_batches_are_decode = true;
    bool is_graph_warmup = false;
  };

  void prepare_rank_inputs(BatchGroup& batches,
                           const ModelArgs& model_args,
                           PreparationState& state);
  void finalize_inputs(PreparationState& state);
  void annotate_eplb_inputs(PreparationState& state);

  ForwardInputFactoryOptions options_;
  std::vector<std::unique_ptr<SharedKVMappingTracker>>
      dp_shared_kv_mapping_trackers_;
  std::vector<std::vector<int32_t>> dp_batch_embedding_ids_;
  std::vector<std::vector<std::string>> dp_batch_request_ids_;
  std::vector<uint64_t> dp_batch_generations_;
  std::unique_ptr<ThreadPool> threadpool_;
  EplbController* eplb_controller_ = nullptr;  // Owned by LLMEngine.
};

}  // namespace xllm
