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

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/macros.h"
#include "core/framework/model/model_input_types.h"
#include "framework/sampling/sampling_params.h"
#include "runtime/options.h"
#include "runtime/worker_impl.h"

namespace xllm {

class JsonObjectGrammarState;

void prepare_dummy_input(ForwardInput& input, const WorkerImpl& worker);

void scale_decode_parallel_token_counts(ModelParams& params,
                                        int32_t query_width);

ForwardOutput finalize_verify_output(
    ForwardOutput target_output,
    SampleOutput val_output,
    const std::vector<JsonObjectGrammarState>& json_object_states);

template <typename BaseWorker, typename PrepareInput>
class SpeculativeModelWorkerImpl final : public BaseWorker {
 public:
  template <typename... Args>
  explicit SpeculativeModelWorkerImpl(PrepareInput prepare_input,
                                      const ModelContext* target_context,
                                      Args&&... args)
      : BaseWorker(std::forward<Args>(args)...),
        prepare_input_(std::move(prepare_input)),
        target_context_(target_context) {}

  bool init_model(ModelContext& context) override {
    // Draft inputs carry the target's block tables even when the draft only
    // executes a subset of its compression ratios.
    if (target_context_ != nullptr) {
      context.set_cache_history_ratios(target_context_->cache_history_ratios());
    }
    return BaseWorker::init_model(context);
  }

 protected:
  using BaseWorker::prepare_model_input;

  void prepare_model_input(ForwardInput& input) override {
    prepare_input_(input);
  }

  bool owns_npu_parallel_input_prepare() const override { return false; }
  bool can_prepare_without_compute_stream_wait() const override {
    return false;
  }

 private:
  PrepareInput prepare_input_;
  const ModelContext* target_context_;
};

// Base class for all speculative decoding workers.
// Provides common logic: target model management, step dispatch, and
// sampling parameter updates. Subclasses implement algorithm-specific
// draft generation and validation (MTP, Eagle3, Suffix, DFlash, etc.).
class SpeculativeWorkerImpl : public WorkerImpl {
 public:
  ~SpeculativeWorkerImpl() override;

  void drain_pending_execution() override;

 protected:
  SpeculativeWorkerImpl(const ParallelArgs& parallel_args,
                        const torch::Device& device,
                        const runtime::Options& options,
                        runtime::Options target_options,
                        WorkerType worker_type);

 public:
  // initialize model, cache manager. blocking call
  bool init_model(ModelContext& context) override {
    // do nothing
    return true;
  };

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

  bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                    const std::vector<std::string>& addrs,
                    const std::vector<uint16_t>& ports) override {
    return impl_->link_cluster(cluster_ids, addrs, ports);
  };

  bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                      const std::vector<std::string>& addrs,
                      const std::vector<uint16_t>& ports) override {
    return impl_->unlink_cluster(cluster_ids, addrs, ports);
  };

  std::tuple<int64_t, int64_t> estimate_kv_cache_capacity() override {
    return impl_->estimate_kv_cache_capacity();
  };

  std::shared_ptr<const ModelCacheLayout> resolve_cache_layout(
      const KVCacheShape& shape,
      std::optional<bool> use_npu_nz_layout,
      CacheNamespace cache_namespace) const override {
    return impl_->resolve_cache_layout(
        shape, use_npu_nz_layout, cache_namespace);
  }

  // allocate kv cache. blocking call
  bool allocate_kv_cache(const KVCacheAllocation& allocation) override;

  bool allocate_kv_cache_with_transfer(
      const KVCacheAllocation& allocation) override;

  void get_cache_info(uint64_t& cluster_id,
                      std::string& addr,
                      uint16_t& port) override {
    impl_->get_cache_info(cluster_id, addr, port);
  };

  std::shared_ptr<const JsonObjectGrammar> ensure_json_object_grammar(
      bool reasoning_enabled) override;

  // Common step dispatch: prefill / decode / empty
  std::optional<ForwardOutput> step(const ForwardInput& input) override;

  folly::SemiFuture<bool> pull_kv_blocks_async(
      const uint64_t src_cluster_id,
      const std::string& src_addr,
      const std::vector<KVTransferMapping>& mappings) override {
    return impl_->pull_kv_blocks_async(src_cluster_id, src_addr, mappings);
  };

 protected:
  bool can_prepare_without_compute_stream_wait() const override {
    return false;
  }

  int32_t logical_block_size() const;
  void correct_target_decode_positions(ForwardInput& input) const;
  std::optional<ForwardOutput> step_target_async(
      const ForwardInput& input,
      ForwardInput& processed_input,
      Stream* prepare_stream,
      ForwardCompletion completion = ForwardCompletion::CALLER_RETAINS_INPUT);

  // Algorithm-specific virtual methods for subclasses to implement
  virtual std::optional<ForwardOutput> step_prefill(
      const ForwardInput& input) = 0;
  virtual std::optional<ForwardOutput> step_decode(
      const ForwardInput& inputs) = 0;
  virtual std::optional<ForwardOutput> step_empty(
      const ForwardInput& inputs) = 0;

  std::optional<ForwardOutput> finalize_step_output(
      ForwardOutput output,
      std::optional<SampleOutput> verify_output = std::nullopt,
      const std::vector<JsonObjectGrammarState>& json_object_states = {}) const;

  ForwardOutput run_target_forward(const ForwardInput& input);

  void prepare_validate_inputs(const ForwardInput& inputs,
                               ForwardInput& validate_inputs,
                               std::span<const int32_t> host_draft_tokens = {});

 protected:
  // Target model worker
  std::unique_ptr<WorkerImpl> impl_;
};
}  // namespace xllm
