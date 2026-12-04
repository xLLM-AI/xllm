/* Copyright 2026 The xLLM Authors.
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

#pragma once

#include <atomic>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/batch/batch_input_data.h"
#include "core/framework/batch/batch_sequence_plan.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/vlm_forward_params.h"
#include "core/util/threadpool.h"

namespace xllm {

struct ModelArgs;
class SharedKVMappingTracker;
constexpr uint64_t UNINITIALIZED_BATCH_ID = 0x0;

// The batch owns the binding. A plan can be built before the batch is
// dispatched without keeping an abandoned forward alive.
class BatchKVTransfers final {
 public:
  using Done = std::function<void(bool)>;
  ~BatchKVTransfers() {
    if (push_done_) {
      CHECK(!submitted_) << "Forward retired with outstanding P/D writes";
      push_done_(false);
    }
    if (done_) {
      CHECK(!submitted_) << "Forward retired with outstanding Host writes";
      done_(false);
    }
  }
  void bind_writeback(std::vector<HostWritebackBlock> blocks, Done done) {
    CHECK(!done_);
    blocks_ = std::move(blocks);
    done_ = std::move(done);
  }
  void bind_push(std::vector<TransferKVInfo> mappings,
                 std::function<void()> commit,
                 Done done) {
    CHECK(!push_done_);
    push_ = std::move(mappings);
    push_done_ = std::move(done);
    commit_push_ = std::move(commit);
  }
  std::vector<TransferKVInfo> take_push() { return std::move(push_); }
  std::vector<HostWritebackBlock> take_blocks() { return std::move(blocks_); }
  void require_host_restore() { restore_ = true; }
  bool take_host_restore() { return std::exchange(restore_, false); }
  void submit() {
    submitted_ = true;
    if (auto commit = std::exchange(commit_push_, {})) {
      commit();
    }
  }
  void complete() {
    submit();
    if (auto done = std::exchange(push_done_, {})) {
      done(true);
    }
    if (auto done = std::exchange(done_, {})) {
      done(true);
    }
  }

 private:
  std::vector<HostWritebackBlock> blocks_;
  Done done_;
  std::vector<TransferKVInfo> push_;
  Done push_done_;
  std::function<void()> commit_push_;
  bool submitted_ = false;
  bool restore_ = false;
};

class BatchState final {
 public:
  void reserve(size_t sequence_count, size_t input_embedding_count);
  void add(Sequence* sequence, uint32_t token_budget);
  void set_batch_id() {
    static std::atomic<uint64_t> next_batch_id{1};
    while (batch_id_ == UNINITIALIZED_BATCH_ID) {
      batch_id_ = next_batch_id.fetch_add(1, std::memory_order_relaxed);
    }
  }
  uint64_t batch_id() const { return batch_id_; }

  std::weak_ptr<BatchKVTransfers> bind_kv_transfers() {
    if (!kv_transfers_) {
      kv_transfers_ = std::make_shared<BatchKVTransfers>();
    }
    return kv_transfers_;
  }
  bool empty() const { return sequence_plan_.empty(); }
  const BatchSequencePlan& sequence_plan() const { return sequence_plan_; }

  // Prepare the final sequence view before domain output handlers capture
  // their targets. Build methods may then advance KV state.
  BatchInputData prepare_batch_input();
  void retain_prefix_producer(std::shared_ptr<KVCacheBlockLease> lease) {
    prefix_producer_ = lease->prefix_producer();
    pending_cache_leases_.reserve(pending_cache_leases_.size() + 1);
    pending_cache_leases_.emplace_back(std::move(lease));
  }
  void submit_forward();
  // Called only after a real forward result, never its overlap placeholder.
  void complete_forward();
  template <typename Input = LlmForwardInput>
  Input build_forward_input(const BatchInputData& data,
                            const ModelArgs& args,
                            ThreadPool* thread_pool,
                            ForwardInputOptions options,
                            SharedKVMappingTracker* mapping_tracker = nullptr);

 private:
  void update_forward_type(Sequence* sequence);
  void retain_host_restore_blocks(Sequence& sequence);
  BatchSequencePlan sequence_plan_;
  std::vector<torch::Tensor> input_embeddings_vec_;
  std::vector<MMData> mm_data_vec_;
  // Compose Host restore and prefix producer leases at input preparation.
  // Transfer callbacks may retain their own independent references.
  std::vector<std::shared_ptr<KVCacheBlockLease>> pending_cache_leases_;
  // Also held by prepared inputs; cancellation or Batch retirement cannot
  // invalidate storage while a local input is still executing.
  std::shared_ptr<KVCacheBlockLease> forward_cache_lease_;
  std::shared_ptr<PrefixCacheProducer> prefix_producer_;
  BatchForwardType batch_forward_type_;
  uint64_t batch_id_ = UNINITIALIZED_BATCH_ID;
  std::shared_ptr<BatchKVTransfers> kv_transfers_;
};

}  // namespace xllm
