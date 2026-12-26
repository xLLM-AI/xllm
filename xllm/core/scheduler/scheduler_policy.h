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

#include <folly/MPMCQueue.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

#include "core/common/prefill_policy.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "scheduler/continuous_scheduler.h"
#include "scheduler/profile/profile_manager.h"
#include "scheduler/request_priority_queue.h"

namespace xllm {

class RequestOutputDispatcher;
class ModelArgs;

// SchedulerState provides explicit access to the scheduler's internal state.
// The SchedulerPolicy operates solely through this boundary -- it never
// accesses ContinuousScheduler members directly.
struct SchedulerState {
  // Queues (unified -- no separate online/offline distinction).
  // prefill_queue: holds new prefill requests (kv_cache_tokens_num == 0)
  // chunk_queue: holds chunked prefill continuations (has partial KV,
  // preemptible) decode_queue: holds decode requests unified_queue: used by
  // UnifiedPolicy (all requests in one list)
  RequestPriorityQueue& prefill_queue;
  RequestPriorityQueue& chunk_queue;
  RequestPriorityQueue& decode_queue;
  std::list<std::shared_ptr<Request>>& unified_queue;
  std::deque<DecodeRestoreEntry>& decode_restore_waiting;

  // Current batch state (reset each step).
  std::vector<std::shared_ptr<Request>>& running_requests;
  std::vector<Sequence*>& running_sequences;
  std::vector<size_t>& running_sequences_budgets;

  // Infrastructure.
  KVCacheManager* kv_cache_manager;
  ProfileManager* profile_manager;
  RequestOutputDispatcher* output_dispatcher;
  const ModelArgs& model_args;

  // Flags.
  bool& last_step_prefill;

  // Configuration.
  const SchedulerOptions& options;
  int32_t min_speculative_tokens_required;
  bool enable_prefix_cache;
  std::function<void(const std::shared_ptr<Request>&)> release_failed_request =
      {};
  // A submitted VMM batch can still hold pages after its sequences release
  // their aliases. Drain it before treating an allocation failure as final.
  bool has_pending_vmm_batch = false;
};

// ScheduleBudget tracks the remaining resources for the current scheduling
// step. Methods consume from these budgets as they add sequences to the batch.
struct ScheduleBudget {
  size_t remaining_token_budget;
  size_t remaining_seq_budget;
  double latency_budget;
  double estimate_latency;
  size_t num_preempted_requests;
  // Per-DP-group fair budget (enable_dp_fair_token_budget on disagg PD
  // PREFILL instances). Empty when disabled; otherwise sized dp_size, holding
  // the per-group token cap and the tokens charged to each group in the
  // current scheduling round.
  std::vector<size_t> dp_group_token_caps;
  std::vector<size_t> dp_group_token_used;
  // A real allocation failure stops further prefill growth in this round.
  // The next round retries after already scheduled work can release memory.
  bool kv_allocation_deferred = false;
};

inline bool budget_exhausted(const ScheduleBudget& budget) {
  return budget.remaining_token_budget == 0 ||
         budget.remaining_seq_budget == 0 ||
         budget.latency_budget <= budget.estimate_latency;
}

// Selects which concrete policy to instantiate.
// Determined by BatchMode: enable_mix_batch × priority_strategy.
enum class SchedulerPolicyKind {
  PREFILL_FIRST,  // !enable_mix_batch: prefill and decode never share a batch
  DECODE_FIRST,   // enable_mix_batch + fcfs/priority/deadline: decode fills
                  // first
  UNIFIED,  // enable_mix_batch + multi_slo_and_prio: unified queue scheduling
};

// SchedulerPolicy is the abstract base for batch-assembly strategies.
//
// ContinuousScheduler owns a SchedulerPolicy and calls prepare_batch() each
// step. The policy handles: requeue previous running requests → schedule new
// batch. Which concrete policy is instantiated depends on BatchMode (see
// continuous_scheduler.h).
//
// Common scheduling primitives (schedule_prefill_from_queue,
// schedule_decode_from_queue, token computation, block allocation, preemption)
// live in the base class. Each subclass only implements the top-level
// scheduling order and queue management strategy.
class SchedulerPolicy {
 public:
  SchedulerPolicy(const BatchMode& mode, const SchedulerOptions& options);
  virtual ~SchedulerPolicy() = default;

  // The strategy-specific scheduling logic.
  // Called by ContinuousScheduler::prepare_batch() after drain + budget init.
  virtual void schedule(SchedulerState& state,
                        ScheduleBudget& budget,
                        std::vector<std::shared_ptr<Request>>& finished) = 0;

  // Common phases called by ContinuousScheduler::prepare_batch().
  virtual void drain_request_queue(
      SchedulerState& state,
      folly::MPMCQueue<std::shared_ptr<Request>>& request_queue);
  std::vector<std::shared_ptr<Request>> collect_finished(SchedulerState& state);
  void report_metrics(const SchedulerState& state,
                      double elapsed_seconds,
                      size_t num_preempted_requests);

 protected:
  // ===== Common phases (internal) =====
  // Resets batch state, then admits staged FCFS decode handoffs.
  void reset_batch_state(SchedulerState& state);

  // ===== Running request state update =====
  void handle_running_requests(const std::shared_ptr<Request>& request,
                               SchedulerState& state);

  // Adjusts latency budget and reorders queues based on SLO urgency.
  // Default: no-op. Subclasses override for multi_slo_and_prio scheduling.
  // second_queue can be nullptr if only one queue needs processing.
  virtual void adjust_latency_budget_and_reorder(
      RequestPriorityQueue* first_queue,
      RequestPriorityQueue* second_queue,
      double& latency_budget,
      bool for_prefill,
      const SchedulerState& state);

  // ===== Prefill scheduling =====
  void schedule_prefill_from_queue(
      RequestPriorityQueue* queue,
      SchedulerState& state,
      ScheduleBudget& budget,
      std::vector<std::shared_ptr<Request>>& finished,
      std::vector<KVCacheManager::KVCacheReservation>&
          reserved_full_prompt_reservations,
      CacheCapacityCheck capacity_check);
  int32_t select_prefill_dp_rank(const Sequence* sequence,
                                 const SchedulerState& state) const;
  bool should_limit_prefill_requests(const SchedulerState& state) const;
  size_t compute_prefill_tokens(Sequence* seq,
                                size_t remaining_budget,
                                const SchedulerState& state);
  bool can_admit_prefill(
      Sequence* candidate,
      size_t chunk_end_tokens,
      std::vector<KVCacheManager::KVCacheReservation>& reservations,
      CacheCapacityCheck check,
      const SchedulerState& state) const;
  bool allocate_for_prefill(Sequence* seq,
                            size_t token_budget,
                            size_t* actual_tokens,
                            SchedulerState& state,
                            bool skip_shared = false,
                            bool reserve_full_prompt = false);
  void allocate_shared_blocks_for(Sequence* seq,
                                  SchedulerState& state,
                                  bool in_batch = true);
  void schedule_decode_restore(SchedulerState& state, ScheduleBudget& budget);
  bool has_pending_block_release(const SchedulerState& state) const;

  // ===== Decode scheduling =====
  void schedule_decode_from_queue(
      RequestPriorityQueue* queue,
      SchedulerState& state,
      ScheduleBudget& budget,
      std::vector<std::shared_ptr<Request>>& finished);

  // ===== Preemption and error handling =====
  void handle_unschedulable_head(
      RequestPriorityQueue* queue,
      SchedulerState& state,
      std::vector<std::shared_ptr<Request>>& finished,
      bool budget_exhausted,
      bool blocks_exhausted);
  void handle_abnormal_decode_request(
      RequestPriorityQueue* queue,
      SchedulerState& state,
      ScheduleBudget& budget,
      std::shared_ptr<Request>& request,
      const std::vector<Sequence*>& candidate_sequences,
      const std::vector<size_t>& candidate_token_budgets,
      size_t allocated_tokens,
      size_t allocated_seqs,
      double allocated_estimate_latency,
      bool budget_exhausted);
  void enqueue_decode_restore(const std::shared_ptr<Request>& request,
                              SchedulerState& state);

  // ===== Helpers =====
  void cache_in_batch_prefix(const std::vector<Sequence*>& sequences,
                             const std::vector<size_t>& token_budgets,
                             SchedulerState& state);

  BatchMode batch_mode_;
  const SchedulerOptions& options_;
  const PrefillPolicy prefill_policy_;

 private:
  enum class PrefillScheduleResult {
    SCHEDULED,
    BUDGET_EXHAUSTED,
    BLOCKS_EXHAUSTED,
    STOPPED,
    DEFERRED,
  };

  size_t prefill_chunk_end(const Sequence& sequence,
                           size_t token_budget,
                           const SchedulerState& state) const;

  PrefillScheduleResult schedule_one_prefill_request(
      RequestPriorityQueue* queue,
      SchedulerState& state,
      ScheduleBudget& budget,
      std::vector<std::shared_ptr<Request>>& finished,
      std::vector<KVCacheManager::KVCacheReservation>&
          reserved_full_prompt_reservations,
      CacheCapacityCheck capacity_check,
      std::vector<Sequence*>& prefill_sequences,
      std::vector<size_t>& prefill_sequences_budget,
      std::vector<KVCacheManager::KVCacheReservation>& admission_reservations);

  bool collect_terminal(std::shared_ptr<Request>& request,
                        SchedulerState& state,
                        std::vector<std::shared_ptr<Request>>& finished);

  // Physical VMM pressure can recover between scheduling rounds, but a
  // permanently unmaterializable request must not occupy the FCFS head
  // forever. The counter is reset after any successful allocation.
  bool record_kv_allocation_failure(Request* request);
  void clear_kv_allocation_failures(Request* request);

  // FCFS decode handoffs staged by drain_request_queue() until the policy
  // requeue phase ends.
  std::vector<std::shared_ptr<Request>> pending_decode_handoffs_;
  std::unordered_map<Request*, size_t> kv_allocation_failures_;
};

// =============================================================================
// Concrete policies
// =============================================================================

// PrefillFirstPolicy: exclusive batch mode (!enable_mix_batch).
// Each batch is either all-prefill or all-decode, never mixed.
// Prefill is prioritized; decode only runs when no prefill is available.
// Supports all priority_strategy values for per-queue ordering.
class PrefillFirstPolicy : public SchedulerPolicy {
 public:
  using SchedulerPolicy::SchedulerPolicy;

  void schedule(SchedulerState& state,
                ScheduleBudget& budget,
                std::vector<std::shared_ptr<Request>>& finished) override;

  void adjust_latency_budget_and_reorder(RequestPriorityQueue* first_queue,
                                         RequestPriorityQueue* second_queue,
                                         double& latency_budget,
                                         bool for_prefill,
                                         const SchedulerState& state) override;
};

// DecodeFirstPolicy: mixed batch mode with fcfs/priority/deadline.
// Decode requests fill the batch first ("decode-maximal batching"),
// remaining token budget goes to chunked prefill.
// Implements the Sarathi-Serve strategy (arxiv 2403.02310).
class DecodeFirstPolicy : public SchedulerPolicy {
 public:
  using SchedulerPolicy::SchedulerPolicy;

  void schedule(SchedulerState& state,
                ScheduleBudget& budget,
                std::vector<std::shared_ptr<Request>>& finished) override;

 private:
  void redistribute_remaining_budget(SchedulerState& state,
                                     ScheduleBudget& budget,
                                     std::vector<Sequence*>& prefill_seqs);
};

// UnifiedPolicy: prefill and decode requests are merged into a single queue
// and sorted/scheduled together, regardless of their stage.
// Currently used for multi_slo_and_prio (multi-priority multi-SLO scheduling),
// where high-priority decode and prefill both rank above low-priority requests.
// Developers can inherit this class to implement custom unified scheduling
// strategies.
class UnifiedPolicy : public SchedulerPolicy {
 public:
  using SchedulerPolicy::SchedulerPolicy;

  void drain_request_queue(
      SchedulerState& state,
      folly::MPMCQueue<std::shared_ptr<Request>>& request_queue) override;

  void schedule(SchedulerState& state,
                ScheduleBudget& budget,
                std::vector<std::shared_ptr<Request>>& finished) override;

 private:
  void schedule_from_unified_queue(
      std::list<std::shared_ptr<Request>>& unified,
      SchedulerState& state,
      ScheduleBudget& budget,
      std::vector<std::shared_ptr<Request>>& finished);
  void get_latency_budget_and_request_order(
      std::list<std::shared_ptr<Request>>& queue,
      double& latency_budget,
      const SchedulerState& state);
  size_t get_max_copy_block_num(std::list<std::shared_ptr<Request>>& queue,
                                ScheduleBudget& budget,
                                const SchedulerState& state);
  size_t get_needed_copy_block_num(
      const std::vector<std::shared_ptr<Request>>& requests,
      const std::vector<size_t>& per_request_copy_units,
      const PrefillRestoreEstimate& estimate,
      double full_h2d_transfer_time,
      double full_restore_exec_time,
      size_t full_copy_units,
      const SchedulerState& state);
  int32_t get_max_chunk(Sequence* sequence,
                        size_t num_tokens,
                        size_t kv_cache_tokens_num,
                        int32_t latency_budget,
                        const SchedulerState& state);
};

void clear_mtp_bootstrap(Request& request, const SchedulerOptions& options);

// Builds the BatchMode that selects the scheduler policy. Constraints
// (chunked prefill, CP/KV split/MTP, PD PREFILL) override the raw options.
BatchMode create_batch_mode(const SchedulerOptions& options);

// Factory function: creates the appropriate policy based on BatchMode.
std::unique_ptr<SchedulerPolicy> create_scheduler_policy(
    const BatchMode& mode,
    const SchedulerOptions& options);

}  // namespace xllm
