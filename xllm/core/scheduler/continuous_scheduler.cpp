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

#include "core/scheduler/continuous_scheduler.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <folly/MPMCQueue.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/distributed_runtime/model_residency_coordinator.h"
#include "core/framework/batch/batch_factory.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/priority_comparator.h"
#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/block.h"
#include "core/scheduler/request_priority_queue.h"
#include "core/scheduler/scheduler_policy.h"
#include "core/util/timer.h"
#include "core/util/utils.h"

namespace xllm {

namespace {

constexpr absl::Duration kDecodeRestoreTimeout = absl::Seconds(60);
constexpr absl::Duration kSchedulerWakeupInterval = absl::Milliseconds(1);
constexpr char kDecodeRestoreTimeoutMessage[] =
    "Decode request could not reacquire device KV cache within 60 seconds";

}  // namespace

ContinuousSchedulerBase::ContinuousSchedulerBase(
    Engine* engine,
    const Options& options,
    StepCallback step_callback,
    ResultCallback result_callback,
    std::shared_ptr<ModelResidencyCoordinator> model_residency_coordinator,
    std::shared_ptr<DistributedWorkerManager> distributed_worker_manager)
    : options_(options),
      prefill_policy_(options.max_tokens_per_batch(),
                      options.max_tokens_per_chunk_for_prefill(),
                      options.enable_chunked_prefill(),
                      options.enable_dp_fair_token_budget()),
      batch_mode_(create_batch_mode(options)),
      batch_factory_(options.dp_size()),
      resource_engine_(engine),
      distributed_worker_manager_(std::move(distributed_worker_manager)),
      model_residency_coordinator_(std::move(model_residency_coordinator)),
      step_callback_(std::move(step_callback)),
      result_callback_(std::move(result_callback)),
      notifier_(std::make_shared<SchedulerNotifier>()),
      request_queue_(options.request_queue_size()) {
  CHECK(resource_engine_ != nullptr);
  CHECK(step_callback_);
  CHECK(result_callback_);

  kv_cache_manager_ = resource_engine_->kv_cache_manager();
  CHECK(kv_cache_manager_ != nullptr);
  if (kv_cache_manager_->has_storage_prefetch()) {
    kv_cache_prefetcher_ = std::make_unique<KVCachePrefetcher>(
        *kv_cache_manager_,
        request_admission_mutex_,
        notifier_,
        [this](std::shared_ptr<Request> request) {
          return enqueue_ready_request(std::move(request));
        });
  } else if (kv_cache_manager_->supports_host_cache_restore()) {
    kv_cache_manager_->set_prefetch_completion_callback(
        [notifier = notifier_]() { notifier->notify(); });
  }
  scheduler_metrics_ =
      std::make_unique<SchedulerMetrics>(kv_cache_manager_,
                                         options_.dp_size(),
                                         options_.num_speculative_tokens(),
                                         options_.enable_disagg_pd());

  ProfileManager::Options profile_manager_options;
  profile_manager_options.model_id(options.model_id())
      .model_impl(options.model_impl())
      .enable_graph(options.enable_graph())
      .disable_graph_warmup(options.disable_graph_warmup())
      .enable_fia_decode(options.enable_fia_decode())
      .enable_disagg_pd(options.enable_disagg_pd())
      .dp_size(options.dp_size())
      .enable_dp_fair_token_budget(options.enable_dp_fair_token_budget())
      .enable_chunked_prefill(options.enable_chunked_prefill())
      .max_tokens_per_chunk_for_prefill(
          options.max_tokens_per_chunk_for_prefill())
      .decode_graph_warmup_config(options.decode_graph_warmup_config())
      .enable_schedule_overlap(options.enable_schedule_overlap())
      .enable_profile_step_time(options.enable_profile_step_time())
      .profile_max_prompt_length(options.profile_max_prompt_length())
      .enable_profile_kv_blocks(options.enable_profile_kv_blocks())
      .max_tokens_per_batch(options.max_tokens_per_batch())
      .max_seqs_per_batch(options.max_seqs_per_batch())
      .max_concurrent_requests(options.max_concurrent_requests())
      .max_global_tpot_ms(options.max_global_tpot_ms())
      .max_global_ttft_ms(options.max_global_ttft_ms())
      .instance_role(options.instance_role().value_or(InstanceRole::DEFAULT))
      .enable_profile_token_budget(options.enable_profile_token_budget());
  profile_manager_ = std::unique_ptr<ProfileManager>(
      new ProfileManager(resource_engine_,
                         profile_manager_options,
                         step_callback_,
                         result_callback_,
                         distributed_worker_manager_));

  // Construct the scheduling policy from the resolved BatchMode.
  policy_ = create_scheduler_policy(batch_mode_, options_);

  cancel_request_queue_ = std::make_shared<CancelRequestQueue>();
  output_dispatcher_ = std::make_unique<RequestOutputDispatcher>(
      resource_engine_->tokenizer(),
      options_.num_response_handling_threads(),
      options_.enable_service_routing(),
      options_.disable_log_stats(),
      [cancel_request_queue = cancel_request_queue_,
       notifier = notifier_](std::shared_ptr<Request> request) {
        cancel_request_queue->submit(std::move(request));
        notifier->notify();
      });
  create_queues(options);
  if (options_.enable_service_routing()) {
    // connect to master service
    xservice_client_ = XServiceClient::get_instance();
    if (!xservice_client_->initialize_done()) {
      LOG(FATAL) << "XServiceClient not init.";
      return;
    }
    heartbeat_callback_registration_ = xservice_client_->set_heartbeat_callback(
        [this](xllm_service::proto::HeartbeatRequest& request) {
          populate_heartbeat_request(request, !options_.enable_disagg_pd());
        });
    if (kv_cache_manager_->uses_virtual_memory() &&
        !options_.enable_disagg_pd()) {
      CHECK(distributed_worker_manager_ != nullptr);
      distributed_worker_manager_->get_cache_info(instance_info_.cluster_ids,
                                                  instance_info_.addrs,
                                                  instance_info_.ports);
    }
  }

  instance_info_.name = options_.instance_name().value_or("");
  instance_info_.type = options_.instance_role().value().to_string();
  instance_info_.dp_size = options.dp_size();
  instance_info_.kv_split_size = options_.kv_split_size();

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  if (options_.enable_schedule_overlap()) {
    const bool reserve_bonus_token =
        num_speculative_tokens > 0 &&
        SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm());
    if (reserve_bonus_token) {
      CHECK_LE(num_speculative_tokens,
               (std::numeric_limits<int32_t>::max() - 1) / 2);
    }
    // MTP needs N pending tokens and N+1 next-draft tokens for the bonus.
    min_speculative_tokens_required_ =
        num_speculative_tokens * 2 + static_cast<int32_t>(reserve_bonus_token);
  } else {
    min_speculative_tokens_required_ = num_speculative_tokens;
  }
}

void ContinuousSchedulerBase::populate_heartbeat_request(
    xllm_service::proto::HeartbeatRequest& request,
    bool include_virtual_memory_info) {
  request.mutable_load_metrics()->set_gpu_cache_usage_perc(
      kv_cache_manager_->average_cache_utilization());
  request.mutable_load_metrics()->set_waiting_requests_num(
      get_waiting_requests_num());

  std::vector<int64_t> ttft;
  std::vector<int64_t> tbt;
  get_latency_metrics(ttft, tbt);
  if (!ttft.empty()) {
    request.mutable_latency_metrics()->set_recent_max_ttft(
        *std::max_element(ttft.begin(), ttft.end()));
  }
  if (!tbt.empty()) {
    request.mutable_latency_metrics()->set_recent_max_tbt(
        *std::max_element(tbt.begin(), tbt.end()));
  }

  if (include_virtual_memory_info && model_residency_coordinator_ != nullptr &&
      kv_cache_manager_->uses_virtual_memory()) {
    std::vector<size_t> worker_free_phy_pages;
    std::unordered_map<std::string, std::vector<WeightSegment>>
        model_weight_segments;
    model_residency_coordinator_->get_virtual_memory_info(
        worker_free_phy_pages, model_weight_segments);

    auto* virtual_memory_info = request.mutable_virtual_memory_info();
    for (size_t free_pages : worker_free_phy_pages) {
      virtual_memory_info->add_worker_free_phy_pages(free_pages);
    }
    for (const auto& [model_id, segments] : model_weight_segments) {
      auto& segment_list =
          (*virtual_memory_info->mutable_model_weight_segments())[model_id];
      for (const auto& segment : segments) {
        auto* proto_segment = segment_list.add_segments();
        proto_segment->set_offset(segment.offset);
        proto_segment->set_size(segment.size);
      }
    }
  }
}

ContinuousSchedulerBase::~ContinuousSchedulerBase() {
  notifier_->request_stop();

  if (xservice_client_ != nullptr) {
    xservice_client_->clear_heartbeat_callback(
        heartbeat_callback_registration_);
  }

  if (kv_cache_prefetcher_ != nullptr) {
    kv_cache_prefetcher_->shutdown();
  } else if (kv_cache_manager_->supports_host_cache_restore()) {
    kv_cache_manager_->set_prefetch_completion_callback({});
    kv_cache_manager_->drain_prefetch_completions();
  }
  if (pending_step_.has_value()) {
    // Worker acceptance precedes device completion under schedule overlap.
    // Drain the result before releasing the pending batch's cache leases.
    result_callback_(pending_step_->batches);
    pending_step_.reset();
  }
  running_requests_.clear();
}

bool ContinuousSchedulerBase::add_request(std::shared_ptr<Request>& request) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());

  if (request->best_of() > 1 &&
      ::xllm::has_linear_attention_layers(resource_engine_->model_args())) {
    output_dispatcher_->process_failed_request(
        request,
        {StatusCode::INVALID_ARGUMENT,
         "best_of > 1 is not supported with LINEAR "
         "attention."});
    return true;
  }

  // The bounded ready queue handles direct admission without a reservation.
  // PD also reserves slots while requests are in its dispatch queues.
  if (kv_cache_prefetcher_ == nullptr && !options_.enable_disagg_pd()) {
    return enqueue_ready_request(request);
  }

  std::lock_guard<std::mutex> lock(request_admission_mutex_);
  if (num_queued_requests() + num_prefetching_requests() >=
      request_queue_.capacity()) {
    return false;
  }
  if (kv_cache_prefetcher_ == nullptr) {
    return enqueue_ready_request(request);
  }
  kv_cache_prefetcher_->add_request(request);
  return true;
}

size_t ContinuousSchedulerBase::num_queued_requests() const {
  return static_cast<size_t>(std::max<ssize_t>(request_queue_.size(), 0));
}

bool ContinuousSchedulerBase::enqueue_ready_request(
    std::shared_ptr<Request> request) {
  const bool queued = request_queue_.write(std::move(request));
  if (queued) {
    notifier_->notify();
  }
  return queued;
}

void ContinuousSchedulerBase::create_queues(const Options& options) {
  if (options.priority_strategy() == "multi_slo_and_prio" ||
      options.priority_strategy() == "fcfs") {
    prefill_queue_ = std::make_unique<DequeQueue>();
    chunk_queue_ = std::make_unique<DequeQueue>();
    decode_queue_ = std::make_unique<DequeQueue>();
  } else {
    auto prefill_cmp = create_comparator(options.priority_strategy(), false);
    auto decode_cmp = create_comparator(options.priority_strategy(), true);
    prefill_queue_ = std::make_unique<HeapQueue>(prefill_cmp);
    chunk_queue_ = std::make_unique<SetQueue>(decode_cmp);
    decode_queue_ = std::make_unique<SetQueue>(decode_cmp);
  }
}

void ContinuousSchedulerBase::clear_mtp_bootstrap(Request* request) {
  if (!options_.enable_disagg_pd() || options_.num_speculative_tokens() <= 0 ||
      request == nullptr || request->sequences().empty()) {
    return;
  }
  Sequence* sequence = request->sequences()[0].get();
  if (sequence == nullptr) {
    return;
  }
  sequence->clear_mtp_bootstrap_embedding();
}

void ContinuousSchedulerBase::drain_decode_restore_waiting(
    std::vector<std::shared_ptr<Request>>& finished) {
  const absl::Time now = absl::Now();
  for (auto it = decode_restore_waiting_.begin();
       it != decode_restore_waiting_.end();) {
    std::shared_ptr<Request>& request = it->request;
    CHECK(request != nullptr);
    request->update_connection_status();
    if (request->finished() || request->cancelled()) {
      clear_mtp_bootstrap(request.get());
      kv_cache_manager_->deallocate(request.get());
      finished.emplace_back(request);
      it = decode_restore_waiting_.erase(it);
      continue;
    }
    if (now - it->started_at < kDecodeRestoreTimeout) {
      ++it;
      continue;
    }

    clear_mtp_bootstrap(request.get());
    kv_cache_manager_->deallocate(request.get());
    output_dispatcher_->process_failed_request(
        request,
        {StatusCode::RESOURCE_EXHAUSTED, kDecodeRestoreTimeoutMessage});
    it = decode_restore_waiting_.erase(it);
  }
}

BatchGroup ContinuousSchedulerBase::prepare_batch() {
  Timer timer;
  drain_request_releases();
  if (kv_cache_prefetcher_ != nullptr) {
    kv_cache_prefetcher_->drain();
  } else if (kv_cache_manager_->supports_host_cache_restore()) {
    kv_cache_manager_->drain_prefetch_completions();
  }
  kv_cache_manager_->begin_prefix_batch();
  auto state = make_state();

  // Common phases (strategy-independent)
  policy_->drain_request_queue(state, request_queue_);
  auto finished = policy_->collect_finished(state);
  drain_decode_restore_waiting(finished);

  // Initialize budget
  ScheduleBudget budget;
  budget.estimate_latency = profile_manager_->get_constant_overhead();
  budget.remaining_token_budget = options_.enable_profile_token_budget()
                                      ? profile_manager_->get_token_budget()
                                      : options_.max_tokens_per_batch();
  budget.remaining_seq_budget = std::max(options_.max_seqs_per_batch(), 1);
  budget.latency_budget = options_.max_global_tpot_ms();
  budget.num_preempted_requests = 0;
  if (options_.enable_dp_fair_token_budget() && options_.dp_size() > 1 &&
      options_.instance_role().has_value() &&
      options_.instance_role().value() == InstanceRole::PREFILL) {
    const int32_t dp_size = options_.dp_size();
    int64_t per_group_cap = prefill_policy_.per_dp_group(
        options_.dp_size(), options_.instance_role().value());
    per_group_cap =
        std::min(std::max<int64_t>(1, per_group_cap),
                 static_cast<int64_t>(budget.remaining_token_budget));
    budget.dp_group_token_caps.assign(static_cast<size_t>(dp_size),
                                      static_cast<size_t>(per_group_cap));
    budget.dp_group_token_used.assign(static_cast<size_t>(dp_size), 0);
  }

  // Strategy-driven scheduling
  policy_->schedule(state, budget, finished);
  if (pending_step_ && requires_pd_kv_retirement()) {
    pending_step_->drain_next_batch_ = budget.preemption_deferred_;
  }

  // Finalize
  if (!finished.empty()) {
    output_dispatcher_->process_completed_requests(finished);
  }

  auto batches = batch_factory_.create_batches(running_sequences_,
                                               running_sequences_budgets_);

  bool is_batches_empty = std::all_of(
      batches.begin(), batches.end(), [](const Batch& b) { return b.empty(); });
  if (!is_batches_empty) {
    COUNTER_ADD(scheduling_latency_seconds, timer.elapsed_seconds());
    kv_cache_manager_->transfer_blocks(batches);
  } else {
    kv_cache_manager_->transfer_blocks();
  }

  kv_cache_manager_->bind_prefix_batch(batches);
  policy_->report_metrics(
      state, timer.elapsed_seconds(), budget.num_preempted_requests);
  return batches;
}

SchedulerState ContinuousSchedulerBase::make_state() {
  return SchedulerState{
      .prefill_queue = *prefill_queue_,
      .chunk_queue = *chunk_queue_,
      .decode_queue = *decode_queue_,
      .unified_queue = unified_queue_,
      .decode_restore_waiting = decode_restore_waiting_,
      .running_requests = running_requests_,
      .running_sequences = running_sequences_,
      .running_sequences_budgets = running_sequences_budgets_,
      .kv_cache_manager = kv_cache_manager_,
      .profile_manager = profile_manager_.get(),
      .output_dispatcher = output_dispatcher_.get(),
      .model_args = resource_engine_->model_args(),
      .last_step_prefill = last_step_prefill_,
      .options = options_,
      .min_speculative_tokens_required = min_speculative_tokens_required_,
      .enable_prefix_cache = options_.enable_prefix_cache(),
      .release_failed_request =
          [this](const std::shared_ptr<Request>& request) {
            release_failed_request(request);
          },
      .has_pending_kv_batch_ = pending_step_.has_value() &&
                               (kv_cache_manager_->uses_virtual_memory() ||
                                requires_pd_kv_retirement()),
  };
}

BatchGroup ContinuousSchedulerBase::schedule_request(
    const absl::Duration& timeout) {
  const auto deadline = absl::Now() + timeout;
  BatchGroup batch;
  while (true) {
    const SchedulerNotifier::Snapshot wakeup = notifier_->snapshot();
    if (wakeup.stop_requested) {
      return batch;
    }

    apply_cancel_requests();
    batch = prepare_batch();
    bool all_empty =
        std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (!all_empty) {
      return batch;
    }

    if (options_.enable_schedule_overlap() && pending_step_.has_value()) {
      return batch;
    }

    const auto now = absl::Now();
    if (now >= deadline) {
      break;
    }
    // Queued requests may still be waiting for resources. Bound every empty
    // batch retry, including completion sources without a direct notifier.
    const auto wait_duration =
        std::min(kSchedulerWakeupInterval, deadline - now);
    if (notifier_->wait_for(wakeup.generation,
                            absl::ToChronoNanoseconds(wait_duration))) {
      break;
    }
  }
  // return an empty batch
  return batch;
}

void ContinuousSchedulerBase::apply_cancel_requests() {
  std::vector<std::shared_ptr<Request>> requests =
      cancel_request_queue_->take_all();
  for (const std::shared_ptr<Request>& request : requests) {
    request->set_cancel();
  }
}

// step the scheduler forward by one step
// may get blocked if there are no requests to process
void ContinuousSchedulerBase::step(const absl::Duration& timeout) {
  if (!options_.enable_schedule_overlap()) {
    // get a new batch of requests
    BatchGroup batch = schedule_request(timeout);
    bool all_empty =
        std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (all_empty) {
      return;
    }

    step_callback_(batch);

    // process request output in batch
    process_batch_output(running_requests_);
  } else {
    step_with_schedule_overlap(timeout);
  }
}

bool ContinuousSchedulerBase::step_with_schedule_overlap(
    const absl::Duration& timeout) {
  // get a new batch of requests
  BatchGroup batch = schedule_request(timeout);
  bool cur_batch_all_empty =
      std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
        return one_batch.empty();
      });
  if (cur_batch_all_empty && !pending_step_.has_value()) {
    return false;
  }

  std::optional<KVCacheBlockLease> cache_block_lease;
  if (!cur_batch_all_empty) {
    if (requires_pd_kv_retirement()) {
      // BatchState already retains the VMM KV blocks used by its forward plan.
      const std::optional<BlockType> excluded_type =
          KVCacheConfig::get_instance().enable_vmm_kvcache()
              ? std::optional{/*value=*/BlockType::KV}
              : std::nullopt;
      size_t block_count = 0;
      for (Sequence* sequence : running_sequences_) {
        for (const auto& group :
             sequence->kv_state().block_groups(excluded_type)) {
          block_count += group.size();
        }
      }

      std::vector<Block> blocks;
      blocks.reserve(block_count);
      for (Sequence* sequence : running_sequences_) {
        for (const auto& group :
             sequence->kv_state().block_groups(excluded_type)) {
          for (const Block& block : group) {
            if (!block.is_valid()) {
              continue;
            }
            blocks.emplace_back(block, /*pin_block=*/true);
          }
        }
      }
      if (!blocks.empty()) {
        cache_block_lease.emplace(std::move(blocks));
      }
    }
    step_callback_(batch);
  }

  // producer-consumer mode, make sure only one step is scheduled in advance
  if (pending_step_.has_value()) {
    complete_pending_step();
  }
  if (cur_batch_all_empty) {
    // An empty current batch drains the previous step without submitting work.
    pending_step_.reset();
    return false;
  }

  if (!pending_step_.has_value()) {
    pending_step_.emplace();
  }
  // Reuse the retired request vector's capacity across steady-state steps.
  pending_step_->batches = std::move(batch);
  pending_step_->requests = running_requests_;
  if (cache_block_lease) {
    pending_step_->cache_block_lease_.emplace(std::move(*cache_block_lease));
  }
  if (pending_step_->drain_next_batch_) {
    // A partial batch must not renew the deferral into the next round.
    complete_pending_step();
    pending_step_.reset();
  }
  return true;
}

bool ContinuousSchedulerBase::requires_pd_kv_retirement() const {
  const auto role = options_.instance_role();
  return options_.enable_disagg_pd() && role && role->can_receive_pd_kv();
}

void ContinuousSchedulerBase::complete_pending_step() {
  result_callback_(pending_step_->batches);
  pending_step_->cache_block_lease_.reset();
  process_batch_output(pending_step_->requests);
}

void ContinuousSchedulerBase::generate() {
  bool batch_empty = false;
  while (num_pending_requests() > 0 || !batch_empty ||
         request_queue_.size() > 0 || has_pending_prefetch()) {
    // build a batch of requests/sequences
    const auto timeout = absl::Milliseconds(50);
    BatchGroup batch = schedule_request(timeout);
    batch_empty = true;
    for (auto& b : batch) {
      batch_empty &= b.empty();
    }
    if (batch_empty) {
      continue;
    }

    // run inference for the batch
    step_callback_(batch);

    // process request output in batch
    process_batch_output(running_requests_);
  }

  // wait for all responses done
  output_dispatcher_->wait_completion();
}

void ContinuousSchedulerBase::generate_with_schedule_overlap() {
  bool batch_empty = false;
  while (num_pending_requests() > 0 || !batch_empty ||
         request_queue_.size() > 0 || has_pending_prefetch() ||
         pending_step_.has_value()) {
    batch_empty = !step_with_schedule_overlap(absl::Milliseconds(50));
  }
  output_dispatcher_->wait_completion();
}

void ContinuousSchedulerBase::process_batch_output(
    const std::vector<std::shared_ptr<Request>>& requests) {
  refresh_sequences_from_requests(requests, output_sequences_);
  scheduler_metrics_->update(output_sequences_);

  const auto output_time = std::chrono::steady_clock::now();
  std::vector<std::shared_ptr<Request>> stream_requests;
  stream_requests.reserve(requests.size());
  // process request output in batch
  for (const auto& request : requests) {
    if (request->cancelled()) {
      continue;
    }
    if (request->error_status().has_value()) {
      release_failed_request(request);
      continue;
    }
    // PD Prefill records at handoff acknowledgement; Decode has no local
    // ingress timestamp and must not contribute a second sample.
    if (request->state().decode_address.empty()) {
      request->record_server_first_token(output_time);
    }
    // ignore cancelled/finished requests when enable_schedule_overlap.
    if (options_.enable_schedule_overlap()) {
      if (request->state().stream) {
        if (!request->finished()) {
          stream_requests.emplace_back(request);
          continue;
        }
        // handle token when last token not be handled.
        if (request->finished() && !request->last_token_handled()) {
          request->handle_last_token();
          stream_requests.emplace_back(request);
        }
      } else if (request->finished() && !request->last_token_handled()) {
        request->handle_last_token();
      }
    } else if (request->state().stream) {
      stream_requests.emplace_back(request);
    }
  }
  if (!stream_requests.empty()) {
    output_dispatcher_->process_stream_requests(stream_requests);
  }
}

void ContinuousSchedulerBase::refresh_sequences_from_requests(
    const std::vector<std::shared_ptr<Request>>& requests,
    std::vector<Sequence*>& sequences) const {
  sequences.clear();
  size_t num_sequences = 0;
  for (const auto& request : requests) {
    if (request != nullptr) {
      num_sequences += request->sequences().size();
    }
  }
  sequences.reserve(num_sequences);
  for (const auto& request : requests) {
    if (request == nullptr) {
      continue;
    }
    auto& request_sequences = request->sequences();
    for (auto& sequence : request_sequences) {
      if (sequence != nullptr) {
        sequences.emplace_back(sequence.get());
      }
    }
  }
}

}  // namespace xllm
