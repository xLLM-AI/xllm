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

#include "core/scheduler/dit_scheduler.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/distributed_runtime/dit_engine.h"
#include "core/framework/request/dit_request.h"
#include "core/util/blocking_counter.h"
#include "core/util/tensor_helper.h"
#include "core/util/utils.h"

namespace xllm {

namespace {
constexpr size_t kRequestQueueSize = 100;
constexpr absl::Duration kSchedulerWakeupInterval = absl::Milliseconds(10);

bool prompt_audio_allows_batching(const DiTInputParams& lhs,
                                  const DiTInputParams& rhs) {
  return !lhs.media_sources.contains("prompt_audio") &&
         !rhs.media_sources.contains("prompt_audio") &&
         lhs.audio_prompt_text.empty() && rhs.audio_prompt_text.empty();
}

int32_t true_cfg_condition_type(const std::shared_ptr<DiTRequest>& request) {
  const auto& generation_params = request->state().generation_params();
  if (generation_params.true_cfg_scale <= 1.0) {
    return 0;
  }

  const auto& input_params = request->state().input_params();
  if (!input_params.negative_prompt.empty()) {
    return 1;
  }
  if (input_params.tensor_sources.contains("negative_prompt_embed")) {
    return 2;
  }
  return 3;
}

bool is_compatible_dit_batch_request(
    const std::shared_ptr<DiTRequest>& batch_request,
    const std::shared_ptr<DiTRequest>& candidate_request) {
  const auto& batch_state = batch_request->state();
  const auto& candidate_state = candidate_request->state();
  if (candidate_state.control || batch_state.control ||
      candidate_state.generation_params() != batch_state.generation_params()) {
    return false;
  }
  if (true_cfg_condition_type(candidate_request) !=
      true_cfg_condition_type(batch_request)) {
    return false;
  }
  const auto& batch_input = batch_state.input_params();
  const auto& candidate_input = candidate_state.input_params();
  return batch_input.media_sources.batch_signature_matches(
             candidate_input.media_sources) &&
         batch_input.tensor_sources.batch_signature_matches(
             candidate_input.tensor_sources) &&
         prompt_audio_allows_batching(batch_input, candidate_input);
}

}  // namespace

DiTAsyncResponseProcessor::DiTAsyncResponseProcessor(
    int32_t num_response_handling_threads,
    bool disable_log_stats)
    : response_threadpool_(num_response_handling_threads,
                           /*cpu_binding=*/false,
                           /*pool_name=*/"DiTAsyncResponseProcessor.response"),
      disable_log_stats_(disable_log_stats) {}

DiTAsyncResponseProcessor::~DiTAsyncResponseProcessor() { wait_completion(); }

void DiTAsyncResponseProcessor::wait_completion() {
  size_t thread_num = response_threadpool_.size();
  BlockingCounter counter(static_cast<int32_t>(thread_num));
  for (size_t i = 0; i < thread_num; ++i) {
    response_threadpool_.schedule_with_tid(
        [&counter]() mutable { counter.decrement_count(); }, i);
  }
  counter.wait();
}

void DiTAsyncResponseProcessor::process_completed_request(
    std::shared_ptr<DiTRequest> request,
    double engine_step_latency_ms) {
  const bool disable_log_stats = disable_log_stats_;
  response_threadpool_.schedule([disable_log_stats,
                                 engine_step_latency_ms,
                                 request = std::move(request)]() {
    // Skip expensive generate_output() if the client has already disconnected.
    if (request->cancel_if_disconnected()) {
      return;
    }
    if (request->cancelled()) {
      DiTRequestOutput output;
      output.request_id = request->request_id();
      output.service_request_id = request->service_request_id();
      output.status = Status{StatusCode::CANCELLED, "DiT request cancelled"};
      output.finished = request->finished();
      output.cancelled = true;
      request->state().output_func()(std::move(output));
      return;
    }

    double end_2_end_latency_seconds = request->elapsed_seconds();
    HISTOGRAM_OBSERVE(end_2_end_latency_milliseconds,
                      static_cast<int64_t>(end_2_end_latency_seconds * 1000.0));

    if (!disable_log_stats) {
      request->log_statistic(end_2_end_latency_seconds);
    }

    Timer output_timer;
    auto output = request->generate_output();
    output.output_ms = output_timer.elapsed_milliseconds();
    output.engine_step_latency_ms = engine_step_latency_ms;
    request->state().output_func()(std::move(output));
  });
}

void DiTAsyncResponseProcessor::process_failed_request(
    std::shared_ptr<DiTRequest> request,
    Status status) {
  response_threadpool_.schedule(
      [request = std::move(request), status = std::move(status)]() mutable {
        DiTRequestOutput output;
        output.request_id = request->request_id();
        output.service_request_id = request->service_request_id();
        output.status = std::move(status);
        output.finished = request->finished();
        output.cancelled = request->cancelled();
        request->state().output_func()(output);
      });
}

DiTDynamicBatchScheduler::DiTDynamicBatchScheduler(DiTEngine* engine,
                                                   const Options& options)
    : options_(options),
      engine_(engine),
      notifier_(std::make_shared<SchedulerNotifier>()) {
  CHECK(engine_ != nullptr);

  response_handler_ = std::make_unique<DiTAsyncResponseProcessor>(
      options_.num_response_handling_threads(), options_.disable_log_stats());
}

DiTDynamicBatchScheduler::~DiTDynamicBatchScheduler() {
  notifier_->request_stop();
  abort_all_requests();
  response_handler_->wait_completion();
}

bool DiTDynamicBatchScheduler::add_requests(
    std::span<const std::shared_ptr<DiTRequest>> requests) {
  bool cancelled = false;
  {
    std::lock_guard lock(queue_mutex_);
    if (request_queue_.size() + reserved_slots_ + requests.size() >
        kRequestQueueSize) {
      return false;
    }
    // Publish all candidates together so the first cannot start encoding alone.
    request_queue_.insert(
        request_queue_.end(), requests.begin(), requests.end());
    cancelled = std::ranges::any_of(requests, &DiTRequest::cancelled);
  }
  if (cancelled) {
    remove_cancelled_requests();
  }
  notifier_->notify();
  return true;
}

void DiTDynamicBatchScheduler::remove_cancelled_requests() {
  std::vector<std::shared_ptr<DiTRequest>> cancelled;
  {
    std::lock_guard lock(queue_mutex_);
    std::erase_if(request_queue_, [&](const auto& request) {
      if (!request->cancelled()) {
        return false;
      }
      auto& state = request->state();
      if (state.encoder_root_rank) {
        releases_[*state.encoder_root_rank].push_back(request->request_id());
      }
      cancelled.push_back(request);
      return true;
    });
  }
  for (auto& request : cancelled) {
    response_handler_->process_completed_request(std::move(request),
                                                 /*engine_step_latency_ms=*/0);
  }
  if (!cancelled.empty()) {
    notifier_->notify();
  }
}

void DiTDynamicBatchScheduler::step(const absl::Duration& timeout) {
  // get a new batch of requests
  std::vector<DiTBatch> batches = schedule_request(timeout);
  bool all_empty =
      std::all_of(batches.begin(), batches.end(), [](const DiTBatch& batch) {
        return batch.empty();
      });

  if (all_empty) {
    return;
  }

  for (const auto& request : running_requests_) {
    if (auto control = request->state().control) {
      control->stage.store(DiTRequestControl::Stage::GENERATING);
    }
  }
  Timer timer;
  engine_->step(batches);
  process_batch_output(timer.elapsed_milliseconds());
}

void DiTDynamicBatchScheduler::generate() {}

std::vector<DiTBatch> DiTDynamicBatchScheduler::prepare_batch() {
  // Only the scheduler thread issues worker commands between forwards.
  auto drain_releases = [this] {
    decltype(releases_) releases;
    {
      std::lock_guard lock(queue_mutex_);
      releases.swap(releases_);
    }
    for (auto& [encoder_root_rank, request_ids] : releases) {
      engine_->release_conditioning(encoder_root_rank, std::move(request_ids));
    }
  };
  drain_releases();
  int32_t count = 0;
  std::shared_ptr<DiTRequest> request;
  auto read_next_request = [this](std::shared_ptr<DiTRequest>& next_request) {
    std::lock_guard lock(queue_mutex_);
    if (request_queue_.empty()) {
      reserved_slots_ = 0;
      return false;
    }
    next_request = std::move(request_queue_.front());
    request_queue_.pop_front();
    reserved_slots_ = 1;
    return true;
  };

  auto read_next_active_request =
      [this, &read_next_request](std::shared_ptr<DiTRequest>& next_request) {
        while (read_next_request(next_request)) {
          const bool disconnected = next_request->cancel_if_disconnected();
          if (!disconnected && !next_request->cancelled()) {
            return true;
          }
          auto& state = next_request->state();
          if (state.encoder_root_rank) {
            engine_->release_conditioning(*state.encoder_root_rank,
                                          {next_request->request_id()});
          }
          if (!disconnected) {
            response_handler_->process_completed_request(
                std::move(next_request), /*engine_step_latency_ms=*/0);
          }
        }
        return false;
      };

  if (read_next_active_request(request)) {
    // Prepare adjacent requests on disjoint encoder groups. They retain
    // their FIFO positions and go through the usual cancellation checks.
    while (request->state().input_params().encoder_inputs.size() > 0) {
      std::vector<DiTEngine::EncodingGroup> groups{{request}};
      {
        std::lock_guard lock(queue_mutex_);
        while (!request_queue_.empty()) {
          const auto& next = request_queue_.front();
          const auto& inputs = next->state().input_params();
          if (next->cancelled() || inputs.encoder_inputs.size() == 0) {
            break;
          }
          if (groups.back().front()->state().input_params().conditioning_key !=
              inputs.conditioning_key) {
            if (groups.size() >= engine_->encoder_replicas()) {
              break;
            }
            groups.emplace_back();
          }
          groups.back().push_back(next);
          request_queue_.pop_front();
          ++reserved_slots_;
        }
      }
      engine_->prepare_conditioning(groups);
      {
        std::lock_guard lock(queue_mutex_);
        for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
          request_queue_.insert(request_queue_.begin(), it->begin(), it->end());
        }
        reserved_slots_ = 0;
      }
      remove_cancelled_requests();
      drain_releases();
      if (!read_next_active_request(request)) {
        return {};
      }
    }
    std::shared_ptr<DiTRequest> batch_request = request;
    running_requests_.emplace_back(request);
    count = 1;

    while (count < options_.max_request_per_batch() &&
           read_next_active_request(request)) {
      if (!is_compatible_dit_batch_request(batch_request, request)) {
        std::lock_guard lock(queue_mutex_);
        request_queue_.push_front(std::move(request));
        reserved_slots_ = 0;
        break;
      }

      running_requests_.emplace_back(request);
      ++count;
    }
  }

  GAUGE_SET(num_pending_requests,
            pending_requests_.load(std::memory_order_relaxed));
  GAUGE_SET(num_running_requests, running_requests_.size());
  {
    std::lock_guard lock(queue_mutex_);
    reserved_slots_ = 0;
    GAUGE_SET(num_waiting_requests, request_queue_.size());
  }

  return batch_factory_.create_batches(running_requests_);
}

std::vector<DiTBatch> DiTDynamicBatchScheduler::schedule_request(
    const absl::Duration& timeout) {
  const auto deadline = absl::Now() + timeout;
  std::vector<DiTBatch> batches;

  while (true) {
    const SchedulerNotifier::Snapshot snapshot = notifier_->snapshot();
    if (snapshot.stop_requested) {
      return batches;
    }

    batches = prepare_batch();
    bool all_empty =
        std::all_of(batches.begin(), batches.end(), [](const DiTBatch& batch) {
          return batch.empty();
        });

    if (!all_empty) {
      return batches;
    }

    const auto now = absl::Now();
    if (now > deadline) {
      break;
    }
    // Wait for a request notification, while retaining a short timeout as a
    // fallback for state changes that do not have a direct notifier.
    const auto wait_duration =
        std::min(kSchedulerWakeupInterval, deadline - now);
    if (notifier_->wait_for(snapshot.generation,
                            absl::ToChronoNanoseconds(wait_duration))) {
      break;
    }
  }

  // return an empty batch
  return batches;
}

void DiTDynamicBatchScheduler::process_batch_output(
    double engine_step_latency_ms) {
  for (auto& request : running_requests_) {
    if (auto control = request->state().control) {
      control->stage.store(DiTRequestControl::Stage::OUTPUT);
    }
    response_handler_->process_completed_request(std::move(request),
                                                 engine_step_latency_ms);
  }

  running_requests_.clear();
}

void DiTDynamicBatchScheduler::abort_all_requests() {
  auto abort_request = [this](std::shared_ptr<DiTRequest> request) {
    if (request == nullptr) {
      return;
    }
    request->set_cancel();
    response_handler_->process_failed_request(
        std::move(request),
        {StatusCode::CANCELLED, "Request aborted during scheduler shutdown"});
  };

  for (auto& request : running_requests_) {
    abort_request(std::move(request));
  }
  running_requests_.clear();

  for (auto& request : request_queue_) {
    abort_request(std::move(request));
  }
  request_queue_.clear();
}

}  // namespace xllm
