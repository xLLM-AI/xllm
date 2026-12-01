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

#include "core/runtime/schedule_overlap_state.h"

#include <glog/logging.h>

#include <algorithm>
#include <iterator>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace xllm {

ScheduleOverlapState::ScheduleOverlapState(bool publish_to_host,
                                           bool retain_tokenless_output,
                                           bool retire_unconsumed_inputs)
    : publish_to_host_(publish_to_host),
      retain_tokenless_output_(retain_tokenless_output),
      retire_unconsumed_inputs_(publish_to_host || retire_unconsumed_inputs) {}

ScheduleOverlapState::~ScheduleOverlapState() {
  if (!retire_unconsumed_inputs_) {
    return;
  }
  retire_deferred_inputs(/*wait=*/true);
  const auto& event = prior_output_.inputs_consumed_event_
                          ? prior_output_.inputs_consumed_event_
                          : prior_output_.ready_event;
  if (event != nullptr && !prior_output_.retained_inputs.empty()) {
    CHECK(event->synchronize())
        << "failed to retire final asynchronous overlap input";
  }
}

bool ScheduleOverlapState::has_output() const {
  return prior_output_.sample_output.next_tokens.defined() ||
         retain_tokenless_output_ || !prior_output_.json_object_errors.empty();
}

bool ScheduleOverlapState::record(
    std::optional<ForwardOutput> output,
    std::vector<std::string> request_ids,
    std::vector<std::string> sample_sequence_ids) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (publish_to_host_) {
    condition_.wait(lock, [this] { return !pending_ || shutting_down_; });
  }
  if (shutting_down_) {
    return false;
  }
  // Wait for the consumer to finish copying before moving cached owners.
  // Tokenless publications may be filtered, leaving no host copy to retain
  // their asynchronous inputs. Keep device waits outside the publication
  // mutex so they cannot block shutdown or the host consumer.
  if (retire_unconsumed_inputs_) {
    lock.unlock();
    retire_prior_inputs();
    lock.lock();
    if (shutting_down_) {
      return false;
    }
  }
  prior_output_ = output ? std::move(*output) : ForwardOutput();
  if (output && has_output()) {
    request_ids_ = std::move(request_ids);
    sample_sequence_ids_ = std::move(sample_sequence_ids);
  } else {
    request_ids_.clear();
    sample_sequence_ids_.clear();
  }
  if (publish_to_host_) {
    pending_ = true;
    condition_.notify_all();
  }
  return true;
}

ForwardOutput ScheduleOverlapState::consume() {
  CHECK(publish_to_host_) << "overlap output has no host consumer";
  std::unique_lock<std::mutex> lock(mutex_);
  condition_.wait(lock, [this] { return pending_ || shutting_down_; });

  ForwardOutput output =
      pending_ && has_output() ? prior_output_ : ForwardOutput();
  pending_ = false;
  condition_.notify_all();
  return output;
}

void ScheduleOverlapState::shutdown() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    shutting_down_ = true;
  }
  condition_.notify_all();
}

bool ScheduleOverlapState::can_reuse_tokens(
    const std::vector<std::string>& request_ids) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const bool has_prior_tokens =
      prior_output_.sample_output.next_tokens.defined();
  if (!has_prior_tokens || request_ids.empty() || request_ids_.empty()) {
    return has_prior_tokens;
  }
  const auto first_request = std::ranges::find_if(
      request_ids, [](const std::string& id) { return !id.empty(); });
  const bool has_first_request = first_request != request_ids.end();
  if (!has_first_request ||
      std::ranges::find(request_ids_, *first_request) != request_ids_.end()) {
    return has_first_request;
  }
  std::unordered_set<std::string_view> prior_requests;
  prior_requests.reserve(request_ids_.size());
  for (const auto& id : request_ids_) {
    if (!id.empty()) {
      prior_requests.emplace(id);
    }
  }
  return std::any_of(std::next(first_request),
                     request_ids.end(),
                     [&prior_requests](const std::string& id) {
                       return prior_requests.contains(id);
                     });
}

void ScheduleOverlapState::retire_prior_inputs() {
  retire_deferred_inputs(/*wait=*/false);
  // Cache-only and filtered tokenless results have no host copy to retain
  // their device inputs. Defer owners before replacing or clearing the cache.
  const auto& event = prior_output_.inputs_consumed_event_
                          ? prior_output_.inputs_consumed_event_
                          : prior_output_.ready_event;
  if (prior_output_.retained_inputs.empty() || event == nullptr) {
    return;
  }
  if (event->query()) {
    prior_output_.retained_inputs.clear();
    return;
  }
  // Only one deferred release can be pending; a full one waits for its device
  // work before being replaced.
  if (deferred_release_.has_value()) {
    CHECK(deferred_release_->ready_event->synchronize())
        << "failed to retire deferred overlap input";
  }
  deferred_release_ =
      DeferredRelease{event, std::exchange(prior_output_.retained_inputs, {})};
}

void ScheduleOverlapState::retire_deferred_inputs(bool wait) {
  if (!deferred_release_.has_value()) {
    return;
  }
  const bool complete = wait ? deferred_release_->ready_event->synchronize()
                             : deferred_release_->ready_event->query();
  CHECK(complete || !wait) << "failed to retire deferred overlap input";
  if (complete) {
    deferred_release_.reset();
  }
}

}  // namespace xllm
