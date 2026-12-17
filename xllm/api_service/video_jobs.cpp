/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "video_jobs.h"

#include <brpc/closure_guard.h>
#include <bthread/condition_variable.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <list>
#include <mutex>
#include <nlohmann/json.hpp>
#include <ranges>

#include "api_service/multipart_form_data.h"
#include "core/distributed_runtime/dit_master.h"
#include "core/util/scope_guard.h"
#include "core/util/uuid.h"
#include "models/dit/video_prompt_processor.h"

namespace xllm {
namespace {
namespace py = pybind11;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr size_t kMaxUpload = 128ULL << 20;

void reply(brpc::Controller* ctrl, const Json& value, int code = 200) {
  ctrl->http_response().set_status_code(code);
  ctrl->http_response().set_content_type("application/json");
  ctrl->response_attachment().append(value.dump());
}

void error(brpc::Controller* ctrl, int code, const std::string& message) {
  reply(ctrl, {{"error", {{"message", message}}}}, code);
}

double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

class Job final {
 public:
  std::vector<std::shared_ptr<DiTRequestControl>> controls;
  bool cancelled() const { return controls.front()->cancelled.load(); }
  Json snapshot() const {
    Json result = metadata;
    int32_t total = 0;
    for (const auto& control : controls) {
      total += control->progress.load();
    }
    result["progress"] = total / controls.size();
    return result;
  }
  Clock::time_point received = Clock::now();
  Clock::time_point queued;
  Clock::time_point submitted;
  std::unique_ptr<VideoPrompt> prompt;
  std::string id;
  Json metadata;
  std::vector<std::string> videos;
  int32_t pending = 0;
  Clock::time_point finished;
};

// Only the result store survives outstanding DiT callbacks on service shutdown.
class JobStore final {
 public:
  explicit JobStore(const DiTConfig& config)
      : max_jobs_(config.dit_video_max_jobs()),
        max_results_(static_cast<size_t>(config.dit_video_results_mib()) << 20),
        ttl_(config.dit_video_ttl_s()) {}
  bthread::Mutex mutex;
  bthread::ConditionVariable changed;
  std::list<std::shared_ptr<Job>> jobs;
  size_t bytes = 0;

  void remove(const std::shared_ptr<Job>& job) {
    for (const auto& video : job->videos) {
      bytes -= video.size();
    }
    jobs.remove(job);
  }

  bool make_room(size_t slots, size_t size) {
    // An oversized result must not evict everything and still fail.
    size_t pinned = 0;
    for (const auto& job : jobs) {
      if (job->pending) {
        for (const auto& video : job->videos) {
          pinned += video.size();
        }
      }
    }
    if (size > max_results_ - pinned) {
      return false;
    }
    const auto cutoff = Clock::now() - ttl_;
    for (auto it = jobs.begin(); it != jobs.end();) {
      auto job = *it++;
      if (!job->pending &&
          (job->finished <= cutoff || jobs.size() + slots > max_jobs_ ||
           bytes + size > max_results_)) {
        remove(job);
      }
    }
    return jobs.size() + slots <= max_jobs_ && bytes + size <= max_results_;
  }

  void finish(const std::shared_ptr<Job>& job,
              size_t index,
              DiTRequestOutput output) {
    std::lock_guard lock(mutex);
    auto& meta = job->metadata;
    auto& candidate = meta["outputs"][index];
    candidate = {{"index", index}, {"elapsed_ms", milliseconds(job->received)}};
    std::string failure;
    if (job->cancelled()) {
      candidate["status"] = "cancelled";
    } else if (output.status && !output.status->ok()) {
      failure = output.status->message();
    } else if (output.outputs.size() != 1 ||
               output.outputs.front().video.empty()) {
      failure = "No video returned";
    } else if (!make_room(0, output.outputs.front().video.size())) {
      failure = "Result storage full";
    } else {
      auto& result = output.outputs.front();
      bytes += result.video.size();
      job->videos[index] = std::move(result.video);
      job->controls[index]->progress.store(100);
      candidate.update({{"status", "completed"},
                        {"generation_ms", output.generation_ms},
                        {"output_ms", output.output_ms},
                        {"dispatch_and_wait_ms",
                         std::max(0.0,
                                  milliseconds(job->submitted) -
                                      output.generation_ms - output.output_ms)},
                        {"seed", result.seed},
                        {"num_frames", result.num_frames},
                        {"fps", result.video_fps},
                        {"width", result.width},
                        {"height", result.height}});
    }
    if (!failure.empty()) {
      candidate["status"] = "failed";
      candidate["error"] = {{"message", failure}};
      meta["error"] = candidate["error"];
    }
    if (--job->pending == 0) {
      job->finished = Clock::now();
      meta["end_to_end_ms"] = milliseconds(job->received);
      meta["status"] = job->cancelled()          ? "cancelled"
                       : meta["error"].is_null() ? "completed"
                                                 : "failed";
    }
    changed.notify_all();
  }

 private:
  const size_t max_jobs_;
  const size_t max_results_;
  const std::chrono::seconds ttl_;
};

}  // namespace

struct __attribute__((visibility("hidden"))) VideoJobs::Impl {
  DiTMaster* master;
  std::shared_ptr<JobStore> store =
      std::make_shared<JobStore>(DiTConfig::get_instance());
  VideoPromptProcessor processor;
  Impl(DiTMaster* owner, const std::string& model)
      : master(owner),
        processor(owner->options().model_path(),
                  model,
                  owner->video_prompt_policy()) {}
  ThreadPool encoding{1};
  ThreadPool cached_inputs{1};
  ThreadPool parsing{1};

  void create(brpc::Controller* ctrl,
              google::protobuf::Closure* done,
              Clock::time_point received) {
    brpc::ClosureGuard guard(done);
    auto* limiter = master->get_rate_limiter();
    int32_t reserved = 1;
    ScopeGuard rollback([&] {
      for (int32_t i = 0; i < reserved; ++i) {
        limiter->decrease_one_request();
      }
    });
    const auto& type = ctrl->http_request().content_type();
    api_service::MultipartFormData form;
    bool multipart = type.starts_with("multipart/form-data");
    if (multipart) {
      auto status = api_service::parse_multipart_form_data(
          type, ctrl->request_attachment(), kMaxUpload, form);
      if (!status.ok()) {
        return error(ctrl, 400, status.message());
      }
    } else if (!type.starts_with("application/json")) {
      return error(ctrl, 415, "Expected JSON or multipart/form-data");
    }
    auto spec = std::make_unique<VideoPrompt>();
    auto job = std::make_shared<Job>();
    job->received = received;
    thread_local ShortUUID uuid;
    job->id = "video_" + uuid.random();
    {
      py::gil_scoped_acquire gil;
      try {
        py::dict fields;
        py::list uploads;
        for (const auto& part : form.parts) {
          if (part.name == "media" || part.name == "input_reference") {
            uploads.append(py::bytes(part.value.to_string()));
          } else {
            fields[py::str(part.name)] = py::str(part.value.to_string());
          }
        }
        py::object body = fields;
        if (!multipart) {
          body = py::bytes(ctrl->request_attachment().to_string());
        }
        if (const char* reason = processor.parse(body, uploads, *spec)) {
          return error(ctrl, 400, reason);
        }
        job->pending = spec->count;
        job->videos.resize(job->pending);
        job->controls.reserve(job->pending);
        for (int32_t i = 0; i < job->pending; ++i) {
          job->controls.emplace_back(std::make_shared<DiTRequestControl>());
        }
        job->metadata = {{"id", job->id},
                         {"object", "video"},
                         {"created_at", std::time(nullptr)},
                         {"model", spec->request.model()},
                         {"task", spec->task},
                         {"size", spec->size},
                         {"seed", spec->request.parameters().seed()},
                         {"requested_frames", spec->frames},
                         {"num_inference_steps",
                          spec->request.parameters().num_inference_steps()},
                         {"num_outputs_per_prompt", job->pending},
                         {"status", "queued"},
                         {"progress", 0},
                         {"outputs", Json::array()},
                         {"error", nullptr}};
      } catch (const py::error_already_set& e) {
        if (!e.matches(PyExc_ValueError) && !e.matches(PyExc_TypeError)) {
          throw;
        }
        return error(ctrl, 400, "Invalid video request or incompatible task");
      } catch (const py::cast_error&) {
        return error(ctrl, 400, "Video parameter out of range");
      }
    }
    if (job->pending > 1) {
      auto status = limiter->acquire(job->pending - 1);
      if (!status.ok()) {
        return error(ctrl, 429, status.message());
      }
      reserved = job->pending;
    }
    // A cache hit still needs native media decoding. Keep that work off the
    // parser and reserve the mutable Python encoder for cache misses.
    auto& pool = spec->cache_hit ? cached_inputs : encoding;
    job->prompt = std::move(spec);
    job->queued = Clock::now();
    job->metadata["admission_ms"] = milliseconds(received);
    {
      std::lock_guard lock(store->mutex);
      if (!store->make_room(1, 0)) {
        return error(ctrl, 429, "Video jobs full");
      }
      store->jobs.push_back(job);
      rollback.dismiss();
      reply(ctrl, job->metadata);
    }
    pool.schedule([this, weak = std::weak_ptr(job)] {
      if (auto pending = weak.lock()) {
        submit(pending);
      }
    });
  }

  // Called with the store locked, before ownership passes to DiTMaster.
  void finish_unsubmitted(Job& job, const Status& status) {
    for (int32_t i = 0; i < job.pending; ++i) {
      master->get_rate_limiter()->decrease_one_request();
    }
    if (!job.cancelled()) {
      job.metadata["error"] = {{"message", status.message()}};
    }
    job.metadata["status"] = job.cancelled() ? "cancelled" : "failed";
    job.pending = 0;
    job.finished = Clock::now();
    job.metadata["end_to_end_ms"] = milliseconds(job.received);
    store->changed.notify_all();
  }

  void submit(const std::shared_ptr<Job>& job) {
    std::unique_ptr<VideoPrompt> spec;
    {
      std::lock_guard lock(store->mutex);
      spec = std::move(job->prompt);
      if (!spec) {
        return;
      }
      job->metadata["encoder_queue_ms"] = milliseconds(job->queued);
      job->metadata["status"] = "in_progress";
    }
    const auto start = Clock::now();
    DiTRequestParams prepared;
    const auto status = processor.prepare(*spec, prepared);
    {
      std::lock_guard lock(store->mutex);
      job->metadata["conditioning_ms"] = milliseconds(start);
      job->metadata["conditioning_cache_hit"] = spec->cache_hit;
      if (!status.ok() || job->cancelled()) {
        return finish_unsubmitted(*job, status);
      }
      job->submitted = Clock::now();
    }
    // Candidates share immutable tensor storage, not request state.
    for (size_t i = 0; i < job->videos.size(); ++i) {
      DiTRequestParams params = prepared;
      params.control = job->controls[i];
      params.request_id = job->id + "-" + std::to_string(i);
      params.generation_params.seed += static_cast<int64_t>(i);
      master->handle_request(std::move(params),
                             std::nullopt,
                             [store = store, job, i](DiTRequestOutput output) {
                               store->finish(job, i, std::move(output));
                               return true;
                             });
    }
  }
};

VideoJobs::VideoJobs(DiTMaster* master, const std::string& model)
    : impl_(std::make_unique<Impl>(master, model)) {}

VideoJobs::~VideoJobs() = default;

void VideoJobs::process(brpc::Controller* ctrl,
                        google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  const auto& http = ctrl->http_request();
  const auto& uri = http.uri();
  const auto& path = uri.path();
  bool root = path == "/v1/videos" || path == "/v1/videos/";
  if (root && http.method() == brpc::HTTP_METHOD_POST) {
    if (ctrl->request_attachment().size() > kMaxUpload) {
      return error(ctrl, 413, "Video input too large");
    }
    const auto status = impl_->master->get_rate_limiter()->acquire();
    if (!status.ok()) {
      return error(ctrl, 429, status.message());
    }
    impl_->parsing.schedule(
        [this, ctrl, done = guard.release(), received = Clock::now()] {
          impl_->create(ctrl, done, received);
        });
    return;
  }
  auto& store = *impl_->store;
  std::unique_lock lock(store.mutex);
  store.make_room(0, 0);
  if (root && http.method() == brpc::HTTP_METHOD_GET) {
    Json items = Json::array();
    for (const auto& job : std::views::reverse(store.jobs)) {
      items.push_back(job->snapshot());
    }
    lock.unlock();
    return reply(ctrl, {{"object", "list"}, {"data", std::move(items)}});
  }
  if (!path.starts_with("/v1/videos/")) {
    return error(ctrl, 404, "Unknown video path");
  }
  auto id = path.substr(11);
  bool content = id.ends_with("/content");
  if (content) {
    id.resize(id.size() - 8);
  }
  auto it = std::ranges::find(store.jobs, id, &Job::id);
  if (it == store.jobs.end()) {
    return error(ctrl, 404, "Unknown video");
  }
  auto job = *it;
  if (!content && http.method() == brpc::HTTP_METHOD_DELETE) {
    if (job->pending) {
      for (const auto& control : job->controls) {
        control->cancelled.store(true);
      }
      auto queued = std::move(job->prompt);
      if (queued) {
        impl_->finish_unsubmitted(*job, Status());
      } else {
        job->metadata["status"] = "cancelling";
        store.changed.notify_all();
      }
      Json result = job->snapshot();
      // Destroy the Python prompt outside the store lock.
      lock.unlock();
      return reply(ctrl, result, 202);
    }
    store.remove(job);
    return reply(ctrl,
                 {{"id", id}, {"object", "video.deleted"}, {"deleted", true}});
  }
  if (http.method() != brpc::HTTP_METHOD_GET) {
    return error(ctrl, 405, "Method not allowed");
  }
  if (!content) {
    return reply(ctrl, job->snapshot());
  }
  const auto* arg = uri.GetQuery("index");
  if (arg && (arg->size() != 1 || arg->front() < '0' || arg->front() > '9')) {
    return error(ctrl, 400, "Invalid index");
  }
  size_t index = arg ? arg->front() - '0' : 0;
  if (index >= job->videos.size()) {
    return error(ctrl, 400, "Invalid index");
  }
  const auto* wait = uri.GetQuery("wait");
  const auto deadline = Clock::now() + std::chrono::hours(1);
  while (wait && *wait == "true" && job->pending && !job->cancelled() &&
         job->videos[index].empty()) {
    const auto& outputs = job->metadata.at("outputs");
    if (index < outputs.size() && !outputs[index].is_null()) {
      break;
    }
    if (ctrl->IsCanceled()) {
      return;
    }
    if (Clock::now() >= deadline) {
      return error(ctrl, 504, "Timed out waiting for video");
    }
    store.changed.wait_for(lock, /*timeout_us=*/1000000);
  }
  if (job->videos[index].empty()) {
    return error(ctrl, 409, "Video not available");
  }
  lock.unlock();
  ctrl->http_response().set_content_type("video/mp4");
  ctrl->response_attachment().append(job->videos[index]);
}
}  // namespace xllm
