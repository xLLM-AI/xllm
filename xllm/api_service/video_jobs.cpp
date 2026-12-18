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
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <list>
#include <mutex>
#include <nlohmann/json.hpp>
#include <ranges>

#include "api_service/multipart_form_data.h"
#include "api_service/request_id.h"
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
    if (pending && !cancelled() && !prompt) {
      using Stage = DiTRequestControl::Stage;
      Stage stage = Stage::PREPROCESSING;
      for (size_t i = 0; i < controls.size(); ++i) {
        const auto& outputs = metadata.at("outputs");
        if (i >= outputs.size() || outputs[i].is_null()) {
          stage = std::max(stage, controls[i]->stage.load());
        }
      }
      static constexpr const char* names[] = {"preprocessing",
                                              "queued",
                                              "encoding",
                                              "generating",
                                              "decoding",
                                              "output"};
      result["stage"] = names[static_cast<size_t>(stage)];
      result["status"] = stage == Stage::QUEUED ? "queued" : "in_progress";
    }
    return result;
  }
  Clock::time_point received = Clock::now();
  Clock::time_point queued;
  Clock::time_point submitted;
  std::unique_ptr<VideoPrompt> prompt;
  std::string id;
  Json metadata;
  std::vector<std::string> videos;
  size_t input_bytes = 0;
  int32_t pending = 0;
  Clock::time_point finished;
};

// Only the result store survives outstanding DiT callbacks on service shutdown.
class JobStore final {
 public:
  explicit JobStore(const DiTConfig& config)
      : max_jobs_(config.dit_video_max_jobs()),
        max_inputs_(static_cast<size_t>(config.dit_video_inputs_mib()) << 20),
        max_results_(static_cast<size_t>(config.dit_video_results_mib()) << 20),
        ttl_(config.dit_video_ttl_s()) {}
  bthread::Mutex mutex;
  bthread::ConditionVariable changed;
  std::list<std::shared_ptr<Job>> jobs;
  bool stopping = false;
  size_t bytes = 0;
  size_t input_bytes = 0;

  // Under mutex, transfer one reservation from upload to shared tensors.
  bool reserve_input(Job& job, size_t size) {
    if (size > max_inputs_ - (input_bytes - job.input_bytes)) {
      return false;
    }
    input_bytes = input_bytes - job.input_bytes + size;
    job.input_bytes = size;
    return true;
  }

  void remove(const std::shared_ptr<Job>& job) {
    for (const auto& video : job->videos) {
      bytes -= video.size();
    }
    jobs.remove(job);
  }

  bool make_room(size_t additional_jobs, size_t additional_bytes) {
    // An oversized result must not evict everything and still fail.
    size_t pinned = 0;
    for (const auto& job : jobs) {
      if (job->pending) {
        for (const auto& video : job->videos) {
          pinned += video.size();
        }
      }
    }
    if (additional_bytes > max_results_ - pinned) {
      return false;
    }
    const auto cutoff = Clock::now() - ttl_;
    for (auto it = jobs.begin(); it != jobs.end();) {
      auto job = *it++;
      if (!job->pending && (job->finished <= cutoff ||
                            jobs.size() + additional_jobs > max_jobs_ ||
                            bytes + additional_bytes > max_results_)) {
        remove(job);
      }
    }
    return jobs.size() + additional_jobs <= max_jobs_ &&
           bytes + additional_bytes <= max_results_;
  }

  void finish(const std::shared_ptr<Job>& job,
              size_t index,
              DiTRequestOutput output) {
    std::lock_guard lock(mutex);
    auto& meta = job->metadata;
    const auto& control = *job->controls[index];
    if (index == 0 && control.conditioning_ms > 0) {
      meta["conditioning_ms"] =
          meta["preprocessing_ms"].get<double>() + control.conditioning_ms;
      meta["conditioning_cache_hit"] = control.conditioning_cache_hit;
    }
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
    } else if (!make_room(/*additional_jobs=*/0,
                          output.outputs.front().video.size())) {
      failure = "Result storage full";
    } else {
      auto& result = output.outputs.front();
      bytes += result.video.size();
      job->videos[index] = std::move(result.video);
      job->controls[index]->progress.store(100);
      candidate.update(
          {{"status", "completed"},
           {"generation_ms", output.generation_ms},
           {"output_ms", output.output_ms},
           {"dispatch_and_wait_ms",
            std::max(0.0,
                     milliseconds(job->submitted) - control.conditioning_ms -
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
      reserve_input(*job, /*size=*/0);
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
  const size_t max_inputs_;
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
  ThreadPool encoding{/*num_threads=*/1};
  std::unique_ptr<ThreadPool> cached_inputs =
      DiTConfig::get_instance().dit_video_encoder_device() == "shared"
          ? nullptr
          : std::make_unique<ThreadPool>(/*num_threads=*/1);
  ThreadPool parsing{/*num_threads=*/1};

  void create(brpc::Controller* ctrl,
              google::protobuf::Closure* done,
              const std::shared_ptr<Job>& job) {
    const auto received = job->received;
    brpc::ClosureGuard guard(done);
    auto* limiter = master->get_rate_limiter();
    int32_t reserved = 1;
    ScopeGuard rollback([&] {
      for (int32_t i = 0; i < reserved; ++i) {
        limiter->decrease_one_request();
      }
    });
    ScopeGuard release_input([&] {
      std::lock_guard lock(store->mutex);
      store->reserve_input(*job, /*size=*/0);
    });
    {
      std::lock_guard lock(store->mutex);
      if (store->stopping) {
        return error(ctrl, 503, "Video service stopping");
      }
    }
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
    spec->x_request_id = api_service::resolve_x_request_id(ctrl);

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
        if (e.matches(PyExc_ValueError) || e.matches(PyExc_TypeError) ||
            e.matches(PyExc_OverflowError) || e.matches(PyExc_RecursionError)) {
          return error(ctrl, 400, "Invalid video request or incompatible task");
        }
        LOG(ERROR) << "Video request parsing failed: "
                   << Py_TYPE(e.value().ptr())->tp_name;
        return error(ctrl, 500, "Failed to parse video request");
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
    auto& pool = spec->cache_hit && cached_inputs ? *cached_inputs : encoding;
    job->prompt = std::move(spec);
    job->queued = Clock::now();
    job->metadata["admission_ms"] = milliseconds(received);
    {
      std::lock_guard lock(store->mutex);
      if (store->stopping) {
        return error(ctrl, 503, "Video service stopping");
      }
      if (!store->make_room(/*additional_jobs=*/1, /*additional_bytes=*/0)) {
        return error(ctrl, 429, "Video jobs full");
      }
      store->jobs.push_back(job);
      release_input.dismiss();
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
    store->reserve_input(job, /*size=*/0);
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
      if (store->stopping) {
        return finish_unsubmitted(
            *job, {StatusCode::CANCELLED, "Video service stopping"});
      }
      job->metadata["encoder_queue_ms"] = milliseconds(job->queued);
      job->metadata["status"] = "in_progress";
    }
    const auto start = Clock::now();
    DiTRequestParams prepared;
    // Media decoders run concurrently while the original upload is still held.
    bool exhausted = false;
    const auto status = processor.prepare(
        *spec, prepared, *job->controls.front(), [&](size_t bytes) {
          std::lock_guard lock(store->mutex);
          if (job->cancelled()) {
            return false;
          }
          if (exhausted ||
              !store->reserve_input(*job, job->input_bytes + bytes)) {
            exhausted = true;
            return false;
          }
          return true;
        });
    {
      std::lock_guard lock(store->mutex);
      if (exhausted) {
        return finish_unsubmitted(
            *job,
            {StatusCode::RESOURCE_EXHAUSTED, "Video input budget exceeded"});
      }
      if (prepared.input_params.encoder_inputs.size()) {
        job->metadata["preprocessing_ms"] = milliseconds(start);
      } else {
        job->metadata["conditioning_ms"] = milliseconds(start);
        job->metadata["conditioning_cache_hit"] = spec->cache_hit;
      }
      if (!status.ok() || job->cancelled()) {
        return finish_unsubmitted(*job, status);
      }
      if (store->stopping) {
        return finish_unsubmitted(
            *job, {StatusCode::CANCELLED, "Video service stopping"});
      }
      size_t size = 0;
      const auto& inputs = prepared.input_params;
      for (const auto& source : inputs.media_sources.entries()) {
        size += source.tensor.nbytes();
      }
      for (const auto& source : inputs.tensor_sources.entries()) {
        size += source.tensor.nbytes();
      }
      for (const auto& source : inputs.encoder_inputs.entries()) {
        size += source.tensor.nbytes();
      }
      if (!store->reserve_input(*job, size)) {
        return finish_unsubmitted(
            *job,
            {StatusCode::RESOURCE_EXHAUSTED, "Video input budget exceeded"});
      }
      job->submitted = Clock::now();
      for (const auto& control : job->controls) {
        control->stage.store(DiTRequestControl::Stage::QUEUED);
      }
    }
    // Candidates share immutable tensor storage, not request state.
    std::vector<DiTRequestParams> candidates;
    candidates.reserve(job->videos.size());
    for (size_t i = 0; i < job->videos.size(); ++i) {
      auto& params = candidates.emplace_back(prepared);
      params.control = job->controls[i];
      params.request_id = job->id + "-" + std::to_string(i);
      params.generation_params.seed += static_cast<int64_t>(i);
    }
    master->handle_batch_request(
        std::move(candidates),
        [store = store, job](size_t index, DiTRequestOutput output) {
          store->finish(job, index, std::move(output));
          return true;
        });
  }
};

VideoJobs::VideoJobs(DiTMaster* master, const std::string& model)
    : impl_(std::make_unique<Impl>(master, model)) {}

VideoJobs::~VideoJobs() { prepare_for_shutdown(); }

void VideoJobs::prepare_for_shutdown() {
  auto& store = *impl_->store;
  std::lock_guard lock(store.mutex);
  store.stopping = true;
  for (const auto& job : store.jobs) {
    if (job->pending) {
      for (const auto& control : job->controls) {
        control->cancelled.store(true);
      }
    }
  }
  store.changed.notify_all();
}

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
    auto job = std::make_shared<Job>();
    auto& store = *impl_->store;
    std::lock_guard lock(store.mutex);
    if (store.stopping) {
      return error(ctrl, 503, "Video service stopping");
    }
    if (!store.reserve_input(*job, ctrl->request_attachment().size())) {
      return error(ctrl, 429, "Video input budget exceeded");
    }
    const auto status = impl_->master->get_rate_limiter()->acquire();
    if (!status.ok()) {
      store.reserve_input(*job, /*size=*/0);
      return error(ctrl, 429, status.message());
    }
    impl_->parsing.schedule([this, ctrl, done = guard.release(), job] {
      impl_->create(ctrl, done, job);
    });
    return;
  }
  auto& store = *impl_->store;
  std::unique_lock lock(store.mutex);
  store.make_room(/*additional_jobs=*/0, /*additional_bytes=*/0);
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
      if (!queued) {
        impl_->master->cancel_queued();
      }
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
         !store.stopping && job->videos[index].empty()) {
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
  if (store.stopping) {
    return error(ctrl, 503, "Video service stopping");
  }
  if (job->videos[index].empty()) {
    return error(ctrl, 409, "Video not available");
  }
  lock.unlock();
  ctrl->http_response().set_content_type("video/mp4");
  ctrl->response_attachment().append(job->videos[index]);
}
}  // namespace xllm
