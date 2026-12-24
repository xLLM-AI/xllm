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

#include "video_jobs_service.h"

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
#include <unordered_map>
#include <utility>

#include "api_service/multipart_form_data.h"
#include "api_service/openai_json.h"
#include "api_service/request_id.h"
#include "core/distributed_runtime/dit_master.h"
#include "core/util/scope_guard.h"
#include "core/util/uuid.h"
#include "models/dit/video_request_processor.h"

namespace xllm {
namespace {
namespace py = pybind11;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using api_service::VideoHttpResponse;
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

struct VideoJob final {
  bool sync = false;
  std::vector<std::shared_ptr<DiTRequestControl>> controls;
  Clock::time_point received_at = Clock::now();
  Clock::time_point encoding_queued_at;
  Clock::time_point submitted_at;
  std::unique_ptr<ParsedVideoRequest> parsed_request;
  std::string id;
  Json metadata;
  std::vector<std::string> videos;
  size_t input_bytes = 0;
  int32_t pending_outputs = 0;
  Clock::time_point finished_at;
};

bool is_job_cancelled(const VideoJob& job) {
  return job.controls.front()->cancelled.load();
}

Json build_job_snapshot(const VideoJob& job) {
  Json result = job.metadata;
  int32_t total_progress = 0;
  for (const auto& control : job.controls) {
    total_progress += control->progress.load();
  }
  result["progress"] = total_progress / job.controls.size();
  if (job.pending_outputs && !is_job_cancelled(job) && !job.parsed_request) {
    using Stage = DiTRequestControl::Stage;
    Stage stage = Stage::PREPROCESSING;
    const auto& outputs = job.metadata.at("outputs");
    for (size_t i = 0; i < job.controls.size(); ++i) {
      if (i >= outputs.size() || outputs[i].is_null()) {
        stage = std::max(stage, job.controls[i]->stage.load());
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

// Only the result store survives outstanding DiT callbacks on service shutdown.
class VideoJobStore final {
 public:
  explicit VideoJobStore(const DiTConfig& config)
      : max_jobs_(config.dit_video_max_jobs()),
        max_input_bytes_(static_cast<size_t>(config.dit_video_inputs_mib())
                         << 20),
        max_result_bytes_(static_cast<size_t>(config.dit_video_results_mib())
                          << 20),
        ttl_(config.dit_video_ttl_s()) {}
  bthread::Mutex mutex;
  bthread::ConditionVariable changed;
  std::list<std::shared_ptr<VideoJob>> jobs;
  std::unordered_map<std::shared_ptr<VideoJob>,
                     std::unique_ptr<VideoHttpResponse>>
      sync_requests;
  bool stopping = false;
  size_t result_bytes = 0;
  size_t input_bytes = 0;

  // Under mutex, replace the job's reservation. Zero releases it.
  bool try_reserve_input_bytes(VideoJob& job, size_t total_bytes) {
    if (total_bytes > max_input_bytes_ - (input_bytes - job.input_bytes)) {
      return false;
    }
    input_bytes = input_bytes - job.input_bytes + total_bytes;
    job.input_bytes = total_bytes;
    return true;
  }

  void remove(const std::shared_ptr<VideoJob>& job) {
    for (const auto& video : job->videos) {
      result_bytes -= video.size();
    }
    jobs.remove(job);
  }

  bool make_room(size_t additional_jobs, size_t additional_result_bytes) {
    additional_jobs += sync_requests.size();
    // An oversized result must not evict everything and still fail.
    size_t pinned_result_bytes = 0;
    for (const auto& job : jobs) {
      if (job->pending_outputs) {
        for (const auto& video : job->videos) {
          pinned_result_bytes += video.size();
        }
      }
    }
    if (additional_result_bytes > max_result_bytes_ - pinned_result_bytes) {
      return false;
    }
    const auto cutoff = Clock::now() - ttl_;
    for (auto it = jobs.begin(); it != jobs.end();) {
      auto job = *it++;
      if (!job->pending_outputs &&
          (job->finished_at <= cutoff ||
           jobs.size() + additional_jobs > max_jobs_ ||
           result_bytes + additional_result_bytes > max_result_bytes_)) {
        remove(job);
      }
    }
    return jobs.size() + additional_jobs <= max_jobs_ &&
           result_bytes + additional_result_bytes <= max_result_bytes_;
  }

  // Shutdown and completion compete for ownership of the same RPC. Never
  // copy a large MP4 or run the brpc completion closure under the store lock.
  void finish_sync(const std::shared_ptr<VideoJob>& job,
                   std::unique_lock<bthread::Mutex>& lock,
                   const Status& status,
                   const std::string* video = nullptr) {
    auto pending = sync_requests.extract(job);
    lock.unlock();
    if (pending.empty()) {
      return;
    }
    auto& response = *pending.mapped();
    if (is_job_cancelled(*job) || status.code() == StatusCode::CANCELLED) {
      return error(response.controller(), 503, "Video request cancelled");
    }
    if (!status.ok()) {
      const int32_t code = status.code() == StatusCode::RESOURCE_EXHAUSTED
                               ? 429
                               : api_service::openai_http_status(status.code());
      return error(response.controller(), code, status.message());
    }
    CHECK(video != nullptr);
    response.write_video(*video);
  }

  void finish_output(const std::shared_ptr<VideoJob>& job,
                     size_t index,
                     DiTRequestOutput output) {
    std::unique_lock lock(mutex);
    Status status;
    if (output.status && !output.status->ok()) {
      status = *output.status;
    } else if (output.outputs.size() != 1 ||
               output.outputs.front().video.empty()) {
      status = {StatusCode::UNKNOWN, "No video returned"};
    }
    if (job->sync) {
      try_reserve_input_bytes(*job, /*total_bytes=*/0);
      return finish_sync(job,
                         lock,
                         status,
                         status.ok() ? &output.outputs.front().video : nullptr);
    }
    auto& meta = job->metadata;
    const auto& control = *job->controls[index];
    if (index == 0 && control.worker_conditioning_ms > 0) {
      meta["conditioning_ms"] = meta["preprocessing_ms"].get<double>() +
                                control.worker_conditioning_ms;
      meta["conditioning_cache_hit"] = control.conditioning_cache_hit;
    }
    auto& candidate = meta["outputs"][index];
    candidate = {{"index", index},
                 {"elapsed_ms", milliseconds(job->received_at)}};
    std::string failure;
    if (is_job_cancelled(*job)) {
      candidate["status"] = "cancelled";
    } else if (!status.ok()) {
      failure = status.message();
    } else if (!make_room(/*additional_jobs=*/0,
                          output.outputs.front().video.size())) {
      failure = "Result storage full";
    } else {
      auto& result = output.outputs.front();
      result_bytes += result.video.size();
      job->videos[index] = std::move(result.video);
      job->controls[index]->progress.store(100);
      candidate.update(
          {{"status", "completed"},
           {"generation_ms", output.engine_step_latency_ms},
           {"output_ms", output.output_ms},
           {"dispatch_and_wait_ms",
            std::max(0.0,
                     milliseconds(job->submitted_at) -
                         control.worker_conditioning_ms -
                         output.engine_step_latency_ms - output.output_ms)},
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
    if (--job->pending_outputs == 0) {
      try_reserve_input_bytes(*job, /*total_bytes=*/0);
      job->finished_at = Clock::now();
      meta["end_to_end_ms"] = milliseconds(job->received_at);
      meta["status"] = is_job_cancelled(*job)    ? "cancelled"
                       : meta["error"].is_null() ? "completed"
                                                 : "failed";
    }
    changed.notify_all();
  }

 private:
  const size_t max_jobs_;
  const size_t max_input_bytes_;
  const size_t max_result_bytes_;
  const std::chrono::seconds ttl_;
};

}  // namespace

class __attribute__((visibility("hidden"))) VideoJobService::Impl {
 public:
  DiTMaster* master;
  std::shared_ptr<VideoJobStore> store =
      std::make_shared<VideoJobStore>(DiTConfig::get_instance());
  VideoRequestProcessor processor;
  Impl(DiTMaster* owner, const std::string& model)
      : master(owner),
        processor(owner->options().model_path(),
                  model,
                  owner->video_request_policy()) {}
  ThreadPool encoding_pool{/*num_threads=*/1};
  std::unique_ptr<ThreadPool> cache_hit_pool =
      DiTConfig::get_instance().dit_video_encoder_device() == "shared"
          ? nullptr
          : std::make_unique<ThreadPool>(/*num_threads=*/1);
  ThreadPool parsing_pool{/*num_threads=*/1};

  void create(brpc::Controller* ctrl,
              google::protobuf::Closure* done,
              const std::shared_ptr<VideoJob>& job) {
    const auto received_at = job->received_at;
    brpc::ClosureGuard guard(done);
    auto* limiter = master->get_rate_limiter();
    int32_t num_reserved_requests = 1;
    ScopeGuard rollback([&] {
      for (int32_t i = 0; i < num_reserved_requests; ++i) {
        limiter->decrease_one_request();
      }
    });
    ScopeGuard release_input([&] {
      std::lock_guard lock(store->mutex);
      store->try_reserve_input_bytes(*job, /*total_bytes=*/0);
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
    auto parsed_request = std::make_unique<ParsedVideoRequest>();
    parsed_request->x_request_id = api_service::resolve_x_request_id(ctrl);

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
        if (const char* reason =
                processor.parse(body, uploads, *parsed_request)) {
          return error(ctrl, 400, reason);
        }
        job->pending_outputs = parsed_request->num_outputs_per_prompt;
        if (const char* reason = VideoHttpResponse::validate_outputs(
                ctrl->http_request(), job->pending_outputs)) {
          return error(ctrl, 400, reason);
        }
        job->videos.resize(job->pending_outputs);
        job->controls.reserve(job->pending_outputs);
        for (int32_t i = 0; i < job->pending_outputs; ++i) {
          job->controls.emplace_back(std::make_shared<DiTRequestControl>());
        }
        job->metadata = {
            {"id", job->id},
            {"object", "video"},
            {"created_at", std::time(nullptr)},
            {"model", parsed_request->request.model()},
            {"task", parsed_request->task},
            {"size", parsed_request->size},
            {"seed", parsed_request->request.parameters().seed()},
            {"requested_frames", parsed_request->num_frames},
            {"num_inference_steps",
             parsed_request->request.parameters().num_inference_steps()},
            {"num_outputs_per_prompt", job->pending_outputs},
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
    if (job->pending_outputs > 1) {
      auto status = limiter->acquire(job->pending_outputs - 1);
      if (!status.ok()) {
        return error(ctrl, 429, status.message());
      }
      num_reserved_requests = job->pending_outputs;
    }
    // A cache hit still needs native media decoding. Keep that work off the
    // parser and reserve the mutable Python encoder for cache misses.
    auto& pool = parsed_request->cache_hit && cache_hit_pool ? *cache_hit_pool
                                                             : encoding_pool;
    job->parsed_request = std::move(parsed_request);
    job->encoding_queued_at = Clock::now();
    job->metadata["admission_ms"] = milliseconds(received_at);
    {
      std::lock_guard lock(store->mutex);
      if (store->stopping) {
        return error(ctrl, 503, "Video service stopping");
      }
      if (!store->make_room(/*additional_jobs=*/1,
                            /*additional_result_bytes=*/0)) {
        return error(ctrl, 429, "Video jobs full");
      }
      if (job->sync) {
        // brpc also invokes this on normal completion. Only the control can
        // outlive the RPC; never capture the controller or the service here.
        ctrl->NotifyOnCancel(brpc::NewCallback(
            +[](std::shared_ptr<DiTRequestControl> control) {
              control->cancelled.store(true);
            },
            job->controls.front()));
        ctrl->request_attachment().clear();
        store->sync_requests.emplace(
            job, std::make_unique<VideoHttpResponse>(ctrl, guard.release()));
      } else {
        store->jobs.push_back(job);
        reply(ctrl, job->metadata);
      }
      release_input.dismiss();
      rollback.dismiss();
    }
    // Shutdown can detach a sync RPC before this task releases its
    // reservations.
    if (job->sync) {
      pool.schedule([this, job] { submit(job); });
      return;
    }
    pool.schedule([this, weak = std::weak_ptr(job)] {
      if (auto pending = weak.lock()) {
        submit(pending);
      }
    });
  }

  // Called with the store locked, before ownership passes to DiTMaster.
  void finish_unsubmitted(const std::shared_ptr<VideoJob>& pending,
                          const Status& status,
                          std::unique_lock<bthread::Mutex>& lock) {
    auto& job = *pending;
    for (int32_t i = 0; i < job.pending_outputs; ++i) {
      master->get_rate_limiter()->decrease_one_request();
    }
    store->try_reserve_input_bytes(job, /*total_bytes=*/0);
    job.pending_outputs = 0;
    if (job.sync) {
      return store->finish_sync(pending, lock, status);
    }
    if (!is_job_cancelled(job)) {
      job.metadata["error"] = {{"message", status.message()}};
    }
    job.metadata["status"] = is_job_cancelled(job) ? "cancelled" : "failed";
    job.finished_at = Clock::now();
    job.metadata["end_to_end_ms"] = milliseconds(job.received_at);
    store->changed.notify_all();
  }

  void submit(const std::shared_ptr<VideoJob>& job) {
    std::unique_ptr<ParsedVideoRequest> parsed_request;
    {
      std::unique_lock lock(store->mutex);
      parsed_request = std::move(job->parsed_request);
      if (!parsed_request) {
        return;
      }
      if (store->stopping || is_job_cancelled(*job)) {
        return finish_unsubmitted(
            job, {StatusCode::CANCELLED, "Video request cancelled"}, lock);
      }
      job->metadata["encoder_queue_ms"] = milliseconds(job->encoding_queued_at);
      job->metadata["status"] = "in_progress";
    }
    const auto start = Clock::now();
    DiTRequestParams prepared;
    // Media decoders run concurrently while the original upload is still held.
    bool input_budget_exceeded = false;
    const auto status = processor.prepare(
        *parsed_request, prepared, *job->controls.front(), [&](size_t bytes) {
          std::lock_guard lock(store->mutex);
          if (is_job_cancelled(*job)) {
            return false;
          }
          if (input_budget_exceeded ||
              !store->try_reserve_input_bytes(*job, job->input_bytes + bytes)) {
            input_budget_exceeded = true;
            return false;
          }
          return true;
        });
    {
      std::unique_lock lock(store->mutex);
      if (input_budget_exceeded) {
        return finish_unsubmitted(
            job,
            {StatusCode::RESOURCE_EXHAUSTED, "Video input budget exceeded"},
            lock);
      }
      if (prepared.input_params.encoder_inputs.size()) {
        job->metadata["preprocessing_ms"] = milliseconds(start);
      } else {
        job->metadata["conditioning_ms"] = milliseconds(start);
        job->metadata["conditioning_cache_hit"] = parsed_request->cache_hit;
      }
      if (!status.ok() || is_job_cancelled(*job)) {
        return finish_unsubmitted(job, status, lock);
      }
      if (store->stopping) {
        return finish_unsubmitted(
            job, {StatusCode::CANCELLED, "Video service stopping"}, lock);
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
      if (!store->try_reserve_input_bytes(*job, size)) {
        return finish_unsubmitted(
            job,
            {StatusCode::RESOURCE_EXHAUSTED, "Video input budget exceeded"},
            lock);
      }
      job->submitted_at = Clock::now();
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
          store->finish_output(job, index, std::move(output));
          return true;
        });
  }
};

VideoJobService::VideoJobService(DiTMaster* master, const std::string& model)
    : impl_(std::make_unique<Impl>(master, model)) {}

VideoJobService::~VideoJobService() { prepare_for_shutdown(); }

void VideoJobService::prepare_for_shutdown() {
  auto& store = *impl_->store;
  std::unique_lock lock(store.mutex);
  store.stopping = true;
  auto requests = std::exchange(store.sync_requests, {});
  for (const auto& job : std::views::keys(requests)) {
    job->controls.front()->cancelled.store(true);
  }
  for (const auto& job : store.jobs) {
    if (job->pending_outputs) {
      for (const auto& control : job->controls) {
        control->cancelled.store(true);
      }
    }
  }
  store.changed.notify_all();
  lock.unlock();
  for (const auto& response : std::views::values(requests)) {
    error(response->controller(), 503, "Video service stopping");
  }
}

void VideoJobService::process(brpc::Controller* ctrl,
                              google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  const auto& http = ctrl->http_request();
  const auto& uri = http.uri();
  const auto& path = uri.path();
  bool is_collection_path = path == "/v1/videos" || path == "/v1/videos/";
  const bool sync = VideoHttpResponse::is_sync(http);
  if (sync || (is_collection_path && http.method() == brpc::HTTP_METHOD_POST)) {
    if (ctrl->request_attachment().size() > kMaxUpload) {
      return error(ctrl, 413, "Video input too large");
    }
    auto job = std::make_shared<VideoJob>();
    job->sync = sync;
    auto& store = *impl_->store;
    std::lock_guard lock(store.mutex);
    if (store.stopping) {
      return error(ctrl, 503, "Video service stopping");
    }
    if (!store.try_reserve_input_bytes(*job,
                                       ctrl->request_attachment().size())) {
      return error(ctrl, 429, "Video input budget exceeded");
    }
    const auto status = impl_->master->get_rate_limiter()->acquire();
    if (!status.ok()) {
      store.try_reserve_input_bytes(*job, /*total_bytes=*/0);
      return error(ctrl, 429, status.message());
    }
    impl_->parsing_pool.schedule([this, ctrl, done = guard.release(), job] {
      impl_->create(ctrl, done, job);
    });
    return;
  }
  auto& store = *impl_->store;
  std::unique_lock lock(store.mutex);
  store.make_room(/*additional_jobs=*/0, /*additional_result_bytes=*/0);
  if (is_collection_path && http.method() == brpc::HTTP_METHOD_GET) {
    Json items = Json::array();
    for (const auto& job : std::views::reverse(store.jobs)) {
      items.push_back(build_job_snapshot(*job));
    }
    lock.unlock();
    return reply(ctrl, {{"object", "list"}, {"data", std::move(items)}});
  }
  if (!path.starts_with("/v1/videos/")) {
    return error(ctrl, 404, "Unknown video path");
  }
  auto id = path.substr(11);
  bool is_content_request = id.ends_with("/content");
  if (is_content_request) {
    id.resize(id.size() - 8);
  }
  auto it = std::ranges::find(store.jobs, id, &VideoJob::id);
  if (it == store.jobs.end()) {
    return error(ctrl, 404, "Unknown video");
  }
  auto job = *it;
  if (!is_content_request && http.method() == brpc::HTTP_METHOD_DELETE) {
    if (job->pending_outputs) {
      for (const auto& control : job->controls) {
        control->cancelled.store(true);
      }
      auto pending_request = std::move(job->parsed_request);
      if (pending_request) {
        impl_->finish_unsubmitted(job, Status(), lock);
      } else {
        job->metadata["status"] = "cancelling";
        store.changed.notify_all();
      }
      Json result = build_job_snapshot(*job);
      // Destroy the parsed request outside the store lock.
      lock.unlock();
      if (!pending_request) {
        impl_->master->remove_cancelled_requests();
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
  if (!is_content_request) {
    return reply(ctrl, build_job_snapshot(*job));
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
  while (wait && *wait == "true" && job->pending_outputs &&
         !is_job_cancelled(*job) && !store.stopping &&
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
  if (store.stopping) {
    return error(ctrl, 503, "Video service stopping");
  }
  if (job->videos[index].empty()) {
    return error(ctrl, 409, "Video not available");
  }
  lock.unlock();
  VideoHttpResponse(ctrl, guard.release()).write_video(job->videos[index]);
}
}  // namespace xllm
