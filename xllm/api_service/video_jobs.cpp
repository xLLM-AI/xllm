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
#include <json2pb/json_to_pb.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <list>
#include <mutex>
#include <nlohmann/json.hpp>
#include <ranges>
#include <tuple>

#include "api_service/multipart_form_data.h"
#include "core/distributed_runtime/dit_master.h"
#include "core/framework/config/dit_config.h"
#include "core/util/pybind_helper.h"
#include "core/util/uuid.h"
#include "video_generation.pb.h"

namespace xllm {
namespace {
namespace py = pybind11;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr size_t kMaxJobs = 64;
constexpr size_t kMaxUpload = 128ULL << 20;
constexpr size_t kMaxResults = 1ULL << 30;

void reply(brpc::Controller* ctrl, const Json& value, int code = 200) {
  ctrl->http_response().set_status_code(code);
  ctrl->http_response().set_content_type("application/json");
  ctrl->response_attachment().append(value.dump());
}

void error(brpc::Controller* ctrl, int code, const std::string& message) {
  reply(ctrl, {{"error", {{"message", message}}}}, code);
}

struct Job {
  std::vector<std::shared_ptr<DiTRequestControl>> controls;
  bool cancelled() const { return controls.front()->cancelled.load(); }
  Json snapshot() const {
    auto result = metadata;
    int total = 0;
    for (const auto& control : controls) total += control->progress.load();
    result["progress"] = total / controls.size();
    return result;
  }
  std::string id;
  Json metadata;
  std::vector<std::string> videos;
  int pending = 0;
  Clock::time_point finished;
};

// Only the result store survives outstanding DiT callbacks on service shutdown.
struct JobStore {
  bthread::Mutex mutex;
  bthread::ConditionVariable changed;
  std::list<std::shared_ptr<Job>> jobs;
  size_t bytes = 0;

  void remove(const std::shared_ptr<Job>& job) {
    for (const auto& video : job->videos) bytes -= video.size();
    jobs.remove(job);
  }

  bool make_room(size_t slots, size_t size) {
    const auto cutoff = Clock::now() - std::chrono::hours(1);
    for (auto it = jobs.begin(); it != jobs.end();) {
      auto job = *it++;
      if (!job->pending &&
          (job->finished <= cutoff || jobs.size() + slots > kMaxJobs ||
           bytes + size > kMaxResults)) {
        remove(job);
      }
    }
    return jobs.size() + slots <= kMaxJobs && bytes + size <= kMaxResults;
  }

  void finish(const std::shared_ptr<Job>& job,
              int index,
              DiTRequestOutput output) {
    std::lock_guard lock(mutex);
    auto& meta = job->metadata;
    if (job->cancelled()) {
      meta["status"] = "cancelling";
    } else if (output.status && !output.status->ok()) {
      meta["error"] = {{"message", output.status->message()}};
    } else if (output.outputs.size() != 1 ||
               output.outputs.front().video.empty()) {
      meta["error"] = {{"message", "No video returned"}};
    } else if (!make_room(0, output.outputs.front().video.size())) {
      meta["error"] = {{"message", "Result storage full"}};
    } else {
      auto& result = output.outputs.front();
      bytes += result.video.size();
      job->videos[index] = std::move(result.video);
      job->controls[index]->progress.store(100);
      meta["outputs"][index] = {{"index", index},
                                {"seed", result.seed},
                                {"num_frames", result.num_frames},
                                {"fps", result.video_fps},
                                {"width", result.width},
                                {"height", result.height}};
    }
    if (--job->pending == 0) {
      job->finished = Clock::now();
      meta["status"] = job->cancelled()          ? "cancelled"
                       : meta["error"].is_null() ? "completed"
                                                 : "failed";
    }
    changed.notify_all();
  }
};

struct PythonValue {
  py::object value;
  ~PythonValue() { clear_python_object(value); }
};
}  // namespace

struct VideoJobs::Impl {
  DiTMaster* master;
  std::shared_ptr<JobStore> store = std::make_shared<JobStore>();
  PythonValue encoder;
  ThreadPool encoding{1};
  ThreadPool parsing{1};

  void create(brpc::Controller* ctrl, google::protobuf::Closure* done) {
    brpc::ClosureGuard guard(done);
    const auto& type = ctrl->http_request().content_type();
    api_service::MultipartFormData form;
    bool multipart = type.starts_with("multipart/form-data");
    if (multipart) {
      auto status = api_service::parse_multipart_form_data(
          type, ctrl->request_attachment(), kMaxUpload, form);
      if (!status.ok()) return error(ctrl, 400, status.message());
    } else if (!type.starts_with("application/json")) {
      return error(ctrl, 415, "Expected JSON or multipart/form-data");
    }
    auto spec = std::make_shared<PythonValue>();
    auto job = std::make_shared<Job>();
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
        if (!multipart)
          body = py::bytes(ctrl->request_attachment().to_string());
        auto& request = spec->value;
        request = encoder.value.attr("parse")(body, uploads);
        DiTGenerationParams generation;
        std::tie(generation.width, generation.height) =
            request.attr("dimensions").cast<std::pair<int, int>>();
        generation.video_fps = 24;
        generation.num_frames = request.attr("frames").cast<int>();
        generation.use_seconds = !request.attr("seconds").is_none();
        if (generation.use_seconds)
          generation.seconds = request.attr("seconds").cast<int>();
        if (const char* reason =
                minimax_h3_generation_reject_reason(generation)) {
          return error(ctrl, 400, reason);
        }
        job->pending = request.attr("num_outputs_per_prompt").cast<int>();
        job->videos.resize(job->pending);
        for (int i = 0; i < job->pending; ++i)
          job->controls.push_back(std::make_shared<DiTRequestControl>());
        job->metadata = {{"id", job->id},
                         {"object", "video"},
                         {"created_at", std::time(nullptr)},
                         {"model", request.attr("model").cast<std::string>()},
                         {"task", request.attr("task").cast<std::string>()},
                         {"size", request.attr("size").cast<std::string>()},
                         {"seed", request.attr("seed").cast<int64_t>()},
                         {"requested_frames", generation.num_frames},
                         {"num_inference_steps",
                          request.attr("num_inference_steps").cast<int>()},
                         {"num_outputs_per_prompt", job->pending},
                         {"status", "queued"},
                         {"progress", 0},
                         {"outputs", Json::array()},
                         {"error", nullptr}};
      } catch (const py::error_already_set&) {
        return error(ctrl, 400, "Invalid video request or incompatible task");
      }
    }
    {
      std::lock_guard lock(store->mutex);
      if (!store->make_room(1, 0)) return error(ctrl, 429, "Video jobs full");
      auto status = master->get_rate_limiter()->acquire(job->pending);
      if (!status.ok()) return error(ctrl, 429, status.message());
      store->jobs.push_back(job);
      reply(ctrl, job->metadata);
    }
    encoding.schedule([this, job, spec] { submit(job, *spec); });
  }

  void submit(const std::shared_ptr<Job>& job, const PythonValue& spec) {
    {
      std::lock_guard lock(store->mutex);
      if (!job->cancelled()) job->metadata["status"] = "in_progress";
    }
    proto::VideoGenerationRequest request;
    BinaryPayload payload;
    std::string message;
    if (!job->cancelled()) {
      py::gil_scoped_acquire gil;
      try {
        auto [header, data, hit] =
            encoder.value.attr("encode")(spec.value)
                .cast<std::tuple<std::string, std::string, bool>>();
        {
          std::lock_guard lock(store->mutex);
          job->metadata["conditioning_cache_hit"] = hit;
        }
        if (json2pb::JsonToProtoMessage(header, &request, {}, &message))
          payload = BinaryPayload(data);
      } catch (const py::error_already_set& e) {
        LOG(ERROR) << "Video encoding failed: " << e.what();
      }
    }
    if (payload.empty() || job->cancelled()) {
      for (size_t i = 0; i < job->videos.size(); ++i)
        master->get_rate_limiter()->decrease_one_request();
      std::lock_guard lock(store->mutex);
      if (!job->cancelled())
        job->metadata["error"] = {{"message", "Video conditioning failed"}};
      job->metadata["status"] = job->cancelled() ? "cancelled" : "failed";
      job->pending = 0;
      job->finished = Clock::now();
      store->changed.notify_all();
      return;
    }
    const auto seed = request.parameters().seed();
    for (size_t i = 0; i < job->videos.size(); ++i) {
      request.set_request_id(job->id + "-" + std::to_string(i));
      request.mutable_parameters()->set_seed(seed + i);
      DiTRequestParams params(request, "", "", payload);
      params.control = job->controls[i];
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
    : impl_(std::make_unique<Impl>()) {
  impl_->master = master;
  CHECK(Py_IsInitialized())
      << "Video prompt encoding requires the Python runtime";
  const auto& config = DiTConfig::get_instance();
  py::gil_scoped_acquire gil;
  impl_->encoder.value = py::module_::import("xllm.python.dit.video_request")
                             .attr("VideoPromptEncoder")(
                                 master->options().model_path(),
                                 model,
                                 config.dit_video_encoder_device(),
                                 config.dit_h3_task_type(),
                                 config.dit_generation_image_area_max(),
                                 config.dit_video_conditioning_cache_mib());
}

VideoJobs::~VideoJobs() = default;

void VideoJobs::process(brpc::Controller* ctrl,
                        google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  const auto& http = ctrl->http_request();
  const auto& uri = http.uri();
  const auto& path = uri.path();
  bool root = path == "/v1/videos" || path == "/v1/videos/";
  if (root && http.method() == brpc::HTTP_METHOD_POST) {
    if (ctrl->request_attachment().size() > kMaxUpload)
      return error(ctrl, 413, "Video input too large");
    impl_->parsing.schedule(
        [this, ctrl, done = guard.release()] { impl_->create(ctrl, done); });
    return;
  }
  auto& store = *impl_->store;
  std::unique_lock lock(store.mutex);
  store.make_room(0, 0);
  if (root && http.method() == brpc::HTTP_METHOD_GET) {
    Json items = Json::array();
    for (const auto& job : std::views::reverse(store.jobs))
      items.push_back(job->snapshot());
    lock.unlock();
    return reply(ctrl, {{"object", "list"}, {"data", std::move(items)}});
  }
  if (!path.starts_with("/v1/videos/"))
    return error(ctrl, 404, "Unknown video path");
  auto id = path.substr(11);
  bool content = id.ends_with("/content");
  if (content) id.resize(id.size() - 8);
  auto it = std::ranges::find(store.jobs, id, &Job::id);
  if (it == store.jobs.end()) return error(ctrl, 404, "Unknown video");
  auto job = *it;
  if (!content && http.method() == brpc::HTTP_METHOD_DELETE) {
    if (job->pending) {
      for (auto& control : job->controls) control->cancelled.store(true);
      job->metadata["status"] = "cancelling";
      store.changed.notify_all();
      return reply(ctrl, job->snapshot(), 202);
    }
    store.remove(job);
    return reply(ctrl,
                 {{"id", id}, {"object", "video.deleted"}, {"deleted", true}});
  }
  if (http.method() != brpc::HTTP_METHOD_GET)
    return error(ctrl, 405, "Method not allowed");
  if (!content) return reply(ctrl, job->snapshot());
  const auto* arg = uri.GetQuery("index");
  if (arg && (arg->size() != 1 || arg->front() < '0' || arg->front() > '9'))
    return error(ctrl, 400, "Invalid index");
  size_t index = arg ? arg->front() - '0' : 0;
  if (index >= job->videos.size()) return error(ctrl, 400, "Invalid index");
  const auto* wait = uri.GetQuery("wait");
  while (wait && *wait == "true" && job->pending && !job->cancelled() &&
         job->videos[index].empty())
    store.changed.wait(lock);
  if (job->videos[index].empty())
    return error(ctrl, 409, "Video not available");
  lock.unlock();
  ctrl->http_response().set_content_type("video/mp4");
  ctrl->response_attachment().append(job->videos[index]);
}
}  // namespace xllm
