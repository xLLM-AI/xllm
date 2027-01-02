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

#include "xllm-omni/api_service/image_service.h"

#include <absl/strings/numbers.h>
#include <brpc/closure_guard.h>
#include <butil/base64.h>

#include <algorithm>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xllm-omni/api_service/image_request_adapter.h"
#include "xllm-omni/core/distributed_runtime/dit_master.h"
#include "xllm/api_service/openai_json.h"
#include "xllm/api_service/request_id.h"
#include "xllm/core/common/metrics.h"
#include "xllm/core/util/uuid.h"

namespace xllm_omni {
namespace {
using Json = nlohmann::json;
using Control = DiTRequestControl;

constexpr size_t kMaxJobs = 128;
constexpr size_t kResultBytes = 512ULL << 20;
constexpr int32_t kLifetimeSeconds = 600;
constexpr std::string_view kPrefix = "/v1/images/";

void reply(brpc::Controller* ctrl, const Json& value, int32_t status = 200) {
  ctrl->http_response().set_status_code(status);
  ctrl->http_response().set_content_type("application/json");
  ctrl->response_attachment().append(value.dump());
}

void error(brpc::Controller* ctrl, int32_t status, const std::string& message) {
  reply(ctrl, {{"error", {{"message", message}}}}, status);
}

class Response {
 public:
  Response(brpc::Controller* ctrl, google::protobuf::Closure* done)
      : ctrl(ctrl), guard(done) {}
  brpc::Controller* ctrl;
  brpc::ClosureGuard guard;
};

class Job {
 public:
  std::string id;
  std::string model;
  std::time_t created = std::time(nullptr);
  std::time_t completed = 0;
  std::vector<std::shared_ptr<Control>> controls;
  std::vector<std::string> images;
  size_t pending = 0;
  size_t bytes = 0;
  std::unique_ptr<Response> response;
  bool urls = false;
  int32_t failure = 0;
  std::string message;

  void cancel() {
    for (auto& control : controls) {
      control->cancelled.store(true);
    }
  }

  Json links() const {
    Json data = Json::array();
    for (size_t i = 0; i < images.size(); ++i) {
      data.push_back(
          {{"url",
            "/v1/images/" + id + "/content?index=" + std::to_string(i)}});
    }
    return data;
  }

  Json snapshot() const {
    Json result = {{"id", id},
                   {"object", "image"},
                   {"model", model},
                   {"created_at", created}};
    if (pending) {
      int32_t progress = 0;
      bool started = false;
      for (const auto& control : controls) {
        progress += control->progress.load();
        started |= control->stage.load() != Control::Stage::QUEUED;
      }
      result["status"] = started ? "in_progress" : "queued";
      result["progress"] = progress / controls.size();
    } else {
      result["completed_at"] = completed;
      result["expires_at"] = completed + kLifetimeSeconds;
      result["status"] = failure ? "failed" : "completed";
      result["progress"] = failure ? 0 : 100;
      if (failure) {
        result["error"] = {{"message", message}};
      } else {
        result["data"] = links();
      }
    }
    return result;
  }

  void respond(brpc::Controller* ctrl) const {
    if (failure) {
      return error(ctrl, failure, message);
    }
    Json data = Json::array();
    if (urls) {
      data = links();
    } else {
      for (const auto& image : images) {
        std::string encoded;
        butil::Base64Encode(image, &encoded);
        data.push_back({{"b64_json", std::move(encoded)}});
      }
    }
    reply(ctrl, {{"id", id}, {"created", created}, {"data", std::move(data)}});
  }
};
}  // namespace

// Only the store and the submitted job outlive the HTTP service on shutdown.
class ImageService::Store {
 public:
  std::mutex mutex;
  std::unordered_map<std::string, std::shared_ptr<Job>> jobs;
  bool stopping = false;
  size_t pending_edits = 0;
  size_t bytes = 0;

  void expire() {
    const auto now = std::time(nullptr);
    std::erase_if(jobs, [&](const auto& entry) {
      const auto& job = *entry.second;
      if (job.pending || job.completed + kLifetimeSeconds > now) {
        return false;
      }
      bytes -= job.bytes;
      return true;
    });
  }

  void finish(const std::shared_ptr<Job>& job,
              size_t index,
              DiTRequestOutput output) {
    std::unique_lock lock(mutex);
    if (stopping || !jobs.contains(job->id)) {
      return;
    }
    if (!job->failure) {
      if (output.status && !output.status->ok()) {
        job->failure =
            output.status->code() == xllm::StatusCode::RESOURCE_EXHAUSTED
                ? 429
                : xllm::api_service::openai_http_status(output.status->code());
        job->message = output.status->message();
      } else if (output.outputs.size() != 1 ||
                 output.outputs.front().image.empty()) {
        job->failure = 500;
        job->message = "No image returned";
      } else {
        auto& image = output.outputs.front().image;
        if (image.size() > kResultBytes - bytes) {
          expire();
        }
        if (image.size() > kResultBytes - bytes) {
          job->failure = 503;
          job->message = "Image result storage full";
        } else {
          job->bytes += image.size();
          bytes += image.size();
          job->images[index] = std::move(image);
        }
      }
      if (job->failure) {
        job->cancel();
        bytes -= std::exchange(job->bytes, 0);
        job->images.clear();
      }
    }
    if (--job->pending) {
      return;
    }
    job->completed = std::time(nullptr);
    auto response = std::move(job->response);
    if (response && (!job->urls || job->failure)) {
      bytes -= job->bytes;
      jobs.erase(job->id);
    }
    lock.unlock();
    if (response && !response->ctrl->IsCanceled()) {
      job->respond(response->ctrl);
    }
  }

  void lookup(brpc::Controller* ctrl, std::string path, DiTMaster& master) {
    const auto& request = ctrl->http_request();
    const bool content = path.ends_with("/content");
    if (content) {
      path.resize(path.size() - std::string_view("/content").size());
    }
    std::unique_lock lock(mutex);
    expire();
    const auto it = jobs.find(path);
    if (it == jobs.end() || it->second->response) {
      return error(ctrl, 404, "Image job not found");
    }
    auto job = it->second;
    if (!content && request.method() == brpc::HTTP_METHOD_DELETE) {
      const bool pending = job->pending != 0;
      if (pending) {
        job->cancel();
        job->images.clear();
      }
      bytes -= job->bytes;
      jobs.erase(it);
      lock.unlock();
      if (pending) {
        master.remove_cancelled_requests();
      }
      return reply(
          ctrl, {{"id", path}, {"object", "image.deleted"}, {"deleted", true}});
    }
    if (request.method() != brpc::HTTP_METHOD_GET) {
      return error(ctrl, 405, "Unsupported method");
    }
    if (!content) {
      return reply(ctrl, job->snapshot());
    }
    if (job->pending || job->failure) {
      return error(ctrl, 409, "Image not available");
    }
    const auto* arg = request.uri().GetQuery("index");
    size_t index = 0;
    if ((arg && !absl::SimpleAtoi(*arg, &index)) ||
        index >= job->images.size()) {
      return error(ctrl, 400, "Invalid image index");
    }
    lock.unlock();
    ctrl->http_response().set_content_type("image/png");
    ctrl->response_attachment().append(job->images[index]);
  }
};

ImageService::ImageService(DiTMaster* master, std::string model)
    : master_(master),
      model_(std::move(model)),
      store_(std::make_shared<Store>()) {}

void ImageService::prepare_for_shutdown() {
  std::vector<std::unique_ptr<Response>> pending;
  {
    std::lock_guard lock(store_->mutex);
    store_->stopping = true;
    for (auto& [id, job] : store_->jobs) {
      job->cancel();
      if (job->response) {
        pending.emplace_back(std::move(job->response));
      }
    }
  }
  for (const auto& response : pending) {
    error(response->ctrl, 503, "Image service stopping");
  }
}

void ImageService::process(brpc::Controller* ctrl,
                           google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  const auto& http = ctrl->http_request();
  const auto& path = http.uri().path();
  const bool edit = path == "/v1/images/edits";
  const bool sync = edit || path == "/v1/images/generations";
  if (!sync && path != "/v1/images" && path != kPrefix) {
    if (!path.starts_with(kPrefix)) {
      return error(ctrl, 404, "Unknown image path");
    }
    return store_->lookup(ctrl, path.substr(kPrefix.size()), *master_);
  }
  if (http.method() != brpc::HTTP_METHOD_POST) {
    return error(ctrl, 405, "Expected POST");
  }
  const auto& type = http.content_type();
  if (edit ? !type.starts_with("multipart/form-data")
           : !type.starts_with("application/json")) {
    return error(
        ctrl,
        415,
        edit ? "Expected multipart/form-data" : "Expected application/json");
  }
  if (ctrl->request_attachment().size() > (edit ? 32U << 20 : 1U << 20)) {
    return error(ctrl, 413, "Image request too large");
  }
  if (!edit) {
    return submit(ctrl, guard.release(), sync, false);
  }
  // Downloads and image decoding must not block the brpc worker.
  {
    std::lock_guard lock(store_->mutex);
    if (store_->stopping) {
      return error(ctrl, 503, "Image service stopping");
    }
    if (store_->pending_edits >= 8) {
      COUNTER_INC(server_request_total_limit);
      return error(ctrl, 429, "Image upload queue full");
    }
    ++store_->pending_edits;
  }
  edits_.schedule([this, ctrl, done = guard.release()] {
    submit(ctrl, done, true, true);
    std::lock_guard lock(store_->mutex);
    --store_->pending_edits;
  });
}

void ImageService::submit(brpc::Controller* ctrl,
                          google::protobuf::Closure* done,
                          bool sync,
                          bool edit) {
  brpc::ClosureGuard guard(done);
  api_service::ImageRequest parsed;
  auto status = api_service::parse_image_request(*ctrl, model_, edit, parsed);
  if (!status.ok()) {
    return error(ctrl,
                 xllm::api_service::openai_http_status(status.code()),
                 status.message());
  }
  ctrl->request_attachment().clear();
  DiTRequestParams params(parsed.request,
                          xllm::api_service::resolve_x_request_id(ctrl),
                          "",
                          xllm::BinaryPayload(std::move(parsed.payload)),
                          master_->image_defaults());
  thread_local xllm::ShortUUID uuid;
  auto job = std::make_shared<Job>();
  job->id = "image_" + uuid.random();
  job->model = model_;
  job->pending = parsed.count;
  job->urls = parsed.urls;
  job->images.resize(parsed.count);
  job->controls.reserve(parsed.count);

  // A model may support just one image per forward. Preserve the order of
  // outputs and give each candidate an independent seed and cancellation flag.
  std::vector<DiTRequestParams> candidates;
  candidates.reserve(parsed.count);
  for (int32_t i = 0; i < parsed.count; ++i) {
    auto& candidate = candidates.emplace_back(params);
    candidate.request_id = job->id + "-" + std::to_string(i);
    candidate.control = std::make_shared<Control>();
    candidate.control->stage.store(Control::Stage::QUEUED);
    job->controls.push_back(candidate.control);
    candidate.generation_params.seed += i;
  }
  {
    std::lock_guard lock(store_->mutex);
    store_->expire();
    if (store_->stopping) {
      return error(ctrl, 503, "Image service stopping");
    }
    if (store_->jobs.size() >= kMaxJobs) {
      COUNTER_INC(server_request_total_limit);
      return error(ctrl, 429, "Too many image jobs");
    }
    const auto status = master_->get_rate_limiter()->acquire(parsed.count);
    if (!status.ok()) {
      return error(ctrl,
                   xllm::api_service::openai_http_status(status.code()),
                   status.message());
    }
    store_->jobs.emplace(job->id, job);
    if (sync) {
      // brpc runs the callback on normal completion too. Only keep controls
      // alive.
      ctrl->NotifyOnCancel(brpc::NewCallback(
          +[](std::vector<std::shared_ptr<Control>> controls) {
            for (const auto& control : controls) {
              control->cancelled.store(true);
            }
          },
          job->controls));
      job->response = std::make_unique<Response>(ctrl, guard.release());
    } else {
      reply(ctrl, job->snapshot());
    }
  }
  master_->handle_batch_request(
      std::move(candidates),
      [store = store_, job](size_t index, DiTRequestOutput output) {
        store->finish(job, index, std::move(output));
        return true;
      });
}

}  // namespace xllm_omni
