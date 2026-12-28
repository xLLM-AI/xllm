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

#include <brpc/server.h>
#include <butil/endpoint.h>
#include <glog/logging.h>
#include <unistd.h>

#include <csignal>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "api_service/api_service.h"
#include "core/distributed_runtime/master.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/model/model_path.h"
#include "server/health_reporter.h"
#include "server/xllm_server.h"

namespace xllm {

namespace {
volatile std::sig_atomic_t g_quit_flag = 0;

void quit_signal_handler(int /*signum*/) { g_quit_flag = 1; }

constexpr const char* kModelRoutes =
    "v1/completions => CompletionsHttp,"
    "v1/sample => SampleHttp,"
    "v1/chat/completions => ChatCompletionsHttp,"
    "v1/embeddings => EmbeddingsHttp,"
    "v1/audio/transcriptions => AudioTranscriptionHttp,"
    "v1/audio/translations => AudioTranslationHttp,"
    "v1/rerank => RerankHttp,"
    "v1/messages => AnthropicMessagesHttp,"
    "v1/messages/count_tokens => AnthropicCountTokensHttp,";

constexpr const char* kSharedRoutes =
    "v1/models => ModelsHttp,"
    "v2/repository/index => ModelVersionsHttp,"
    "fork_master => ForkMasterHttp,"
    "sleep => SleepHttp,"
    "wakeup => WakeupHttp,"
    "start_profile => StartProfileHttp,"
    "stop_profile => StopProfileHttp,"
    "link_p2p => LinkP2PHttp,"
    "unlink_p2p => UnlinkP2PHttp";

constexpr const char* kForkOnlyRoute = "fork_master => ForkMasterHttp";

std::string get_model_routes() {
  if (DistributedConfig::get_instance().node_rank() == 0) {
    return std::string(kModelRoutes) + kSharedRoutes;
  }
  if (LoadConfig::get_instance().enable_vmm_weights()) {
    return kForkOnlyRoute;
  }
  return {};
}

void install_quit_signal_handler() {
  g_quit_flag = 0;
  struct sigaction sa = {};
  sa.sa_handler = quit_signal_handler;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
}

void wait_for_quit_signal() {
  while (!g_quit_flag) {
    sleep(1);
  }
}
}  // namespace

bool XllmServer::start(Master& master) {
  if (!add_api_service(master, get_model_routes()) || !start_http()) {
    return false;
  }
  wait_for_shutdown();
  stop_http();
  return true;
}

bool XllmServer::add_control_service(Master& master) {
  return add_api_service(master, kSharedRoutes);
}

bool XllmServer::add_api_service(Master& master, const std::string& routes) {
  const auto& options = master.options();
  const auto path =
      std::filesystem::path(options.model_path()).lexically_normal();
  api_service_ = std::make_unique<APIService>(
      &master,
      std::vector<std::string>{options.model_id()},
      std::vector<std::string>{util::get_model_repository_name(path)},
      std::vector<std::string>{util::get_model_name(path)});
  return add_http_service(*api_service_, routes);
}

bool XllmServer::add_http_service(google::protobuf::Service& service,
                                  const std::string& routes) {
  if (!server_) {
    server_ = std::make_unique<brpc::Server>();
  }
  if (server_->AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE, routes) !=
      0) {
    LOG(ERROR) << "Failed to add HTTP service "
               << service.GetDescriptor()->full_name();
    return false;
  }
  return true;
}

bool XllmServer::start_http() {
  auto options = make_server_options();
  options.health_reporter = &HealthReporter::instance();
  const int32_t port = ServiceConfig::get_instance().port();
  if (server_->Start(port, &options) != 0) {
    LOG(ERROR) << "Failed to start server on port " << port;
    return false;
  }
  LOG(INFO) << "Brpc Server started on port " << port
            << ", idle_timeout_s: " << options.idle_timeout_sec
            << ", num_threads: " << options.num_threads;

  listen_address_ =
      std::string(butil::endpoint2str(server_->listen_address()).c_str());
  listen_port_ = port;
  has_initialized_ = true;

  const pid_t pid = getpid();
  LOG(INFO) << "     Started server process [" << pid << "]";
  LOG(INFO) << "     Waiting for application startup.";
  LOG(INFO) << "     Application startup complete.";

  install_quit_signal_handler();
  return true;
}

void XllmServer::wait_for_shutdown() {
  wait_for_quit_signal();

  LOG(INFO) << "     Shutting down";
  LOG(INFO) << "     Waiting for application shutdown.";
}

void XllmServer::stop_http() {
  stop();
  server_.reset();
  api_service_.reset();

  LOG(INFO) << "     Application shutdown complete.";
  LOG(INFO) << "     Finished server process [" << getpid() << "]";
}

}  // namespace xllm
