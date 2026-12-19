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

#include <brpc/server.h>
#include <butil/endpoint.h>
#include <glog/logging.h>
#include <unistd.h>

#include <csignal>

#include "api_service/api_service.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/service_config.h"
#include "server/health_reporter.h"
#include "server/xllm_server.h"

namespace xllm {

namespace {
volatile std::sig_atomic_t g_quit_flag = 0;

void quit_signal_handler(int /*signum*/) { g_quit_flag = 1; }

constexpr const char* kApiServiceRoutes =
    "v1/completions => CompletionsHttp,"
    "v1/sample => SampleHttp,"
    "v1/chat/completions => ChatCompletionsHttp,"
    "v1/embeddings => EmbeddingsHttp,"
    "v1/models => ModelsHttp,"
    "v1/image/generation => ImageGenerationHttp,"
    "v1/audio/transcriptions => AudioTranscriptionHttp,"
    "v1/audio/translations => AudioTranslationHttp,"
    "v1/video/generation => VideoGenerationHttp,"
    "v1/videos => AsyncVideoGenerationHttp,"
    "v1/videos/* => AsyncVideoGenerationHttp,"
    "v1/rerank => RerankHttp,"
    "v1/messages => AnthropicMessagesHttp,"
    "v1/messages/count_tokens => AnthropicCountTokensHttp,"
    "v2/repository/index => ModelVersionsHttp,"
    "fork_master => ForkMasterHttp,"
    "sleep => SleepHttp,"
    "wakeup => WakeupHttp,"
    "start_profile => StartProfileHttp,"
    "stop_profile => StopProfileHttp,"
    "link_p2p => LinkP2PHttp,"
    "unlink_p2p => UnlinkP2PHttp";

constexpr const char* kForkOnlyRoute = "fork_master => ForkMasterHttp";

void install_quit_signal_handler() {
  g_quit_flag = 0;
  struct sigaction sa = {};
  sa.sa_handler = quit_signal_handler;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, /*oldact=*/nullptr);
  sigaction(SIGTERM, &sa, /*oldact=*/nullptr);
}

void wait_for_quit_signal() {
  while (!g_quit_flag) {
    sleep(/*seconds=*/1);
  }
}

}  // namespace

bool XllmServer::start(std::unique_ptr<APIService> service) {
  server_ = std::make_unique<brpc::Server>();
  const char* routes = DistributedConfig::get_instance().node_rank() == 0
                           ? kApiServiceRoutes
                           : kForkOnlyRoute;
  if (server_->AddService(
          service.get(), brpc::SERVER_DOESNT_OWN_SERVICE, routes) != 0) {
    LOG(ERROR) << "Fail to add api service";
    return false;
  }

  const auto& config = ServiceConfig::get_instance();
  brpc::ServerOptions options;
  options.idle_timeout_sec = config.rpc_idle_timeout_s();
  options.num_threads = config.num_threads();
  options.health_reporter = &HealthReporter::instance();
  if (server_->Start(config.port(), &options) != 0) {
    LOG(ERROR) << "Failed to start server on port " << config.port();
    return false;
  }
  LOG(INFO) << "Brpc Server started on port " << config.port()
            << ", idle_timeout_s: " << config.rpc_idle_timeout_s()
            << ", num_threads: " << config.num_threads();

  listen_address_ =
      std::string(butil::endpoint2str(server_->listen_address()).c_str());
  listen_port_ = config.port();
  has_initialized_ = true;

  auto pid = getpid();
  LOG(INFO) << "     Started server process [" << pid << "]";
  LOG(INFO) << "     Waiting for application startup.";
  LOG(INFO) << "     Application startup complete.";

  install_quit_signal_handler();
  wait_for_quit_signal();

  LOG(INFO) << "     Shutting down";
  LOG(INFO) << "     Waiting for application shutdown.";

  service->prepare_for_shutdown();
  stop();

  LOG(INFO) << "     Application shutdown complete.";
  LOG(INFO) << "     Finished server process [" << pid << "]";

  return true;
}

}  // namespace xllm
