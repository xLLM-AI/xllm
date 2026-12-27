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

#include "server/xllm_server.h"

#include <brpc/server.h>
#include <butil/at_exit.h>
#include <butil/endpoint.h>
#include <glog/logging.h>

#include <utility>

#include "core/disaggregation/pd_service.h"
#include "core/distributed_runtime/collective_service.h"
#include "core/distributed_runtime/worker_endpoint.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/service_config.h"

namespace xllm {

namespace {
bool configure_generic_server(brpc::Server* server,
                              google::protobuf::Service* service,
                              const std::string& server_name) {
  if (server->AddService(service, brpc::SERVER_DOESNT_OWN_SERVICE) != 0) {
    LOG(ERROR) << "Fail to add " << server_name << " service";
    return false;
  }
  return true;
}
}  // namespace

XllmServer::XllmServer() { butil::AtExitManager exit_manager; }

XllmServer::~XllmServer() {
  stop();

  if (running_thread_ && running_thread_->joinable()) {
    running_thread_->join();
  }
}

bool XllmServer::start(std::unique_ptr<PDService> pd_service) {
  std::string addr("");
  if (!::xllm::ServiceConfig::get_instance().host().empty()) {
    addr =
        ::xllm::ServiceConfig::get_instance().host() + ":" +
        std::to_string(::xllm::DisaggPDConfig::get_instance().disagg_pd_port());
  }
  if (!create_server(pd_service.get(),
                     addr,
                     ::xllm::DisaggPDConfig::get_instance().disagg_pd_port(),
                     "Disagg PD")) {
    return false;
  }

  has_initialized_ = true;
  // Wait until Ctrl-C is pressed, then Stop() and Join() the server.
  server_->Join();
  return true;
}

bool XllmServer::start(
    std::shared_ptr<CollectiveService> collective_service,
    const std::string& addr,
    const std::string& server_name,
    std::shared_ptr<google::protobuf::Service> additional_service) {
  if (!create_server(collective_service.get(),
                     addr,
                     /*port=*/-1,
                     server_name,
                     additional_service.get())) {
    return false;
  }

  running_thread_ = std::make_unique<std::thread>(
      [this,
       collective_service = std::move(collective_service),
       additional_service = std::move(additional_service)]() {
        has_initialized_ = true;
        server_->Join();
      });

  return true;
}

bool XllmServer::start(std::shared_ptr<WorkerEndpoint> worker_service,
                       const std::string& addr) {
  worker_service_ = worker_service;
  return create_server(worker_service.get(),
                       addr,
                       /*port=*/-1,
                       "DistributeWorker",
                       worker_service->execution_service());
}

bool XllmServer::start(std::shared_ptr<google::protobuf::Service> service,
                       const std::string& addr,
                       const std::string& server_name) {
  return create_server(static_cast<google::protobuf::Service*>(service.get()),
                       addr,
                       /*port=*/-1,
                       server_name);
}

brpc::ServerOptions XllmServer::make_server_options() {
  const auto& config = ServiceConfig::get_instance();
  brpc::ServerOptions options;
  options.idle_timeout_sec = config.rpc_idle_timeout_s();
  options.num_threads = config.num_threads();
  return options;
}

bool XllmServer::create_server(google::protobuf::Service* service,
                               const std::string& addr,
                               int port,
                               const std::string& server_name,
                               google::protobuf::Service* additional_service) {
  server_ = std::make_unique<brpc::Server>();
  if (!configure_generic_server(server_.get(), service, server_name)) {
    return false;
  }
  if (additional_service &&
      !configure_generic_server(
          server_.get(),
          additional_service,
          additional_service->GetDescriptor()->full_name())) {
    return false;
  }

  const auto options = make_server_options();
  butil::EndPoint endpoint;
  if (!addr.empty()) {
    listen_address_ = addr;
    if (butil::str2endpoint(listen_address_.c_str(), &endpoint) < 0) {
      LOG(FATAL) << "Convert listen_address_ to endpoint failed: "
                 << listen_address_;
      return false;
    }
  } else {
    endpoint = butil::EndPoint(butil::IP_ANY, port);
  }

  if (server_->Start(endpoint, &options) != 0) {
    LOG(ERROR) << "Failed to start " << server_name
               << " server on address: " << endpoint;
    return false;
  }

  listen_address_ =
      std::string(butil::endpoint2str(server_->listen_address()).c_str());
  listen_port_ = server_->listen_address().port;

  LOG(INFO) << server_name << " server started on address "
            << server_->listen_address()
            << ", idle_timeout_sec: " << options.idle_timeout_sec
            << ", num_threads: " << options.num_threads;

  return true;
}

void XllmServer::run() {
  if (has_initialized_) {
    return;
  }

  has_initialized_ = true;
  server_->Join();
}

void XllmServer::stop() {
  if (!server_) {
    return;
  }
  server_->Stop(0);
  // Join waits for result RPC closures, which may need a shutdown wakeup.
  // Retain the externally owned service while issuing that notification.
  if (auto worker_service = worker_service_.lock(); worker_service != nullptr) {
    worker_service->begin_shutdown();
  }
  server_->Join();
}

}  // namespace xllm
