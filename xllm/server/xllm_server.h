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

#pragma once

#include <google/protobuf/service.h>

#include <memory>
#include <string>
#include <thread>

#include "core/common/macros.h"

namespace brpc {
class Server;
struct ServerOptions;
}  // namespace brpc

namespace xllm {

class CollectiveService;
class PDService;
class WorkerEndpoint;

class Master;

class XllmServer final {
 public:
  XllmServer();
  ~XllmServer();

  bool start(Master& master);

  bool add_control_service(Master& master);
  bool add_http_service(google::protobuf::Service& service,
                        const std::string& routes);
  bool start_http();
  void wait_for_shutdown();
  void stop_http();

  bool start(std::unique_ptr<PDService> pd_service);
  bool start(
      std::shared_ptr<CollectiveService> collective_service,
      const std::string& addr,
      const std::string& server_name,
      std::shared_ptr<google::protobuf::Service> additional_service = nullptr);
  bool start(std::shared_ptr<WorkerEndpoint> worker_service,
             const std::string& addr);
  bool start(std::shared_ptr<google::protobuf::Service> service,
             const std::string& addr,
             const std::string& server_name);

  void run();
  void stop();

  bool has_initialized() const { return has_initialized_; }
  std::string listen_address() const { return listen_address_; }
  int listen_port() const { return listen_port_; }

 private:
  DISALLOW_COPY_AND_ASSIGN(XllmServer);
  static brpc::ServerOptions make_server_options();
  bool add_api_service(Master& master, const std::string& routes);
  bool create_server(google::protobuf::Service* service,
                     const std::string& addr,
                     int port,
                     const std::string& server_name,
                     google::protobuf::Service* additional_service = nullptr);

 private:
  bool has_initialized_ = false;
  int listen_port_ = -1;
  std::string listen_address_;
  std::weak_ptr<WorkerEndpoint> worker_service_;
  std::unique_ptr<google::protobuf::Service> api_service_;
  std::unique_ptr<brpc::Server> server_;
  std::unique_ptr<std::thread> running_thread_;
};

class XllmServerFactory {
 public:
  static std::unique_ptr<XllmServer> create_xllm_server() {
    return std::make_unique<XllmServer>();
  }

 private:
  XllmServerFactory() = default;
  ~XllmServerFactory() = default;
  DISALLOW_COPY_AND_ASSIGN(XllmServerFactory);
};

}  // namespace xllm
