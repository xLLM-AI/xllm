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

#include "xllm-omni/server/xllm_omni_server.h"

#include "xllm-omni/core/distributed_runtime/dit_master.h"

namespace xllm_omni {

XllmOmniServer::XllmOmniServer(DiTMaster& master)
    : master_(master),
      generation_service_(&master, {master.options().model_id()}) {}

bool XllmOmniServer::run() {
  constexpr const char* kRoutes =
      "v1/image/generation => ImageGenerationHttp,"
      "v1/images => ImagesHttp,"
      "v1/images/* => ImagesHttp,"
      "v1/video/generation => VideoGenerationHttp,"
      "v1/videos => AsyncVideoGenerationHttp,"
      "v1/videos/* => AsyncVideoGenerationHttp";
  if (!server_.add_control_service(master_) ||
      !server_.add_http_service(generation_service_, kRoutes) ||
      !server_.start_http()) {
    return false;
  }
  server_.wait_for_shutdown();
  // Wake pending generation jobs before brpc joins their RPC closures.
  generation_service_.prepare_for_shutdown();
  server_.stop_http();
  return true;
}

}  // namespace xllm_omni
