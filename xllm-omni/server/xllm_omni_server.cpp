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

#include <utility>

#include "xllm-omni/api_service/dit_api_service.h"
#include "xllm-omni/core/distributed_runtime/dit_master.h"
#include "xllm/server/xllm_server.h"

namespace xllm_omni {

bool XllmOmniServer::run(std::unique_ptr<DiTMaster> master) {
  constexpr const char* kRoutes =
      "v1/image/generation => ImageGenerationHttp,"
      "v1/video/generation => VideoGenerationHttp,"
      "v1/videos => AsyncVideoGenerationHttp,"
      "v1/videos/* => AsyncVideoGenerationHttp";
  // Video job pools must join before the server releases their DiTMaster.
  xllm::XllmServer server;
  DiTAPIService generation_service(master.get(),
                                   {master->options().model_id()});
  const bool started = server.add_api_service(std::move(master)) &&
                       server.add_http_service(generation_service, kRoutes) &&
                       server.start_http();
  if (started) {
    server.wait_for_shutdown();
    // Wake pending video jobs before brpc joins their RPC closures.
    generation_service.prepare_for_shutdown();
  }
  server.stop_http();
  return started;
}

}  // namespace xllm_omni
