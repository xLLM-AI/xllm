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

#pragma once

#include "xllm-omni/api_service/dit_api_service.h"
#include "xllm/server/xllm_server.h"

namespace xllm_omni {

class DiTMaster;

class XllmOmniServer final {
 public:
  explicit XllmOmniServer(DiTMaster& master);

  bool run();

 private:
  DiTMaster& master_;
  DiTAPIService generation_service_;
  xllm::XllmServer server_;
};

}  // namespace xllm_omni
