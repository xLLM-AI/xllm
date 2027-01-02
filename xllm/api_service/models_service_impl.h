/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <cstdint>
#include <string>

#include "api_service/api_service_impl.h"
#include "core/common/macros.h"
#include "models.pb.h"

namespace xllm {

class ModelsServiceImpl final : public APIServiceImpl {
 public:
  explicit ModelsServiceImpl(MasterManager& master_manager);

  void list_models(proto::ModelListResponse* response) const;
  std::string list_model_versions() const;

 private:
  DISALLOW_COPY_AND_ASSIGN(ModelsServiceImpl);

  uint32_t created_;
};

}  // namespace xllm
