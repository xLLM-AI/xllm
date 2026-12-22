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

#include "models_service_impl.h"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>

#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "core/distributed_runtime/master.h"
#include "core/distributed_runtime/master_manager.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_path.h"
#include "models.pb.h"

namespace xllm {

ModelsServiceImpl::ModelsServiceImpl(MasterManager& master_manager)
    : APIServiceImpl(master_manager),
      created_(absl::ToUnixSeconds(absl::Now())) {}

void ModelsServiceImpl::list_models(proto::ModelListResponse* response) const {
  response->set_object("list");
  for (const auto* master : master_manager_.masters()) {
    const auto& options = master->options();
    auto* model_card = response->add_data();
    model_card->set_id(options.model_id());
    model_card->set_created(created_);
    model_card->set_object("model");
    model_card->set_owned_by("xllm");
    if (!options.model_path().empty()) {
      model_card->set_root(options.model_path());
    }
    if (const auto* args = master->model_args();
        args && args->max_position_embeddings() > 0) {
      model_card->set_max_model_len(args->max_position_embeddings());
    }
  }
}

std::string ModelsServiceImpl::list_model_versions() const {
  const auto& options = master_manager_.primary_master().options();
  const auto path =
      std::filesystem::path(options.model_path()).lexically_normal();
  return nlohmann::json::array(
             {{
                 {"name", util::get_model_repository_name(path)},
                 {"version", util::get_model_name(path)},
                 {"state", "READY"},
                 {"reason", "normal"},
             }})
      .dump();
}

}  // namespace xllm
