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

#include <nlohmann/json.hpp>
#include <string>

#include "api_service/openai_generation_json.h"
#include "core/common/types.h"
#include "core/framework/request/finish_reason.h"
#include "embedding.pb.h"
#include "models.pb.h"

namespace xllm {
class Options;
struct ModelArgs;
}  // namespace xllm

namespace xllm::api_service {

int32_t openai_http_status(StatusCode code);
std::string openai_error_json(StatusCode code,
                              const std::string& message,
                              const std::string& param = "",
                              bool schema_error = false);
nlohmann::json openai_embedding_json(const proto::EmbeddingResponse& response,
                                     const std::string& encoding_format);
nlohmann::json openai_models_json(const proto::ModelListResponse& response);
std::string openai_system_fingerprint(const std::string& configuration);
std::string openai_system_fingerprint(const Options& options,
                                      const ModelArgs* model_args);
void set_proto_stop_reason(const StopReason& reason, proto::StopReason* output);

}  // namespace xllm::api_service
