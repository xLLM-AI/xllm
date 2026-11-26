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

#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string>
#include <string_view>

#include "core/common/macros.h"
#include "core/framework/config/option_category.h"

namespace xllm {

class JsonReader;

class ModelConfig final {
 public:
  ModelConfig() = default;
  ~ModelConfig() = default;

  static ModelConfig& get_instance();

  void from_flags();
  void from_json(const JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;
  void initialize();
  void normalize_cpp_chat_template(const std::string& model_type);

  [[nodiscard]] static bool is_python_model_impl(std::string_view model_impl);
  [[nodiscard]] static std::optional<std::string>
  validate_python_speculative_decode(std::string_view model_impl,
                                     std::string_view model_type,
                                     int32_t num_speculative_tokens,
                                     std::string_view speculative_algorithm);

  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "MODEL OPTIONS",
        {"model_id",
         "model",
         "model_impl",
         "backend",
         "task",
         "use_ctc",
         "enable_engram_host_offload",
         "enable_return_embedding_modality_tags",
         "python_model_path",
         "limit_image_per_prompt",
         "max_encoder_cache_size",
         "max_processor_cache_items",
         "reasoning_parser",
         "tool_call_parser",
         "enable_qwen3_reranker",
         "enable_return_mm_full_embeddings",
         "mm_allowed_media_origins",
         "mm_download_headers",
         "flashinfer_workspace_buffer_size",
         "use_audio_in_video",
         "use_cpp_chat_template",
         "audio_max_upload_file_mb",
         "audio_max_decode_duration_s"}};
    return kOptionCategory;
  }

  PROPERTY(std::string, model_id);

  PROPERTY(std::string, model);

  PROPERTY(std::string, model_impl);

  PROPERTY(std::string, python_model_path);

  PROPERTY(std::string, backend);

  PROPERTY(std::string, task) = "generate";

  PROPERTY(bool, use_ctc) = false;

  PROPERTY(bool, enable_engram_host_offload) = true;

  PROPERTY(bool, enable_return_embedding_modality_tags) = false;

  PROPERTY(int32_t, limit_image_per_prompt) = 8;

  PROPERTY(int64_t, max_encoder_cache_size) = 0;

  PROPERTY(int64_t, max_processor_cache_items) = 256;

  PROPERTY(std::string, reasoning_parser);

  PROPERTY(std::string, tool_call_parser);

  PROPERTY(bool, enable_qwen3_reranker) = false;

  PROPERTY(bool, enable_return_mm_full_embeddings) = false;

  PROPERTY(std::string, mm_allowed_media_origins) = "{}";
  PROPERTY(std::string, mm_download_headers) = "";

  PROPERTY(int32_t, flashinfer_workspace_buffer_size) = 128 * 1024 * 1024;

  PROPERTY(bool, use_audio_in_video) = false;

  PROPERTY(bool, use_cpp_chat_template) = true;

  PROPERTY(int32_t, audio_max_upload_file_mb) = 25;

  PROPERTY(int32_t, audio_max_decode_duration_s) = 600;
};

}  // namespace xllm
