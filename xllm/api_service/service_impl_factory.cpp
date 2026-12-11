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

#include "api_service/service_impl_factory.h"

#include <glog/logging.h>

#include <functional>
#include <unordered_map>

#include "api_service.h"
#include "api_service/serving_mode.h"
#include "core/distributed_runtime/dit_master.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/config/model_config.h"

namespace xllm {

void ServiceImplFactory::create(
    APIService* service,
    Master* master,
    const std::vector<std::string>& model_names,
    const std::vector<std::string>& model_repository_names,
    const std::vector<std::string>& model_versions) {
  using InitFn = std::function<void(
      APIService*, Master*, const std::vector<std::string>&)>;

  static const std::unordered_map<int8_t, InitFn> kRegistry = {
      {static_cast<int8_t>(ServingMode::LLM),
       [](APIService* self,
          Master* master,
          const std::vector<std::string>& models) {
         auto* llm_master = dynamic_cast<LLMMaster*>(master);
         CHECK(llm_master != nullptr);
         self->anthropic_service_impl_ = std::make_unique<AnthropicServiceImpl>(
             llm_master, models, self->master_manager_);
         self->completion_service_impl_ =
             std::make_unique<CompletionServiceImpl>(
                 llm_master, models, self->master_manager_);
         self->sample_service_impl_ = std::make_unique<SampleServiceImpl>(
             llm_master, models, self->master_manager_);
         self->chat_service_impl_ = std::make_unique<ChatServiceImpl>(
             llm_master, models, self->master_manager_);
       }},
      {static_cast<int8_t>(ServingMode::VLM),
       [](APIService* self,
          Master* master,
          const std::vector<std::string>& models) {
         auto* vlm_master = dynamic_cast<VLMMaster*>(master);
         CHECK(vlm_master != nullptr);
         self->anthropic_service_impl_ = std::make_unique<AnthropicServiceImpl>(
             vlm_master, models, self->master_manager_);
         self->completion_service_impl_ =
             std::make_unique<CompletionServiceImpl>(
                 vlm_master, models, self->master_manager_);
         self->sample_service_impl_ = std::make_unique<SampleServiceImpl>(
             vlm_master, models, self->master_manager_);
         self->chat_service_impl_ = std::make_unique<ChatServiceImpl>(
             vlm_master, models, self->master_manager_);
         self->mm_chat_service_impl_ =
             std::make_unique<MMChatServiceImpl>(vlm_master, models);
         self->mm_embedding_service_impl_ =
             std::make_unique<MMEmbeddingServiceImpl>(vlm_master, models);
         self->audio_transcription_service_impl_ =
             std::make_unique<SpeechToTextServiceImpl>(
                 vlm_master, models, SpeechToTextTask::TRANSCRIBE);
         self->audio_translation_service_impl_ =
             std::make_unique<SpeechToTextServiceImpl>(
                 vlm_master, models, SpeechToTextTask::TRANSLATE);
       }},
      {static_cast<int8_t>(ServingMode::DIT),
       [](APIService* self,
          Master* master,
          const std::vector<std::string>& models) {
         auto* dit_master = dynamic_cast<DiTMaster*>(master);
         CHECK(dit_master != nullptr);
         self->image_generation_service_impl_ =
             std::make_unique<ImageGenerationServiceImpl>(dit_master, models);
         self->audio_generation_service_impl_ =
             std::make_unique<AudioGenerationServiceImpl>(dit_master, models);
         self->text_generation_service_impl_ =
             std::make_unique<TextGenerationServiceImpl>(dit_master, models);
         self->video_generation_service_impl_ =
             std::make_unique<VideoGenerationServiceImpl>(dit_master, models);
       }},
  };

  ServingMode mode = to_serving_mode(master->options().backend());
  auto it = kRegistry.find(static_cast<int8_t>(mode));
  if (it != kRegistry.end()) {
    it->second(service, master, model_names);
  } else {
    LOG(FATAL) << "Unsupported serving mode for backend: "
               << master->options().backend();
  }

  if (mode == ServingMode::LLM ||
      (mode == ServingMode::VLM &&
       ModelConfig::is_python_model_impl(
           ModelConfig::get_instance().model_impl()))) {
    if (mode == ServingMode::LLM || master->options().task_type() == "embed") {
      service->embedding_service_impl_ = std::make_unique<EmbeddingServiceImpl>(
          master, model_names, service->master_manager_);
    }
    if (ModelConfig::get_instance().enable_qwen3_reranker()) {
      service->rerank_service_impl_ = std::make_unique<Qwen3RerankServiceImpl>(
          master, model_names, service->master_manager_);
    } else {
      service->rerank_service_impl_ = std::make_unique<RerankServiceImpl>(
          master, model_names, service->master_manager_);
    }
  }

  CHECK_EQ(model_names.size(), model_repository_names.size())
      << "Models and model_repository_names size mismatch: "
      << "model_names.size()=" << model_names.size()
      << ", model_repository_names.size()=" << model_repository_names.size();
  CHECK_EQ(model_names.size(), model_versions.size())
      << "Models and model_versions size mismatch: model_names.size()="
      << model_names.size()
      << ", model_versions.size()=" << model_versions.size();

  service->models_service_impl_ = std::make_unique<ModelsServiceImpl>(
      model_names,
      model_repository_names,
      model_versions,
      master->options().model_path(),
      master->model_args() ? master->model_args()->max_position_embeddings()
                           : 0,
      service->master_manager_);
}

}  // namespace xllm
