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

#include "api_service/anthropic_service_impl.h"
#include "api_service/api_service.h"
#include "api_service/chat_service_impl.h"
#include "api_service/completion_service_impl.h"
#include "api_service/embedding_service_impl.h"
#include "api_service/models_service_impl.h"
#include "api_service/qwen3_rerank_service_impl.h"
#include "api_service/rerank_service_impl.h"
#include "api_service/sample_service_impl.h"
#include "api_service/speech_to_text_service_impl.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/framework/config/model_config.h"

namespace xllm {

void ServiceImplFactory::create(
    APIService* service,
    Master* master,
    const std::vector<std::string>& model_names,
    const std::vector<std::string>& model_repository_names,
    const std::vector<std::string>& model_versions) {
  if (auto* llm_master = dynamic_cast<LLMMaster*>(master)) {
    const bool multimodal = llm_master->supports_multimodal();
    service->anthropic_service_impl_ = std::make_unique<AnthropicServiceImpl>(
        llm_master, model_names, service->master_manager_);
    service->completion_service_impl_ = std::make_unique<CompletionServiceImpl>(
        llm_master, model_names, service->master_manager_);
    service->sample_service_impl_ = std::make_unique<SampleServiceImpl>(
        llm_master, model_names, service->master_manager_);
    service->chat_service_impl_ =
        std::make_unique<ChatServiceImpl>(service->master_manager_);
    if (multimodal) {
      service->mm_embedding_service_impl_ =
          std::make_unique<MMEmbeddingServiceImpl>(llm_master, model_names);
      service->audio_transcription_service_impl_ =
          std::make_unique<SpeechToTextServiceImpl>(
              llm_master, model_names, SpeechToTextTask::TRANSCRIBE);
      service->audio_translation_service_impl_ =
          std::make_unique<SpeechToTextServiceImpl>(
              llm_master, model_names, SpeechToTextTask::TRANSLATE);
    }

    if (!multimodal || llm_master->options().uses_python_model()) {
      if (!multimodal || llm_master->options().task_type() == "embed") {
        service->embedding_service_impl_ =
            std::make_unique<EmbeddingServiceImpl>(
                master, model_names, service->master_manager_);
      }
      if (ModelConfig::get_instance().enable_qwen3_reranker()) {
        service->rerank_service_impl_ =
            std::make_unique<Qwen3RerankServiceImpl>(
                master, model_names, service->master_manager_);
      } else {
        service->rerank_service_impl_ = std::make_unique<RerankServiceImpl>(
            master, model_names, service->master_manager_);
      }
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
