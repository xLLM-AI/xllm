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

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/distributed_runtime/llm_master.h"

namespace xllm {

// Keeps the selected master alive through asynchronous API callbacks.
class GenerationMaster final {
 public:
  static std::optional<GenerationMaster> from(std::shared_ptr<Master> master) {
    if (auto llm_master =
            std::dynamic_pointer_cast<LLMMaster>(std::move(master))) {
      return GenerationMaster(std::move(llm_master));
    }
    return std::nullopt;
  }

  std::shared_ptr<Master> handle() const { return master_; }

  const Options& options() const { return master_->options(); }

  const ModelArgs* model_args() const { return master_->model_args(); }

  bool uses_multimodal_processor() const {
    return master_->supports_multimodal();
  }

  std::shared_ptr<LLMMaster> multimodal_chat_master() const {
    return uses_multimodal_processor() ? master_ : nullptr;
  }

  bool supports_text_embeddings() const {
    return options().task_type() == "embed" &&
           (options().backend() == "llm" ||
            !options().enable_return_mm_full_embeddings());
  }

  bool supports_image_input() const {
    return uses_multimodal_processor() && model_args()->image_token_id() != 0;
  }

  const Tokenizer& tokenizer() const { return master_->tokenizer(); }

  const ChatTemplate& chat_template() const { return master_->chat_template(); }

  RateLimiter* get_rate_limiter() const { return master_->get_rate_limiter(); }

  template <typename Input>
  void handle_request(Input input,
                      std::optional<std::vector<int32_t>> tokens,
                      RequestParams params,
                      std::optional<Call*> call,
                      OutputCallback callback) const {
    master_->handle_request(std::move(input),
                            std::move(tokens),
                            std::move(params),
                            call,
                            std::move(callback));
  }

  void handle_batch_request(std::vector<std::string> prompts,
                            std::vector<RequestParams> params,
                            BatchOutputCallback callback) const {
    master_->handle_batch_request(
        std::move(prompts), std::move(params), std::move(callback));
  }

  void count_chat_tokens(std::vector<Message> messages,
                         RequestParams params,
                         std::function<void(Status, int32_t)> callback) const {
    master_->count_chat_tokens(
        std::move(messages), std::move(params), std::move(callback));
  }

  bool handle_rpc_response(const RequestOutput& output) const {
    return master_->handle_rpc_response(output);
  }

 private:
  explicit GenerationMaster(std::shared_ptr<LLMMaster> master)
      : master_(std::move(master)) {}

  std::shared_ptr<LLMMaster> master_;
};

}  // namespace xllm
