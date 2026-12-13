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

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common/message.h"
#include "common/options.h"
#include "common/rate_limiter.h"
#include "core/framework/chat_template/chat_template.h"
#include "core/framework/constrained/json_object_grammar.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/request.h"
#include "core/framework/request/request_output.h"
#include "core/framework/request/request_params.h"
#include "core/framework/request/request_state.h"
#include "core/framework/request/stopping_checker.h"

namespace xllm {

class Call;
class Tokenizer;

// Factory that assembles a domain Request aggregate from raw user input
// (a text prompt or chat messages) plus RequestParams. It encapsulates prompt
// encoding, token/length validation, sampling/scheduler/stopping parameter
// assembly, and optional JSON-object grammar construction.
//
// The factory holds non-owning references to model configuration owned by
// LLMMaster (tokenizer, chat template, model args, options, rate limiter); the
// owner must outlive the factory. Option-dependent limits and the service-
// routing callback are derived once in the constructor so create() does not
// re-branch on process-start flags. Only the JSON-object grammar cache is
// owned here since it is built lazily and used solely during request creation.
class LLMRequestFactory final {
 public:
  // Turns a batch of request outputs into an xllm-service RPC response.
  // Injected by LLMMaster so the factory can install a batch callback when
  // service routing is enabled, without depending on LLMMaster directly.
  using RpcResponseHandler =
      std::function<std::vector<bool>(const std::vector<RequestOutput>&)>;

  LLMRequestFactory(const Tokenizer* tokenizer,
                    const ChatTemplate* chat_template,
                    const ModelArgs* model_args,
                    const Options* options,
                    RateLimiter* rate_limiter,
                    const std::string& task_type,
                    RpcResponseHandler rpc_response_handler);

  // completion / encode: prompt carries text and/or pre-tokenized tokens.
  std::shared_ptr<Request> create(
      std::string prompt,
      std::optional<std::vector<int>> prompt_tokens,
      const RequestParams& sp,
      std::optional<Call*> call,
      OutputCallback callback,
      std::optional<ChatTemplateGenerationMode> generation_mode = std::nullopt,
      std::chrono::steady_clock::time_point arrival_time =
          std::chrono::steady_clock::now());

  // Chat requests retain the template output until tokenization.
  std::shared_ptr<Request> create(
      const std::vector<Message>& messages,
      std::optional<std::vector<int>> prompt_tokens,
      const RequestParams& sp,
      std::optional<Call*> call,
      OutputCallback callback,
      std::chrono::steady_clock::time_point arrival_time =
          std::chrono::steady_clock::now());

  // Verify and build an explicit batch on a request worker. Results retain
  // input order, with nullptr for requests rejected through callback. Each
  // input owns one rate-limit slot, as with the master's single-request path.
  std::vector<std::shared_ptr<Request>> create_batch(
      std::vector<std::string> prompts,
      const std::vector<RequestParams>& params,
      const BatchOutputCallback& callback,
      std::chrono::steady_clock::time_point arrival_time =
          std::chrono::steady_clock::now());

  std::vector<std::shared_ptr<Request>> create_batch(
      const std::vector<std::vector<Message>>& conversations,
      const std::vector<RequestParams>& params,
      const BatchOutputCallback& callback,
      std::chrono::steady_clock::time_point arrival_time =
          std::chrono::steady_clock::now());

 private:
  std::shared_ptr<Request> create_from_prompt(
      PromptText prompt,
      std::optional<std::vector<int>> prompt_tokens,
      const RequestParams& sp,
      std::optional<Call*> call,
      OutputCallback callback,
      std::optional<ChatTemplateGenerationMode> generation_mode,
      std::chrono::steady_clock::time_point arrival_time);

  struct BatchPrompt {
    std::string text;
    std::optional<ChatTemplateGenerationMode> generation_mode;
  };

  std::vector<std::shared_ptr<Request>> create_batch(
      size_t num_requests,
      const std::vector<RequestParams>& params,
      const BatchOutputCallback& callback,
      const std::function<std::optional<BatchPrompt>(size_t)>& prepare_prompt,
      std::chrono::steady_clock::time_point arrival_time);

  // Encodes the prompt (or accepts pre-tokenized input) and validates it
  // against the vocabulary range and the context-length limit. Returns the
  // token ids, or std::nullopt after firing an error callback.
  std::optional<std::vector<int>> encode_and_validate_prompt(
      const PromptText& prompt,
      std::optional<std::vector<int>> prompt_tokens,
      const RequestParams& sp,
      const OutputCallback& callback);

  RequestSamplingParam build_sampling_param(const RequestParams& sp,
                                            size_t best_of) const;

  // Builds the stopping checker, encoding any stop sequences. Returns
  // std::nullopt after firing an error callback when a stop sequence fails to
  // encode.
  std::optional<StoppingChecker> build_stopping_checker(
      const RequestParams& sp,
      uint32_t effective_max_tokens,
      const OutputCallback& callback);

  // Rejects a prompt that already ends in a stop condition (skipped for
  // embedding tasks). Returns false after firing an error callback.
  bool validate_prompt_not_finished(const StoppingChecker& stopping_checker,
                                    const std::vector<int>& prompt_tokens,
                                    const RequestParams& sp,
                                    const OutputCallback& callback) const;

  // Attaches the JSON-object grammar to req_state when requested. Returns
  // false after firing an error callback on failure.
  bool apply_json_object_grammar(
      RequestState& req_state,
      const RequestParams& sp,
      std::optional<ChatTemplateGenerationMode> generation_mode,
      const OutputCallback& callback);

  std::shared_ptr<const JsonObjectGrammar> get_json_object_grammar(
      bool reasoning_enabled,
      std::string* error);

  const Tokenizer* tokenizer_ = nullptr;
  const ChatTemplate* chat_template_ = nullptr;
  const ModelArgs* model_args_ = nullptr;
  const Options* options_ = nullptr;
  RateLimiter* rate_limiter_ = nullptr;

  // Derived from Options / ModelArgs / task_type at construction. These fold
  // the process-start branches (chunked prefill, speculative tokens, overlap,
  // embed tasks, service routing) so create() only applies the numbers.
  int32_t prompt_token_limit_ = 0;
  int32_t max_generated_context_len_ = 0;
  size_t seq_capacity_extra_ = 0;
  bool skip_prompt_finish_check_ = false;
  OutputsFunc batch_callback_;

  std::mutex json_object_grammar_mutex_;
  std::shared_ptr<const JsonObjectGrammar> json_object_grammar_;
  std::shared_ptr<const JsonObjectGrammar> json_reasoning_grammar_;
};

}  // namespace xllm
