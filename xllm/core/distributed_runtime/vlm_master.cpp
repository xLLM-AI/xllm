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

#include "vlm_master.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/message.h"
#include "core/disaggregation/pd_service_impl.h"
#include "core/distributed_runtime/engine_dispatch.h"
#include "core/distributed_runtime/kv_transfer_coordinator.h"
#include "core/distributed_runtime/model_residency_coordinator.h"
#include "core/distributed_runtime/runtime_options_creator.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/parallel_config_validation.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/multimodal/mm_data.h"
#include "framework/chat_template/chat_template_factory.h"
#include "framework/model/model_args.h"
#include "framework/request/request.h"
#if defined(USE_NPU)
#include "models/model_registry.h"
#endif
#include "core/common/types.h"
#include "distributed_runtime/xservice_client.h"
#include "runtime/options.h"
#include "scheduler/scheduler_factory.h"
#include "server/xllm_server_registry.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"
#include "vlm_engine.h"

namespace xllm {

namespace {

std::vector<Message> build_user_messages_from_image_urls(
    std::string prompt,
    const std::vector<std::string>& image_urls) {
  MMContentVec contents;
  contents.reserve(image_urls.size() + 1);
  for (const auto& url : image_urls) {
    contents.emplace_back("image_url", ImageURL{url});
  }
  contents.emplace_back("text", std::move(prompt));

  std::vector<Message> messages;
  messages.emplace_back("user", std::move(contents));
  return messages;
}

// Extracts the final prompt from a single message, concatenating its text
// contents in order and skipping non-text (image/video/audio) contents.
//
// The offline "prompt as-is" contract expects the caller to hand in exactly
// one message whose text is the final prompt already assembled with the
// chat template (images may ride along as non-text contents). Multi-turn
// conversations must go through the chat template path instead; joining
// their texts would silently mash the roles together, so any other message
// shape returns std::nullopt and fails the request.
std::optional<std::string> join_message_texts(
    const std::vector<Message>& messages) {
  if (messages.size() != 1) {
    return std::nullopt;
  }
  const auto& message = messages.front();
  if (auto text = std::get_if<std::string>(&message.content)) {
    return *text;
  }
  if (auto contents = std::get_if<MMContentVec>(&message.content)) {
    std::string prompt;
    for (const auto& content : *contents) {
      if (content.type == "text") {
        prompt += content.text;
      }
    }
    return prompt;
  }
  return std::nullopt;
}

// Throws std::invalid_argument describing the violation when messages do not
// satisfy the offline "prompt as-is" contract (see join_message_texts).
// Offline-only: raised on the caller thread so pybind surfaces it to the
// Python caller at the call site, instead of returning an empty prompt that
// is hard to trace.
[[noreturn]] void throw_prompt_as_is_error(
    const std::vector<Message>& messages) {
  std::string roles;
  for (const auto& message : messages) {
    if (!roles.empty()) {
      roles += ", ";
    }
    roles += message.role;
  }
  throw std::invalid_argument(
      "use_prompt_as_is expects exactly 1 message holding the final prompt "
      "(images allowed as non-text contents), got " +
      std::to_string(messages.size()) + " messages [" + roles +
      "]; apply the chat template for multi-turn conversations");
}

}  // namespace

VLMMaster::VLMMaster(const Options& options)
    : Master(options), master_status_(options.master_status()) {
  const SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  const std::string model_type =
      get_model_type(options_.model_path(), options_.backend());
  options_.enable_mla(should_enable_mla(model_type, options_.backend()));
#if defined(USE_NPU)
  resolve_npu_kernel_backend(&options_, /*model_component=*/"causal_vlm");
#endif
  CHECK(!options_.enable_disagg_pd() ||
        options_.kv_cache_transfer_mode() != "PULL")
      << "VLM disaggregated PD does not support KV cache PULL.";
