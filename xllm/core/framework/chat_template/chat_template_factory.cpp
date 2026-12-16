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

#include "framework/chat_template/chat_template_factory.h"

#include <glog/logging.h>

#include "core/framework/chat_template/rust_chat_template.h"

namespace xllm {

std::unique_ptr<ChatTemplate> ChatTemplateFactory::create(
    const TokenizerArgs& tokenizer_args,
    const std::string& model_type) {
  if (auto native = create_native(tokenizer_args, model_type)) {
    LOG(INFO) << "Using native C++ chat template for model_type: "
              << model_type;
    return native;
  }
  LOG(INFO) << "Using Rust MiniJinja chat template for model_type: "
            << model_type;
  return std::make_unique<RustChatTemplate>(tokenizer_args);
}

}  // namespace xllm
