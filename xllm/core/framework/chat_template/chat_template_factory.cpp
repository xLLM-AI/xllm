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

#include <string_view>

#include "core/framework/chat_template/chat_template.h"
#include "core/framework/chat_template/glm53_chat_template.h"
#include "core/framework/chat_template/rust_chat_template.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_type.h"
#include "core/framework/tokenizer/tokenizer_args.h"
#include "framework/chat_template/deepseek_v32_cpp_template.h"
#include "framework/chat_template/deepseek_v4_cpp_template.h"
#include "framework/chat_template/jinja_chat_template.h"

namespace xllm {
namespace {

// GLM-5 through GLM-5.3 share glm_moe_dsa. The 5.3 template combines
// reasoning effort with support for grouped tool outputs.
bool is_glm53_template(std::string_view source) {
  return source.find("[gMASK]<sop>") != std::string_view::npos &&
         source.find("effective_reasoning_effort") != std::string_view::npos &&
         source.find("is_list_of_outputs") != std::string_view::npos;
}

}  // namespace

std::unique_ptr<ChatTemplate> ChatTemplateFactory::create(
    const TokenizerArgs& tokenizer_args,
    const std::string& model_type) {
  const auto& config = ModelConfig::get_instance();
  if (config.use_cpp_chat_template()) {
    const bool flash = is_glm5_next_target_model_type(model_type);
    if (flash || (model_type == "glm_moe_dsa" &&
                  is_glm53_template(tokenizer_args.chat_template()))) {
      LOG(INFO) << "Using native GLM-5.3 chat template for model_type: "
                << model_type;
      return std::make_unique<Glm53ChatTemplate>(/*multimodal=*/flash);
    }
    if (model_type == "deepseek_v32") {
      LOG(INFO) << "Using native C++ chat template for "
                << "model_type: " << model_type;
      return std::make_unique<DeepseekV32CppTemplate>(tokenizer_args);
    } else if (model_type == "deepseek_v4" || model_type == "deepseek_v41") {
      LOG(INFO) << "Using native C++ chat template for "
                << "model_type: " << model_type;
      return std::make_unique<DeepseekV4CppTemplate>(tokenizer_args);
    } else if (model_type != "glm_moe_dsa") {
      LOG(FATAL) << "No native chat template enabled for model_type: "
                 << model_type;
    }
  }
  if (config.use_minijinja()) {
    LOG(INFO) << "Using Rust MiniJinja chat template for model_type: "
              << model_type;
    return std::make_unique<RustChatTemplate>(tokenizer_args);
  }
  LOG(INFO) << "Using Jinja chat template for "
            << "model_type: " << model_type;
  return std::make_unique<JinjaChatTemplate>(tokenizer_args);
}

}  // namespace xllm
