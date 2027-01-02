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

#include <string_view>

#include "core/framework/chat_template/chat_template.h"
#include "core/framework/chat_template/chat_template_factory.h"
#include "core/framework/chat_template/deepseek_v32_chat_template.h"
#include "core/framework/chat_template/deepseek_v41_chat_template.h"
#include "core/framework/chat_template/deepseek_v4_chat_template.h"
#include "core/framework/chat_template/glm53_chat_template.h"
#include "core/framework/chat_template/kimi_k3_chat_template.h"
#include "core/framework/model/model_type.h"
#include "core/framework/tokenizer/tokenizer_args.h"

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

std::unique_ptr<ChatTemplate> ChatTemplateFactory::create_native(
    const TokenizerArgs& tokenizer_args,
    const std::string& model_type) {
  if (is_kimi_k3_family(model_type)) {
    return std::make_unique<KimiK3ChatTemplate>(tokenizer_args);
  }
  const bool flash = is_glm5_next_target_model_type(model_type);
  if (flash || (model_type == "glm_moe_dsa" &&
                is_glm53_template(tokenizer_args.chat_template()))) {
    return std::make_unique<Glm53ChatTemplate>(/*multimodal=*/flash);
  }
  if (model_type == "deepseek_v32") {
    return std::make_unique<DeepseekV32ChatTemplate>(
        tokenizer_args.bos_token());
  }
  if (model_type == "deepseek_v4") {
    return std::make_unique<DeepseekV4ChatTemplate>(tokenizer_args.bos_token());
  }
  if (model_type == "deepseek_v41") {
    return std::make_unique<DeepseekV41ChatTemplate>(
        tokenizer_args.bos_token());
  }
  return nullptr;
}

}  // namespace xllm
