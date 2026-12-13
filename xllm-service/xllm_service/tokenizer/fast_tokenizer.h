/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <tokenizers.h>

#include <optional>

#include "core/framework/tokenizer/fast_tokenizer_backend.h"
#include "tokenizer/tokenizer.h"

namespace xllm_service {

class FastTokenizer : public Tokenizer {
 public:
  explicit FastTokenizer(
      std::string tokenizer_json_path,
      std::optional<xllm::FastTokenizerBackend> backend = std::nullopt);

  ~FastTokenizer() override;

  xllm::FastTokenizerBackend backend() const { return backend_; }

  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const override;

  std::string decode(const Slice<int32_t>& ids,
                     bool skip_special_tokens) const override;

  std::optional<int32_t> token_to_id(
      const std::string_view& token) const override;

  std::string id_to_token(int32_t id) const override;

  size_t vocab_size() const override;

  std::unique_ptr<Tokenizer> clone() const override;

 private:
  std::string tokenizer_json_path_;
  xllm::FastTokenizerBackend backend_;

  TokenizerHandle handle_ = nullptr;
};

}  // namespace xllm_service
