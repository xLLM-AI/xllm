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

#include <optional>

#include "core/framework/tokenizer/fast_tokenizer_impl.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/framework/tokenizer/tokenizer_args.h"
#include "core/framework/tokenizer/tokenizers/tokenizers.h"

namespace xllm {

class FastTokenizer : public Tokenizer {
 public:
  explicit FastTokenizer(const TokenizerArgs& tokenizer_args,
                         std::optional<FastTokenizerImpl> impl = std::nullopt);

  ~FastTokenizer() override;

  FastTokenizerImpl impl() const { return impl_; }

  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const override;

  bool encode_prompt(const PromptText& prompt,
                     std::vector<int32_t>* ids,
                     bool add_special_tokens) const override;

  bool parallel_batch_encode_enabled() const override;

  bool batch_encode(const std::vector<std::string>& texts,
                    std::vector<std::vector<int32_t>>* ids,
                    bool add_special_tokens = true) const override;

  std::string decode(const Slice<int32_t>& ids,
                     bool skip_special_tokens) const override;

  std::string decode_token(int32_t id) const override;

  std::optional<int32_t> token_to_id(
      const std::string_view& token) const override;

  std::string id_to_token(int32_t id) const override;

  size_t vocab_size() const override;

  std::unique_ptr<Tokenizer> clone() const override;

 private:
  bool encode_impl(std::string_view text,
                   std::vector<int32_t>* ids,
                   bool add_special_tokens,
                   decltype(&tokenizers_encode) encode_fn) const;

  TokenizerArgs tokenizer_args_;
  FastTokenizerImpl impl_;
  bool byte_level_decoder_ = false;
  TokenizerHandle handle_ = nullptr;
  std::optional<int32_t> bos_token_id_;
  std::optional<int32_t> eos_token_id_;
};

}  // namespace xllm
