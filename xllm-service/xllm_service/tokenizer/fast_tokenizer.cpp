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

#include "tokenizer/fast_tokenizer.h"

#include <glog/logging.h>

#include <utility>

namespace xllm_service {

FastTokenizer::FastTokenizer(std::string tokenizer_json_path,
                             std::optional<xllm::FastTokenizerBackend> backend)
    : tokenizer_json_path_(std::move(tokenizer_json_path)) {
  const char* path = tokenizer_json_path_.c_str();
  handle_ = backend.has_value()
                ? tokenizers_new_from_path_with_backend(
                      path,
                      static_cast<int32_t>(*backend),
                      /*keep_json_settings=*/true)
                : tokenizers_new_from_path(path, /*keep_json_settings=*/true);
  CHECK(handle_ != nullptr)
      << "Failed to load tokenizer from file: " << tokenizer_json_path_;
  backend_ =
      static_cast<xllm::FastTokenizerBackend>(tokenizers_get_backend(handle_));
}

std::unique_ptr<Tokenizer> FastTokenizer::clone() const {
  return std::make_unique<FastTokenizer>(tokenizer_json_path_, backend_);
}

FastTokenizer::~FastTokenizer() { tokenizers_free(handle_); }

bool FastTokenizer::encode(const std::string_view& text,
                           std::vector<int32_t>* ids,
                           bool add_special_tokens) const {
  TokenizerEncodeResult result{};
  if (!tokenizers_encode(
          handle_, text.data(), text.size(), add_special_tokens, &result)) {
    ids->clear();
    return false;
  }

  ids->assign(result.token_ids, result.token_ids + result.len);
  tokenizers_free_encode_results(&result, /*num_seqs=*/1);

  return true;
}

std::string FastTokenizer::decode(const Slice<int32_t>& ids,
                                  bool skip_special_tokens) const {
  const char* data = nullptr;
  size_t len = 0;
  CHECK(tokenizers_decode(handle_,
                          reinterpret_cast<const uint32_t*>(ids.data()),
                          ids.size(),
                          skip_special_tokens,
                          &data,
                          &len))
      << "Failed to decode token IDs";
  return {data, len};
}

std::optional<int32_t> FastTokenizer::token_to_id(
    const std::string_view& token) const {
  int32_t id = -1;
  tokenizers_token_to_id(handle_, token.data(), token.size(), &id);
  return id == -1 ? std::optional<int32_t>(std::nullopt)
                  : std::optional<int32_t>(id);
}

std::string FastTokenizer::id_to_token(int32_t id) const {
  const char* data = nullptr;
  size_t len = 0;
  tokenizers_id_to_token(handle_, id, &data, &len);
  return {data, len};
}

size_t FastTokenizer::vocab_size() const {
  size_t size;
  tokenizers_get_vocab_size(handle_, &size);
  CHECK(size > 0) << "vocab_size must be greater than 0.";
  return size;
}

}  // namespace xllm_service
