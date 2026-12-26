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
#include <glog/logging.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/util/slice.h"

namespace xllm_service {

using xllm::Slice;

class Tokenizer {
 public:
  virtual ~Tokenizer() = default;

  virtual bool encode(const std::string_view& text,
                      std::vector<int32_t>* ids,
                      bool add_special_tokens = true) const = 0;

  virtual std::string decode(const Slice<int32_t>& ids,
                             bool skip_special_tokens) const = 0;

  virtual std::optional<int32_t> token_to_id(
      const std::string_view& token) const = 0;

  virtual std::string id_to_token(int32_t id) const = 0;

  virtual size_t vocab_size() const = 0;

  // Exercise both directions before this instance is made available to
  // requests.
  virtual void warmup() const {
    std::vector<int32_t> ids;
    CHECK(encode("warmup", &ids));
    (void)decode(ids, /*skip_special_tokens=*/false);
    (void)decode(ids, /*skip_special_tokens=*/true);
  }

  virtual std::unique_ptr<Tokenizer> clone() const = 0;
};

}  // namespace xllm_service
