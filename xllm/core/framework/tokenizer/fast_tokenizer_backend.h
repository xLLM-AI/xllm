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

#include <glog/logging.h>

#include <cstdint>
#include <string_view>

namespace xllm {

// These values cross the Rust tokenizer ABI. AUTO is resolved at load time.
enum class FastTokenizerBackend : int32_t { HF = 0, FASTOKENS = 1, AUTO = 2 };

inline const char* fast_tokenizer_backend_name(FastTokenizerBackend backend) {
  if (backend == FastTokenizerBackend::HF) {
    return "hf";
  }
  if (backend == FastTokenizerBackend::FASTOKENS) {
    return "fastokens";
  }
  return "auto";
}

inline FastTokenizerBackend parse_fast_tokenizer_backend(
    std::string_view name) {
  if (name == "auto") {
    return FastTokenizerBackend::AUTO;
  }
  if (name == "hf") {
    return FastTokenizerBackend::HF;
  }
  CHECK(name == "fastokens") << "Invalid fast_tokenizer_backend: " << name
                             << ". Expected auto, hf or fastokens.";
  return FastTokenizerBackend::FASTOKENS;
}

}  // namespace xllm
