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

#include <memory>

#include "common/types.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "framework/model/model_args.h"
#include "framework/tokenizer/tokenizer.h"
#include "runtime/options.h"

namespace xllm {

class Engine {
 public:
  virtual ~Engine() = default;

  const Tokenizer* tokenizer() const { return tokenizer_.get(); }
  KVCacheManager* kv_cache_manager() const { return kv_cache_manager_.get(); }
  const ModelArgs& model_args() const { return args_; }

 protected:
  ModelArgs args_;
  std::unique_ptr<KVCacheManager> kv_cache_manager_;
  std::unique_ptr<Tokenizer> tokenizer_;
};

}  // namespace xllm
