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

#include "core/distributed_runtime/llm_engine.h"

namespace xllm {

class VLMEngine : public TokenEngine {
 public:
  explicit VLMEngine(const runtime::Options& options) : TokenEngine(options) {}

  ForwardOutput step(BatchGroup& batch);
  std::vector<RawForwardOutput> collect_step_outputs(const BatchGroup& batch);

 private:
  void attach_embedding_output_metadata(const Batch& batch,
                                        RawForwardOutput& output) const;
};

}  // namespace xllm
