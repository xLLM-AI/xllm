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

#include <functional>

namespace xllm {

class BatchGroup;

// The scheduler submits forward dependencies with their batch. Completed KV
// can be transferred and retired even on a tick with no forward.
class KVConnector {
 public:
  using CompletionCallback = std::function<void()>;
  virtual ~KVConnector() = default;
  virtual void submit_for_batch(BatchGroup& batches) = 0;
  virtual void submit_pending() = 0;
  virtual bool has_pending() const = 0;
  virtual void set_completion_callback(CompletionCallback callback) = 0;
  virtual void drain_completions() = 0;
};

}  // namespace xllm
