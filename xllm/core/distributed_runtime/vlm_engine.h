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

#include <memory>
#include <mutex>
#include <vector>

#include "core/distributed_runtime/decoder_engine.h"

namespace xllm {

class VLMEngine final : public DecoderEngine {
 public:
  explicit VLMEngine(const runtime::Options& options);

  ForwardOutput step(BatchGroup& batch) override;
  std::vector<RawForwardOutput> collect_step_outputs(
      const BatchGroup& batch) override;
  bool start_profile() override;
  bool stop_profile() override;

 private:
  bool init_model(MasterStatus master_status,
                  const ModelInitCallback& prepare_model) override;
  bool allocate_kv_cache(
      const KVCachePlan& plan,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) override;
  void attach_embedding_output_metadata(const std::vector<Sequence*>& sequences,
                                        RawForwardOutput& output) const;
  bool profile_workers(bool is_start);
  std::mutex profile_mutex_;
};

}  // namespace xllm
