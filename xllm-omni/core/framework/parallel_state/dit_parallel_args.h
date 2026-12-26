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

#include <cstdint>
#include <memory>
#include <string>

#include "xllm/core/framework/parallel_state/process_group.h"

namespace xllm_omni {

struct DiTParallelSizes {
  int32_t dp = 1;
  int32_t tp = 1;
  int32_t sp = 1;
  int32_t cfg = 1;
  int32_t vae = 1;
  int32_t text_encoder_tp = 1;
};

// Each worker owns the process groups used by its pipeline.
class DiTParallelArgs final {
 public:
  int32_t rank = 0;
  int32_t world_size = 1;
  DiTParallelSizes sizes;
  std::unique_ptr<xllm::ProcessGroup> world;
  std::unique_ptr<xllm::ProcessGroup> tp;
  std::unique_ptr<xllm::ProcessGroup> sp;
  std::unique_ptr<xllm::ProcessGroup> cfg;
  std::unique_ptr<xllm::ProcessGroup> dp;
  std::unique_ptr<xllm::ProcessGroup> vae;
  std::unique_ptr<xllm::ProcessGroup> text_encoder_tp;

  void create_process_groups(const std::string& master_addr,
                             const torch::Device& device);
};

}  // namespace xllm_omni
