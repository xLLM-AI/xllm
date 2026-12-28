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

#include <memory>
#include <string>

#include "xllm-omni/core/framework/parallel_state/dit_parallel_args.h"
#include "xllm-omni/core/runtime/dit_forward_params.h"
#include "xllm/core/platform/device.h"

namespace brpc {
class Channel;
}

namespace xllm_omni {

class PyDiTModel;

class DiTWorker final {
 public:
  DiTWorker(const torch::Device& device,
            DiTParallelArgs parallel,
            const std::string& master_addr);
  ~DiTWorker();

  void init_model(const std::string& model_path,
                  const std::string& model_id,
                  const std::string& model_impl,
                  int32_t random_seed);
  DiTForwardOutput step(const DiTForwardInput& input);

 private:
  xllm::Device device_;
  DiTParallelArgs parallel_args_;
  std::string master_addr_;
  std::unique_ptr<brpc::Channel> checkpoint_channel_;
  std::unique_ptr<PyDiTModel> model_;
};

}  // namespace xllm_omni
