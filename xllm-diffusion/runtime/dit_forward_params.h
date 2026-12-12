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

#include <iostream>
#include <string>
#include <vector>

#include "xllm-diffusion/model/dit_model_output.h"
#include "xllm-diffusion/model/dit_model_params.h"

namespace xllm {

namespace proto {
class DiTForwardInput;
class PackedForwardInput;
}  // namespace proto

// Execution input transported to DiT workers.
class DiTForwardInput final {
 public:
  bool to_packed_proto(proto::PackedForwardInput* packed_forward_input) const;
  bool from_packed_proto(const proto::PackedForwardInput& packed_forward_input);
  bool to_proto(proto::DiTForwardInput* proto_input) const;
  bool from_proto(const proto::DiTForwardInput& proto_input);

  void debug_print(std::ostream& os = std::cout) const {
    os << "=== DiTForwardInput Debug Info ===" << std::endl;

    os << "batch_size: " << model_params.batch_size << '\n';
    const auto print_prompts = [&os](const char* name,
                                     const std::vector<std::string>& prompts) {
      os << name << ": [";
      for (size_t i = 0; i < prompts.size(); ++i) {
        if (i != 0) {
          os << ", ";
        }
        os << '"' << prompts[i] << '"';
      }
      os << "]\n";
    };
    print_prompts("prompts", model_params.prompts);
    print_prompts("prompts_2", model_params.prompts_2);
    print_prompts("negative_prompts", model_params.negative_prompts);
    print_prompts("negative_prompts_2", model_params.negative_prompts_2);

    os << "\n--- Tensor Shapes ---\n";
    const auto print_sources = [&os](const char* name, const auto& sources) {
      os << name << ": [";
      for (size_t i = 0; i < sources.size(); ++i) {
        if (i != 0) {
          os << ", ";
        }
        os << sources[i].name << ":" << sources[i].tensor.sizes();
      }
      os << "]\n";
    };
    print_sources("media_sources", model_params.media_sources.entries());
    print_sources("tensor_sources", model_params.tensor_sources.entries());

    const auto& params = model_params.generation_params;
    os << "\n--- Generation Parameters ---" << std::endl;
    os << "width: " << params.width << std::endl;
    os << "height: " << params.height << std::endl;
    os << "num_inference_steps: " << params.num_inference_steps << std::endl;
    os << "true_cfg_scale: " << params.true_cfg_scale << std::endl;
    os << "guidance_scale: " << params.guidance_scale << std::endl;
    os << "num_images_per_prompt: " << params.num_images_per_prompt
       << std::endl;
    os << "seed: " << params.seed << std::endl;
    os << "max_sequence_length: " << params.max_sequence_length << std::endl;
    os << "strength: " << params.strength << std::endl;

    os << "===============================" << std::endl;
  }

  DiTForwardInput to(const torch::Device& device,
                     torch::ScalarType dtype = torch::kBFloat16) const {
    DiTForwardInput input;
    input.model_params = model_params.to(device, dtype);
    return input;
  }

  DiTModelParams model_params;
};

}  // namespace xllm
