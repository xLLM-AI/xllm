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
#include <filesystem>
#include <string>

#include "xllm-omni/core/framework/model_policy/dit_request_policy.h"
#include "xllm/core/common/types.h"

namespace xllm {
class Options;
}

namespace xllm_omni {

struct DiTModelContext;

enum class CacheDiTMode : int8_t { UNSUPPORTED, ON_DEMAND, PRELOAD };

class DiTModelCapabilities final {
 public:
  bool supports_cache_dit() const {
    return cache_dit != CacheDiTMode::UNSUPPORTED;
  }

  CacheDiTMode cache_dit = CacheDiTMode::UNSUPPORTED;
  bool online_quantization = false;
  bool sparse_attention = false;
  bool sp_communication_overlap = false;
  bool dual_transformer = false;
  bool minimax_h3 = false;
  bool minimax_h3_image = false;
  bool image_vae_options = false;
  bool wan_vae = false;
};

class DiTModelPolicy {
 public:
  virtual ~DiTModelPolicy() = default;

  static xllm::Status validate_checkpoint(const std::filesystem::path& root,
                                          const std::string& model_id);
  static std::string resolve_model_type(
      const std::string& checkpoint_model_type,
      const std::string& model_id);
  static DiTRequestPolicy resolve_request(const xllm::Options& options);
  static const DiTModelCapabilities& resolve(const DiTModelContext& context);

  const DiTModelCapabilities& capabilities() const { return capabilities_; }

 protected:
  explicit DiTModelPolicy(DiTModelCapabilities capabilities = {})
      : capabilities_(capabilities) {}
  static void require_eager_single_request(const char* pipeline);

 private:
  virtual void validate_model(const DiTModelContext& context) const = 0;
  virtual DiTRequestPolicy make_request_policy(
      const xllm::Options& options) const = 0;

  const DiTModelCapabilities capabilities_;
};

}  // namespace xllm_omni
