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
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>

#include "xllm-omni/core/framework/model_policy/dit_request_policy.h"
#include "xllm/core/common/types.h"

namespace xllm {
class Options;
class ProcessGroup;
}  // namespace xllm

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
};

// Per-worker arguments for the Python pipeline. Process groups are borrowed
// from the worker. An engaged null group binds the single-rank implementation.
struct DiTPipelineOptions {
  using Value = std::variant<bool, int32_t, int64_t, uint64_t, std::string>;

  DiTModelCapabilities capabilities;
  std::unordered_map<std::string, Value> kwargs;
  std::optional<xllm::ProcessGroup*> encoder_tp;
  xllm::ProcessGroup* encoder_broadcast = nullptr;
  std::optional<xllm::ProcessGroup*> tp_broadcast;
  xllm::ProcessGroup* tp_comm_name = nullptr;
  xllm::ProcessGroup* tp_collectives = nullptr;
  xllm::ProcessGroup* vae_barrier = nullptr;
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
  static DiTPipelineOptions resolve(const DiTModelContext& context);

  const DiTModelCapabilities& capabilities() const { return capabilities_; }

 protected:
  enum class PipelineOption : int8_t {
    VAE_DECODE_BF16,
    VAE_DECODE_FP16,
    RAINFUSION,
    VAE_DECODER_PARTITION,
  };

  explicit DiTModelPolicy(DiTModelCapabilities capabilities = {})
      : capabilities_(capabilities) {}
  static void require_eager_single_request(const char* pipeline);

 private:
  static void validate_pipeline_options(const DiTModelPolicy* policy,
                                        bool python_npu);
  virtual bool supports_option(PipelineOption /*option*/) const {
    return false;
  }
  virtual void configure_pipeline(const DiTModelContext& context,
                                  DiTPipelineOptions& options) const = 0;
  virtual DiTRequestPolicy make_request_policy(
      const xllm::Options& options) const = 0;

  const DiTModelCapabilities capabilities_;
};

}  // namespace xllm_omni
