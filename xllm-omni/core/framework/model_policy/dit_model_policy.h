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
class QuantArgs;
}  // namespace xllm

namespace xllm_omni {

class DiTModelConfig;
struct DiTModelContext;

enum class CacheDiTMode : int8_t { DISABLED, ON_DEMAND, PRELOAD };

// Per-worker arguments for the Python pipeline. Process groups are borrowed
// from the worker. An engaged null group binds the single-rank implementation.
struct DiTPipelineOptions {
  using Dictionary =
      std::unordered_map<std::string,
                         std::variant<std::string, double, int64_t>>;
  using Value =
      std::variant<bool, int32_t, int64_t, uint64_t, std::string, Dictionary>;
  using ComponentQuantization =
      std::unordered_map<std::string, const xllm::QuantArgs*>;

  std::unordered_map<std::string, Value> kwargs;
  // Metadata is consumed before the loader releases the component weights.
  std::optional<ComponentQuantization> component_quantization;
  CacheDiTMode cache_dit = CacheDiTMode::DISABLED;
  xllm::ProcessGroup* sp_exchange_async = nullptr;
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

  static xllm::Status initialize_config(const std::filesystem::path& root,
                                        const std::string& model_id);
  static std::string resolve_model_type(
      const std::string& checkpoint_model_type,
      const std::string& model_id);
  static DiTRequestPolicy resolve_request(const xllm::Options& options);
  static DiTPipelineOptions resolve(const DiTModelContext& context);

 protected:
  enum class PipelineOption : int8_t {
    W8A8_DYNAMIC,
    VAE_DECODE_BF16,
    VAE_DECODE_FP16,
    RAINFUSION,
    VAE_DECODER_PARTITION,
  };

  static xllm::ProcessGroup* async_exchange_group(xllm::ProcessGroup* sp);
  static void require_eager_single_request(const char* pipeline);

 private:
  static void validate_pipeline_options(const DiTModelPolicy* policy,
                                        bool python_npu);
  virtual DiTModelConfig* model_config() const { return nullptr; }
  virtual CacheDiTMode cache_dit_mode() const { return CacheDiTMode::DISABLED; }
  virtual bool supports_option(PipelineOption /*option*/) const {
    return false;
  }
  virtual void configure_pipeline(const DiTModelContext& context,
                                  DiTPipelineOptions& options) const = 0;
  virtual DiTRequestPolicy make_request_policy(
      const xllm::Options& options) const = 0;
};

}  // namespace xllm_omni
