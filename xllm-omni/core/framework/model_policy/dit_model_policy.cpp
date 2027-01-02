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

#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"

#include <absl/strings/str_join.h>
#include <glog/logging.h>

#include <algorithm>
#include <functional>
#include <vector>

#include "xllm-omni/core/framework/config/cache_dit_options.h"
#include "xllm-omni/core/framework/config/dit_kernel_config.h"
#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/core/framework/config/dit_parallel_config.h"
#include "xllm-omni/core/framework/config/dit_vae_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_loader/dit_model_loader.h"
#include "xllm-omni/core/framework/model_policy/registry.h"
#include "xllm/core/common/options.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/framework/config/load_config.h"
#include "xllm/core/framework/config/model_config.h"
#include "xllm/core/platform/platform.h"

namespace xllm_omni {
namespace {

const policies::Registry& policy_table() {
  static const auto table = [] {
    policies::Registry registry;
    policies::register_flux(registry);
    policies::register_flux2(registry);
    policies::register_minimax_h3(registry);
    policies::register_minimax_h3_image(registry);
    policies::register_qwen_image_edit(registry);
    policies::register_wan_i2v(registry);
    return registry;
  }();
  return table;
}

const DiTModelPolicy* find_policy(const std::string& model_type) {
  const auto& table = policy_table();
  const auto it = table.find(model_type);
  return it == table.end() ? nullptr : it->second;
}

// Only build the diagnostic on rejection. Feature support may still depend
// on the checkpoint components and worker topology.
std::string supported_pipelines(
    const std::function<bool(const DiTModelPolicy&)>& supports = {}) {
  std::vector<std::string> names;
  names.reserve(policy_table().size());
  for (const auto& [name, policy] : policy_table()) {
    if (!supports || supports(*policy)) {
      names.emplace_back(name);
    }
  }
  std::sort(names.begin(), names.end());
  return absl::StrJoin(names, ", ");
}

DiTPipelineOptions::ComponentQuantization component_quantization(
    const DiTModelLoader& loader) {
  DiTPipelineOptions::ComponentQuantization components;
  for (const char* name : {"transformer", "transformer_ref"}) {
    if (!loader.has_component(name)) {
      continue;
    }
    const xllm::QuantArgs& args = loader.get_quant_args(name);
    if (!args.quant_method().empty() || !args.quant_descs().empty()) {
      components.emplace(name, &args);
    }
  }
  return components;
}

}  // namespace

void DiTModelPolicy::validate_pipeline_options(const DiTModelPolicy* policy,
                                               bool python_npu) {
  const auto& model_config = DiTModelConfig::get_instance();
  const auto supports = [policy](PipelineOption option) {
    return policy != nullptr && policy->supports_option(option);
  };
  const std::string& dtype =
      DiTVaeConfig::get_instance().dit_vae_decode_dtype();
  if (dtype == "bf16") {
    CHECK(supports(PipelineOption::VAE_DECODE_BF16))
        << "dit_vae_decode_dtype=bf16 requires Python Wan I2V";
  } else if (dtype == "fp16") {
    CHECK(python_npu && supports(PipelineOption::VAE_DECODE_FP16))
        << "dit_vae_decode_dtype=fp16 requires Python MiniMax-H3 on Ascend NPU";
  }
  if (model_config.w8a8_dynamic_enabled()) {
    const auto supports_w8a8 = [](const DiTModelPolicy& candidate) {
      return candidate.supports_option(PipelineOption::W8A8_DYNAMIC);
    };
    CHECK(python_npu && policy != nullptr && supports_w8a8(*policy))
        << "dit_online_quantization=w8a8_dynamic requires a Python pipeline "
           "that implements it on Ascend NPU: "
        << supported_pipelines(supports_w8a8);
  }
  if (model_config.minimax_h3_config.enable_rainfusion()) {
    CHECK(python_npu && supports(PipelineOption::RAINFUSION))
        << "RainFusion requires Python MiniMax-H3 on Ascend NPU";
  }
  if (CacheDiTOptions::get_instance().enable_cache_dit()) {
    const auto supports_cache_dit = [](const DiTModelPolicy& candidate) {
      return candidate.cache_dit_mode() != CacheDiTMode::DISABLED;
    };
    CHECK(policy != nullptr && supports_cache_dit(*policy))
        << "Cache-DiT requires a Python pipeline that implements it: "
        << supported_pipelines(supports_cache_dit);
  }
  if (model_config.minimax_h3_config.vae_decoder_partition()) {
    CHECK(supports(PipelineOption::VAE_DECODER_PARTITION))
        << "dit_minimax_h3_vae_decoder_partition requires Python MiniMax-H3";
  }
}

xllm::ProcessGroup* DiTModelPolicy::async_exchange_group(
    xllm::ProcessGroup* sp) {
  if (sp != nullptr && sp->world_size() > 1 &&
      DiTParallelConfig::get_instance().dit_sp_communication_overlap()) {
    return sp;
  }
  return nullptr;
}

// Every Python DiT pipeline runs one request at a time without graph capture.
void DiTModelPolicy::require_eager_single_request(const char* pipeline) {
  CHECK(!xllm::ExecutionConfig::get_instance().enable_graph() &&
        !xllm::LoadConfig::get_instance().enable_rolling_load())
      << pipeline << " requires eager execution without rolling load";
  CHECK_EQ(DiTModelConfig::get_instance().max_requests_per_batch(), 1);
}

DiTPipelineOptions DiTModelPolicy::resolve(const DiTModelContext& context) {
  const bool python_impl =
      xllm::ModelConfig::is_python_model_impl(context.model_impl);
  const DiTModelPolicy* policy =
      python_impl ? find_policy(context.model_type) : nullptr;
  const bool python_npu =
      python_impl && xllm::Platform::is_npu() &&
      context.tensor_options.device().type() == xllm::Platform::type_torch();
  validate_pipeline_options(policy, python_npu);
  CHECK(policy != nullptr && python_npu)
      << "Unsupported DiT pipeline " << context.model_type
      << " for model_impl=" << context.model_impl << " on "
      << context.tensor_options.device();
  DiTPipelineOptions options;
  policy->configure_pipeline(context, options);
  options.kwargs["laser_attention_enabled"] =
      DiTKernelConfig::get_instance().dit_laser_attention_enabled();
  options.cache_dit = policy->cache_dit_mode();
  if (policy->supports_option(PipelineOption::W8A8_DYNAMIC)) {
    options.kwargs["w8a8_enabled"] =
        DiTModelConfig::get_instance().w8a8_dynamic_enabled();
    options.component_quantization = component_quantization(context.loader);
  }
  return options;
}

std::string DiTModelPolicy::resolve_model_type(
    const std::string& checkpoint_model_type,
    const std::string& model_id) {
  return find_policy(checkpoint_model_type) != nullptr ? checkpoint_model_type
                                                       : model_id;
}

xllm::Status DiTModelPolicy::validate_checkpoint(
    const std::filesystem::path& root,
    const std::string& model_id) {
  const auto index = read_dit_model_index(root);
  if (!index.hasValue()) {
    return index.error();
  }
  if (find_policy(resolve_model_type(index->model_type, model_id))) {
    return {};
  }
  return {xllm::StatusCode::INVALID_ARGUMENT,
          "Unsupported diffusion pipeline '" + index->model_type + "' in " +
              root.string() +
              ". Registered pipelines: " + supported_pipelines()};
}

DiTRequestPolicy DiTModelPolicy::resolve_request(const xllm::Options& options) {
  const DiTModelPolicy* policy = nullptr;
  if (xllm::ModelConfig::is_python_model_impl(options.model_impl())) {
    const auto index = read_dit_model_index(options.model_path());
    CHECK(index.hasValue()) << index.error().message();
    policy =
        find_policy(resolve_model_type(index->model_type, options.model_id()));
  }
  validate_pipeline_options(policy, xllm::Platform::is_npu());
  return policy ? policy->make_request_policy(options) : DiTRequestPolicy{};
}

}  // namespace xllm_omni
