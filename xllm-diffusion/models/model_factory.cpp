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

#include <glog/logging.h>

#include <memory>
#include <string>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/platform/platform.h"
#include "xllm-diffusion/config/dit_config.h"
#include "xllm-diffusion/models/dit_model_registry.h"
#include "xllm-diffusion/models/models.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/py_dit_model.h"

namespace xllm {

std::unique_ptr<DiTModel> create_dit_model(const DiTModelContext& context) {
  const auto& config = DiTConfig::get_instance();
  const auto& parallel = context.get_parallel_args();
  const bool python_impl =
      ModelConfig::is_python_model_impl(context.model_impl());
  const bool minimax_h3 = context.model_type() == "MiniMaxH3ModularPipeline";
  const bool wan_i2v = context.model_type() == "WanImageToVideoPipeline";
  const bool python_npu =
      python_impl && Platform::is_npu() &&
      context.get_tensor_options().device().type() == Platform::type_torch();
  const std::string& task_type = config.dit_h3_task_type();
  const bool a3_ref2va = python_npu && minimax_h3 && task_type == "ref2va" &&
                         Platform::is_ascend_a3();
  if (config.dit_minimax_h3_rainfusion_enabled() ||
      config.dit_minimax_h3_vae_decoder_partition()) {
    CHECK(a3_ref2va && parallel.world_size() == 16)
        << "dit_minimax_h3_rainfusion_enabled and "
           "dit_minimax_h3_vae_decoder_partition require Python MiniMax-H3 "
           "Ref2VA on 16 Ascend A3 ranks with TP2, SP8 and VAE16";
  }
  if (config.enable_cache_dit()) {
    CHECK(python_impl && (minimax_h3 || wan_i2v))
        << "Cache-DiT supports Python MiniMax-H3 T2VA/Ref2VA and Wan2.1 I2V";
  }
  if (python_impl) {
    if (wan_i2v && python_npu) {
      CHECK(!config.dit_sparse_attention_enabled() &&
            !ExecutionConfig::get_instance().enable_graph() &&
            !LoadConfig::get_instance().enable_rolling_load())
          << "Python Wan2.1 I2V requires dense eager execution";
      CHECK(parallel.cfg_size() == 1 && parallel.dp_size() == 1 &&
            parallel.vae_size() == 1 && parallel.text_encoder_tp_size() == 1)
          << "Python Wan2.1 I2V supports TP/SP with CFG1, DP1, VAE1 and text "
             "encoder TP1";
      CHECK_EQ(config.max_requests_per_batch(), 1);
      CHECK(context.get_quant_args("transformer").quant_method().empty())
          << "Python Wan2.1 I2V requires dense floating point weights";
      return std::make_unique<PyDiTModel>(context);
    }
    if (minimax_h3 && python_npu) {
      CHECK(task_type != "ref2va" || !config.dit_laser_attention_enabled())
          << "Python MiniMax-H3 Ref2VA requires "
             "dit_laser_attention_enabled=false";
      CHECK(!config.dit_sparse_attention_enabled() &&
            !ExecutionConfig::get_instance().enable_graph() &&
            !LoadConfig::get_instance().enable_rolling_load())
          << "Python MiniMax-H3 requires dense eager execution";
      const int32_t world_size = parallel.world_size();
      const bool fl2va =
          task_type == "fl2va" && (world_size == 4 || world_size == 8);
      const bool ref2va =
          a3_ref2va &&
          (world_size == 4 || world_size == 8 || world_size == 16) &&
          parallel.tp_size() == 2 && parallel.sp_size() == world_size / 2;
      CHECK((fl2va || ref2va) && parallel.vae_size() == world_size &&
            parallel.cfg_size() == 1 && parallel.dp_size() == 1 &&
            (parallel.tp_size() == 1 || parallel.dit_tp_group_ != nullptr) &&
            (parallel.sp_size() == 1 || parallel.dit_sp_group_ != nullptr) &&
            parallel.dit_vae_group_ != nullptr)
          << "Python MiniMax-H3 requires FL2VA on 4 or 8 ranks or TP2 Ref2VA "
             "on 4, 8 or 16 A3 ranks, with TP*SP=world, VAE=world, CFG1 and "
             "DP1";
      CHECK_EQ(config.max_requests_per_batch(), 1);
      const char* transformer_component =
          task_type == "ref2va" ? "transformer_ref" : "transformer";
      CHECK(
          context.get_quant_args(transformer_component).quant_method().empty())
          << "Python MiniMax-H3 requires dense floating point weights";
      return std::make_unique<PyDiTModel>(context);
    }
    LOG(ERROR) << "Python DiT is unavailable for " << context.model_type()
               << " on " << context.get_tensor_options().device();
    return nullptr;
  }
  auto factory = DiTModelRegistry::get_model_factory(context.model_type());
  if (factory) {
    return factory(context);
  }
  LOG(INFO) << "DiT Model type: " << context.model_type();
  LOG(ERROR) << "Unsupported model type: " << context.model_type();

  return nullptr;
}

}  // namespace xllm
