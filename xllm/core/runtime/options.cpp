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

#include "core/runtime/options.h"

#include <glog/logging.h>

#include <limits>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/parallel_state/parallel_args.h"
#if defined(USE_NPU)
#include "core/framework/config/kernel_config.h"
#include "core/util/env_var.h"
#endif

namespace xllm::runtime {

Options Options::for_draft() const {
  Options draft = *this;
  draft.model_path(draft_model_path().value())
      .multimodal(/*value=*/false)
      .enable_schedule_overlap(/*value=*/false)
      .cache_namespace(CacheNamespace::SPEC_DRAFT);
  return draft;
}

CacheNamespace Options::cache_namespace() const {
  return is_draft_engine() ? CacheNamespace::SPEC_DRAFT : CacheNamespace::MAIN;
}

Options& Options::cache_namespace(CacheNamespace cache_namespace) {
  return is_draft_engine(cache_namespace == CacheNamespace::SPEC_DRAFT);
}

int64_t Options::encoder_cache_size_bytes(const ModelArgs& args) const {
  return args.supports_multimodal() && cache_namespace() == CacheNamespace::MAIN
             ? max_encoder_cache_size() * 1024 * 1024
             : 0;
}

bool Options::uses_single_rank_draft() const {
  return is_draft_engine() && enable_mtp_draft_body_tp1() &&
         (SpeculativeConfig::is_mtp_algorithm(speculative_algorithm()) ||
          SpeculativeConfig::is_eagle3_algorithm(speculative_algorithm()));
}

void Options::validate_shared_python_kv_cache(const ModelArgs& args) const {
  const auto& model_type = args.model_type();
  const bool is_draft = is_draft_engine();
  const bool mtp_draft = is_draft && is_qwen3_5_mtp_model_type(model_type);
  const bool qwen_target = is_qwen3_5_target_model_type(model_type);
  CHECK(model_type == "qwen3_next" || qwen_target || mtp_draft)
      << "Shared Python KV cache requires a supported Qwen hybrid target "
         "or full-attention MTP draft.";
  CHECK((num_speculative_tokens() <= 0 && !is_draft) ||
        (SpeculativeConfig::is_mtp_algorithm(speculative_algorithm()) &&
         (qwen_target || mtp_draft)))
      << "Shared Python KV cache supports Qwen3.5 MTP only.";
  CHECK(!is_draft || (mtp_draft && !has_linear_attention_layers(args)))
      << "Shared Python KV cache requires a full-attention-only MTP draft.";
}

void Options::validate_startup() const {
  SpeculativeConfig::validate_model_impl(
      num_speculative_tokens(), speculative_algorithm(), model_impl());
  CHECK_LT(num_speculative_tokens(), std::numeric_limits<int32_t>::max())
      << "num_speculative_tokens must leave room for the target token";
  CHECK(!enable_kvcache_store() || host_blocks_factor() > 1.0)
      << "KV cache Store requires Host cache blocks.";
#if defined(USE_NPU)
  if (enable_graph() && ModelConfig::is_python_model_impl(model_impl()) &&
      util::get_int_env(/*key=*/"TASK_QUEUE_ENABLE", /*defaultValue=*/1) == 2) {
    CHECK(util::get_int_env(/*key=*/"ASCEND_LAUNCH_BLOCKING",
                            /*defaultValue=*/0) != 0 ||
          util::get_int_env(/*key=*/"ASCEND_RT_LAUNCH_BLOCKING",
                            /*defaultValue=*/0) != 0)
        << "Python ACL Graph does not support task queue mode 2. "
           "Set TASK_QUEUE_ENABLE=1.";
  }
#endif
}

void Options::validate(std::string_view model_type) const {
  SpeculativeConfig::validate_model_impl(
      num_speculative_tokens(), speculative_algorithm(), model_impl());
  if (model_type == kDeepseekV41DSparkModelType) {
    CHECK(ModelConfig::is_python_model_impl(model_impl()))
        << "DeepSeek-V4.1 DSpark requires the Python model implementation.";
  }
  if (model_type == "glm_loop" && num_speculative_tokens() > 0) {
    CHECK(SpeculativeConfig::is_mtp_algorithm(speculative_algorithm()) &&
          (num_speculative_tokens() == 1 || num_speculative_tokens() == 3))
        << "GLM-5.x Loop supports only MTP1 or MTP3";
  }
  CHECK(!ModelConfig::is_python_model_impl(model_impl()) ||
        !enable_attn_dp_weight_sharding() || is_glm5_2_family(model_type))
      << "--enable_attn_dp_weight_sharding only supports Python GLM MLA models";
}

void Options::validate(std::string_view model_type,
                       const ParallelArgs& parallel_args) const {
  if (!ModelConfig::is_python_model_impl(model_impl())) {
    return;
  }
  const int32_t layerwise_split_size = parallel_args.layerwise_split_size();
  ExecutionConfig::validate_python_graph_model(
      model_type, layerwise_split_size, enable_graph(), enable_torch_compile());
  ExecutionConfig::validate_python_graph_dp(parallel_args.dp_size(),
                                            enable_torch_compile());
  if (layerwise_split_size > 1) {
    CHECK_EQ(parallel_args.tp_size() % layerwise_split_size, 0)
        << "layerwise_split_size must divide Python attention TP size";
  }
#if defined(USE_NPU)
  if (KernelConfig::get_instance().enable_mega_moe() &&
      is_qwen3_5_moe_family(model_type)) {
    CHECK_GT(parallel_args.tp_size(), 1)
        << "Qwen3.5 MegaMoE requires attention TP > 1.";
    CHECK_GT(parallel_args.dp_size(), 1) << "Qwen3.5 MegaMoE requires DP > 1.";
    CHECK_EQ(parallel_args.cp_size(), 1) << "Qwen3.5 MegaMoE requires CP == 1.";
    CHECK_EQ(parallel_args.ep_size(), parallel_args.world_size())
        << "Qwen3.5 MegaMoE requires EP == world size.";
    CHECK_GT(max_tokens_per_batch(), 0);
    CHECK_GT(max_seqs_per_batch(), 0);
  }
#endif

  if (!is_draft_engine()) {
    return;
  }
  validate(model_type);

#if defined(USE_NPU)
  if (parallel_args.cp_size() > 1) {
    CHECK(is_npu_python_cp_model_type(model_type) ||
          ((model_type == "glm_moe_dsa_mtp" || model_type == "glm_loop_mtp") &&
           SpeculativeConfig::is_mtp_algorithm(speculative_algorithm())))
        << "Python model-side CP does not support draft model_type="
        << model_type;
    CHECK(model_type != "deepseek_v4" ||
          parallel_args.kv_split_size_effective() == 1)
        << "Python DeepSeek-V4 CP requires replicated KV caches; use "
           "kv_split_size=1";
  }
#endif
}

}  // namespace xllm::runtime
