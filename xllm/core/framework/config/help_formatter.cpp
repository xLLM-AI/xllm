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

#include "core/framework/config/help_formatter.h"

#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/option_category.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"

namespace xllm {

const std::vector<OptionCategory>& HelpFormatter::option_categories() {
  static const std::vector<OptionCategory> kOptionCategories = {
      {"CONFIG OPTIONS",
       {"config_json_file",
        "enable_dump_config_json",
        "dump_config_json_file"}},
      ServiceConfig::option_category(),
      ModelConfig::option_category(),
      LoadConfig::option_category(),
      KVCacheConfig::option_category(),
      KVCacheStoreConfig::option_category(),
      SchedulerConfig::option_category(),
      ParallelConfig::option_category(),
      EPLBConfig::option_category(),
      DistributedConfig::option_category(),
      DisaggPDConfig::option_category(),
      {"SPECULATIVE OPTIONS",
       {"draft_model",
        "num_speculative_tokens",
        "speculative_algorithm",
        "speculative_suffix_cache_max_depth",
        "speculative_suffix_max_cached_requests",
        "enable_probabilistic_draft",
        "enable_mtp_draft_body_tp1"}},
      ProfileConfig::option_category(),
      ExecutionConfig::option_category(),
      KernelConfig::option_category(),
      MultimodalConfig::option_category(),
      DiTConfig::option_category(),
  };
  return kOptionCategories;
}

}  // namespace xllm
