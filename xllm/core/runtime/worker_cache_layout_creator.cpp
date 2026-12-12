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

#include "core/runtime/worker_cache_layout_creator.h"

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_impl.h"

namespace xllm {

void pad_kv_cache_for_flashinfer(const runtime::Options& options,
                                 ModelCacheLayout& layout) {
  if (Platform::is_cuda() &&
      ModelConfig::is_python_model_impl(options.model_impl())) {
    layout.pad_full_kv_heads_for_flashinfer();
  }
}

void WorkerImpl::initialize_cache_layout(const KVCacheShape& cache_shape,
                                         bool bind_model_shape) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  CHECK(kv_caches_.empty()) << "KV caches are already initialized.";

  CacheLayoutOptions layout_options;
  layout_options.dtype = dtype_;
  layout_options.kv_cache_dtype = options_.kv_cache_dtype();
  layout_options.indexer_cache_dtype = options_.indexer_cache_dtype();
  layout_options.block_size = options_.block_size();
  layout_options.kv_split_size = parallel_args_.kv_split_size_effective();
  layout_options.world_size = parallel_args_.world_size() /
                              parallel_args_.dp_size() /
                              parallel_args_.cp_size();
  layout_options.kpool_layout = cache_shape.kpool_layout();
  layout_options.num_speculative_tokens = options_.num_speculative_tokens();
  layout_options.is_draft_engine = options_.is_draft_engine();
  layout_options.instance_role = options_.instance_role();
  layout_options.enable_prefix_cache =
      KVCacheConfig::get_instance().enable_prefix_cache();
  if (!bind_model_shape) {
    layout_options.linear_ssm_checkpoint_stride =
        cache_shape.linear_ssm_checkpoint_stride();
    if (cache_shape.has_conv_cache_shape()) {
#if defined(USE_MUSA)
      layout_options.linear_conv_state_len = cache_shape.conv_cache_shape()[2];
#else
      layout_options.linear_conv_state_len = cache_shape.conv_cache_shape()[1];
#endif
    }
  }
  if (cache_shape.has_kpool_tail_shape()) {
    layout_options.kpool_tail_len = cache_shape.kpool_tail_shape()[2];
  }
  cache_layout_.emplace(
      ModelCacheLayout::for_storage(context_.get_model_args(), layout_options));
  pad_kv_cache_for_flashinfer(options_, *cache_layout_);
}

}  // namespace xllm
