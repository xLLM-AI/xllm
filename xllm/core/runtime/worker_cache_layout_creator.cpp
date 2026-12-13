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
#include "core/framework/parallel_state/parallel_args.h"
#include "core/kv_cache/layout/kpool_cache_policy.h"
#include "core/kv_cache/layout/kv_cache_layout_policy.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/runtime/options.h"

namespace xllm {

std::shared_ptr<const ModelCacheLayout> try_create_worker_cache_layout(
    const ModelArgs& model_args,
    const runtime::Options& options,
    const ParallelArgs& parallel_args,
    const KVCacheShape& cache_shape,
    torch::ScalarType dtype,
    std::optional<bool> use_npu_nz_layout) {
  if (validate_kpool_layout(model_args,
                            cache_shape.kpool_layout(),
                            options.block_size(),
                            dtype,
                            options.indexer_cache_dtype() == "int8")) {
    return nullptr;
  }
  CacheLayoutOptions layout_options;
  layout_options.pad_flashinfer_heads_ =
      use_flashinfer_head_padding(options.model_impl());
  layout_options.dtype = dtype;
  layout_options.cache_namespace = options.cache_namespace();
  layout_options.layerwise_split_size = parallel_args.layerwise_split_size();
  layout_options.kv_cache_dtype = options.kv_cache_dtype();
  layout_options.indexer_cache_dtype = options.indexer_cache_dtype();
  layout_options.block_size = options.block_size();
  layout_options.kv_split_size = parallel_args.kv_split_size_effective();
  layout_options.world_size = parallel_args.world_size() /
                              parallel_args.dp_size() / parallel_args.cp_size();
  layout_options.kpool_layout = cache_shape.kpool_layout();
  // Bind the selected checkpoint stride and shared KPool tail. The model
  // derives Conv width and length independently for versioned requests.
  layout_options.linear_ssm_checkpoint_stride =
      cache_shape.linear_ssm_checkpoint_stride();
  if (!use_npu_nz_layout.has_value() && cache_shape.has_conv_cache_shape()) {
#if defined(USE_MUSA)
    layout_options.linear_conv_state_len = cache_shape.conv_cache_shape()[2];
#else
    layout_options.linear_conv_state_len = cache_shape.conv_cache_shape()[1];
#endif
  }
  if (cache_shape.has_kpool_tail_shape()) {
    layout_options.kpool_tail_len = cache_shape.kpool_tail_shape()[2];
  }
  if (use_npu_nz_layout.has_value()) {
    layout_options.use_npu_nz_layout = *use_npu_nz_layout;
    return std::make_shared<ModelCacheLayout>(model_args, layout_options);
  }
  layout_options.use_npu_nz_layout = use_npu_nz_kv_cache_layout(
      model_args.model_type(), options.enable_prefix_cache());
  // Legacy shapes omit partition IDs. Virtual Conv/SSM still need the
  // same recurrent binding as a negotiated allocation.
  if (cache_shape.has_conv_cache_shape() &&
      KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    return std::make_shared<ModelCacheLayout>(model_args, layout_options);
  }
  return std::make_shared<ModelCacheLayout>(
      ModelCacheLayout::for_storage(model_args, layout_options));
}

}  // namespace xllm
