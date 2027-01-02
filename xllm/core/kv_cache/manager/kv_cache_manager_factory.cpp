/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/kv_cache/manager/kv_cache_manager_factory.h"

#include <glog/logging.h>

#include <utility>

#include "core/common/prefill_policy.h"
#include "core/kv_cache/layout/cache_partition_builder.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/storage/kv_cache_create_options.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "core/util/utils.h"

namespace xllm {

KVCacheManagerFactoryResult KVCacheManagerFactory::create(
    const KVCacheCapacity& kv_cache_capacity,
    KVCacheManagerOptions options,
    const PrefillPolicy& prefill_policy,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
    int32_t dp_size,
    std::optional<VmmKVCacheResources> vmm) {
  const int64_t physical_block_size = kv_cache_capacity.block_size();
  options.num_blocks(kv_cache_capacity.n_blocks())
      .block_size(physical_block_size * kv_cache_capacity.kv_split_size())
      .enable_vmm_kvcache(vmm.has_value())
      .enable_shared_kv_cache(kv_cache_capacity.shared_slot_bytes() > 0);
  const ModelCacheLayout& model_layout = *kv_cache_capacity.model_layout();
  KVCacheShape shape(kv_cache_capacity, model_layout);
  shape.set_shared_fabric_host_storage(options.share_fabric_host_storage());
  options.enable_linear_state(shape.has_conv_cache_shape() ||
                              shape.has_kpool_tail_shape());
  const std::string& model_id = options.model_id();
  std::optional<RecurrentCachePartition> recurrent_partition;
  if (options.enable_linear_state()) {
    const int64_t chunk_tokens = prefill_policy.chunk_tokens();
    CHECK(std::in_range<int32_t>(chunk_tokens));
    const auto slots = kv_cache_capacity.num_linear_state_blocks();
    CHECK(std::in_range<int32_t>(slots));
    const bool enable_state_prefix_cache =
        options.enable_prefix_cache() && !options.instance_is_decode();
    if (enable_state_prefix_cache) {
      CHECK(prefill_policy.enable_chunked_prefill())
          << "State prefix cache requires block-aligned chunked prefill";
      CHECK_EQ(chunk_tokens % physical_block_size, 0)
          << "max_tokens_per_chunk_for_prefill must be a multiple of "
             "block_size";
    }
    const auto stride = static_cast<int32_t>(chunk_tokens);
    options.linear_state_chunk_stride(stride).linear_state_num_slots(slots);
    recurrent_partition = build_recurrent_cache_partition(
        model_id, model_layout, stride, enable_state_prefix_cache);
  }
  const std::vector<int64_t>& key_cache_shape = shape.key_cache_shape();
  CHECK(!key_cache_shape.empty()) << "KV cache shape cannot be empty";
  CHECK(std::in_range<uint32_t>(key_cache_shape.front()));
  options.num_embedding_blocks(static_cast<uint32_t>(key_cache_shape.front()));

  if (options.enable_host_offload()) {
    CHECK(options.enable_prefix_cache() ||
          (options.instance_is_decode() && options.enable_kvcache_store() &&
           !shape.has_conv_cache_shape()))
        << "Host offload requires prefix caching for this engine";
#if defined(USE_NPU)
    CHECK(!model_layout.use_npu_nz_layout() || !shape.has_index_cache_shape() ||
          shape.index_cache_shape().front() == key_cache_shape.front())
        << "Split indexer host offload requires ND cache storage";
#endif
    CHECK(transfer_coordinator != nullptr)
        << "Host cache requires a KV cache transfer coordinator";
  }

  if (model_layout.is_grouped()) {
    options.grouped_partitions(
        build_grouped_cache_partitions(model_id, model_layout));
    options.cache_tables(model_layout.cache_tables().bind(
        model_id, options.grouped_partitions()));
    if (options.cache_tables()->decoder_window()) {
      CHECK_GT(kv_cache_capacity.c1_count(), 0);
      CHECK_GT(kv_cache_capacity.c2_count(), 0);
    }
    options.swa_blocks_per_seq(static_cast<uint32_t>(util::ceil_div<int64_t>(
        options.grouped_partitions().front().sliding_window(),
        physical_block_size)));
    options.swa_num_blocks(
        static_cast<uint32_t>(kv_cache_capacity.swa_count()));
  }

  if (options.enable_shared_kv_cache()) {
    CHECK_EQ(kv_cache_capacity.linear_ssm_checkpoint_stride(),
             options.num_speculative_tokens() + 1);
    KVCacheCreateOptions create_options(model_layout);
    auto layout = std::make_shared<StaticKVLayout>(shape, create_options);
    CHECK_EQ(layout->bytes_used(), kv_cache_capacity.cache_size_in_bytes());
    CHECK(std::in_range<uint32_t>(layout->num_linear_groups()));
    options.shared_linear_state_slots(layout->num_linear_groups())
        .shared_layout(std::move(layout));
  }

  const auto paged_partition = build_paged_cache_partition(
      model_id, model_layout, options.enable_prefix_cache());

  auto* page_allocator = vmm ? &vmm->allocator_ : nullptr;
  if (page_allocator) {
    const auto& tensors = vmm->layout_;
    if (tensors.uses_block_mapping()) {
      CHECK(page_allocator->register_partitioned_model(
          model_id, model_layout.num_layers()));
      options.virtual_partition_layout(std::make_shared<VmmKVLayout>(tensors));
    } else {
      const size_t page_size = page_allocator->page_size();
      const VmmKVPageLayout layout = tensors.page_layout(page_size);
      const size_t physical_pages = tensors.physical_pages(page_size);
      const size_t blocks_per_page = layout.blocks_per_page();
      // Leave the tensor shape unchanged, but expose only complete page groups
      // to the scheduler. This prevents mapping past a short final tensor page.
      const size_t virtual_pages =
          static_cast<size_t>(kv_cache_capacity.n_blocks()) / blocks_per_page;
      CHECK_GT(virtual_pages, 0)
          << "KV cache must fit one complete VM page group";
      CHECK(page_allocator->register_model(
          model_id, model_layout.num_layers(), physical_pages, virtual_pages));
      const size_t usable_pages =
          page_allocator->get_num_total_virt_pages(model_id);
      CHECK_GT(usable_pages, 0) << "Physical pool cannot fit one VM page group";
      const size_t usable_blocks = usable_pages * blocks_per_page;
      LOG(INFO) << "Virtual KV cache: blocks=" << usable_blocks
                << ", blocks_per_page=" << blocks_per_page
                << ", physical_pages_per_group=" << physical_pages;
      options.virtual_block_bytes(layout.block_bytes())
          .num_blocks(static_cast<uint32_t>(usable_blocks));
    }
  }
  auto manager =
      std::make_unique<KVCacheManager>(options,
                                       dp_size,
                                       page_allocator,
                                       paged_partition,
                                       recurrent_partition,
                                       std::move(transfer_coordinator));

  return KVCacheManagerFactoryResult{std::move(manager), std::move(shape)};
}

}  // namespace xllm
