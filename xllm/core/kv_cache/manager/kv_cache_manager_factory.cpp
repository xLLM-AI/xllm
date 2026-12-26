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

#include <limits>
#include <utility>

#include "core/common/prefill_policy.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/kv_cache/layout/cache_partition_builder.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/kv_cache/storage/kv_cache_create_options.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "core/util/utils.h"

namespace xllm {

KVCacheManagerFactoryResult KVCacheManagerFactory::create(
    const KVCacheCapacity& kv_cache_capacity,
    const ModelArgs& model_args,
    int64_t world_size,
    torch::ScalarType dtype,
    KVCacheManagerOptions options,
    const PrefillPolicy& prefill_policy,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
    int32_t dp_size,
    std::optional<HostCacheValidationOptions> host_validation_options,
    const VmmKVLayout* shared_vmm_layout,
    VmmKVPageAllocatorImpl* page_allocator) {
  CHECK_GT(world_size, 0) << "world_size must be greater than 0";
  CHECK_GT(dp_size, 0) << "dp_size must be greater than 0";
  if (options.enable_linear_state()) {
    CHECK_LE(prefill_policy.chunk_tokens(),
             static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
        << "Linear checkpoint interval exceeds int32_t range";
    options.linear_state_chunk_stride(
        static_cast<int32_t>(prefill_policy.chunk_tokens()));
  }
  const ModelCacheLayout& model_layout = *kv_cache_capacity.model_layout();
  KVCacheShape shape(kv_cache_capacity, model_layout);
  shape.set_shared_fabric_host_storage(options.share_fabric_host_storage());
  const int64_t physical_block_size = kv_cache_capacity.block_size();
  if (options.enable_linear_state() && options.enable_prefix_cache() &&
      !options.instance_is_decode()) {
    CHECK(prefill_policy.enable_chunked_prefill())
        << "GDN/KPool state prefix cache requires block-aligned chunked "
           "prefill to save matching linear states. Please set "
           "--enable_chunked_prefill=true in your config.";
    const int64_t chunk_tokens = prefill_policy.chunk_tokens();
    // KV split expands the manager's logical block size. Check checkpoint
    // alignment against the original cache block size from the capacity.
    CHECK_EQ(chunk_tokens % physical_block_size, 0)
        << "state-cache prefix cache saves checkpoints at chunk-end "
           "boundaries, "
           "so max_tokens_per_chunk_for_prefill ("
        << chunk_tokens << ") must be a multiple of block_size ("
        << physical_block_size << ").";
  }
  CHECK(shape.has_key_cache_shape())
      << "KV cache shape must contain a key cache shape";
  const std::vector<int64_t>& key_cache_shape = shape.key_cache_shape();
  CHECK(!key_cache_shape.empty()) << "KV cache shape cannot be empty";
  CHECK_GE(key_cache_shape.front(), 0)
      << "KV cache embedding block count cannot be negative";
  CHECK_LE(key_cache_shape.front(),
           static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
      << "KV cache embedding block count exceeds uint32_t range";
  options.num_embedding_blocks(static_cast<uint32_t>(key_cache_shape.front()));

  const std::string& model_id = options.model_id();
  if (model_layout.is_grouped()) {
    options.grouped_partitions(build_grouped_cache_partitions(
        model_id, model_layout, options.block_size()));
    options.cache_tables(model_layout.cache_tables().bind(
        model_id, options.grouped_partitions()));
    if (options.cache_tables()->decoder_window()) {
      CHECK_GT(kv_cache_capacity.c1_count(), 0);
      CHECK_GT(kv_cache_capacity.c2_count(), 0);
    }
    options.swa_blocks_per_seq(static_cast<uint32_t>(util::ceil_div<int64_t>(
        options.grouped_partitions().front().sliding_window(),
        physical_block_size)));
    CHECK_LE(kv_cache_capacity.swa_count(),
             static_cast<int64_t>(std::numeric_limits<uint32_t>::max()));
    options.swa_num_blocks(
        static_cast<uint32_t>(kv_cache_capacity.swa_count()));
  }

  const bool enable_shared_kv_cache = kv_cache_capacity.shared_slot_bytes() > 0;
  CHECK(!options.enable_shared_kv_cache() || enable_shared_kv_cache)
      << "Shared KV cache manager requires shared storage capacity metadata.";
  options.enable_shared_kv_cache(enable_shared_kv_cache);
  if (enable_shared_kv_cache) {
    const std::string& model_type = model_args.model_type();
    CHECK(model_type == "qwen3_next" ||
          is_qwen3_5_target_model_type(model_type))
        << "Shared KV cache requires a supported Qwen hybrid model.";
    CHECK(options.enable_linear_state() && !options.enable_vmm_kvcache() &&
          !options.enable_host_offload() && !options.enable_disagg_pd() &&
          !options.enable_kvcache_store() &&
          options.grouped_partitions().empty() && shared_vmm_layout == nullptr)
        << "Shared KV cache requires local Full and Linear cache managers.";
    CHECK(!host_validation_options.has_value() ||
          host_validation_options->host_blocks_factor == 0.0)
        << "Shared KV cache does not support Host storage.";
    CHECK_EQ(kv_cache_capacity.n_blocks(),
             kv_cache_capacity.num_linear_state_blocks());
    CHECK_EQ(kv_cache_capacity.linear_ssm_checkpoint_stride(),
             options.num_speculative_tokens() + 1);
    KVCacheCreateOptions create_options(model_layout);
    auto layout = std::make_shared<StaticKVLayout>(shape, create_options);
    CHECK_EQ(layout->slot_bytes(),
             static_cast<size_t>(kv_cache_capacity.shared_slot_bytes()));
    CHECK_EQ(layout->num_linear_groups(),
             kv_cache_capacity.shared_linear_state_slots());
    CHECK_EQ(layout->num_slabs(),
             static_cast<size_t>(kv_cache_capacity.shared_slab_count()));
    options.num_blocks(static_cast<uint32_t>(key_cache_shape.front()))
        .shared_layout(std::move(layout))
        .shared_linear_state_slots(
            kv_cache_capacity.shared_linear_state_slots());
  }

  if (options.enable_linear_state()) {
    CHECK_LE(kv_cache_capacity.num_linear_state_blocks(),
             static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
        << "Linear state slot count exceeds int32_t range";
    options.linear_state_num_slots(
        static_cast<int32_t>(kv_cache_capacity.num_linear_state_blocks()));
  }

  if (host_validation_options.has_value()) {
    HostCacheValidationOptions& validation = *host_validation_options;
    validation.device_block_count = kv_cache_capacity.n_blocks();
    validation.has_key_cache_shape = shape.has_key_cache_shape();
    validation.has_grouped_cache_layout = shape.has_grouped_cache_layout();
    validation.has_conv_cache_shape = shape.has_conv_cache_shape();
    validation.has_ssm_cache_shape = shape.has_ssm_cache_shape();
    validation.has_kpool_tail_shape = shape.has_kpool_tail_shape();
    validation.use_npu_nz_layout = model_layout.use_npu_nz_layout();
    validation.requires_indexer_row_folding =
        shape.has_index_cache_shape() &&
        shape.index_cache_shape().front() != key_cache_shape.front();
    const std::optional<std::string> validation_error =
        validate_host_cache_options(validation);
    if (validation_error.has_value()) {
      LOG(FATAL) << *validation_error;
    }
  }

  std::optional<PagedCachePartition> paged_partition;
  std::optional<RecurrentCachePartition> recurrent_partition;
  if (options.grouped_partitions().empty()) {
    paged_partition =
        build_paged_cache_partition(model_id,
                                    model_layout,
                                    options.block_size(),
                                    options.enable_prefix_cache());
    if (options.enable_linear_state()) {
      recurrent_partition = build_recurrent_cache_partition(
          model_id,
          model_layout,
          options.linear_state_chunk_stride(),
          options.enable_prefix_cache() && !options.instance_is_decode());
    }
  }

  if (options.enable_vmm_kvcache()) {
    if (!page_allocator) {
      page_allocator =
          &DistributedVmmCoordinator::get_instance().vmm_kv_page_allocator();
    }
    std::optional<VmmKVLayout> component_layout;
    if (shared_vmm_layout == nullptr) {
      component_layout.emplace(kv_cache_capacity);
    }
    const VmmKVLayout& tensors =
        shared_vmm_layout == nullptr ? *component_layout : *shared_vmm_layout;
    if (model_layout.is_grouped()) {
      CHECK(page_allocator->register_partitioned_model(model_id,
                                                       model_args.n_layers()));
      options.num_blocks(static_cast<uint32_t>(kv_cache_capacity.n_blocks()))
          .virtual_history_layout(std::make_shared<VmmKVLayout>(tensors));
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
          model_id, model_args.n_layers(), physical_pages, virtual_pages));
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
  if (options.enable_host_offload()) {
    CHECK(transfer_coordinator != nullptr)
        << "Host cache requires a KV cache transfer coordinator";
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
