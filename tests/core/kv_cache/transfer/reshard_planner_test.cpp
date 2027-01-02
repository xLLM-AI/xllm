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

#include "core/kv_cache/transfer/reshard_planner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/kv_cache_tensor_role.h"

namespace xllm {

namespace {

constexpr uint64_t kResourceCount = 4;
constexpr uint64_t kTokenCount = 3;

WorkerCacheLayoutManifest make_head_manifest(int32_t tp_rank,
                                             int32_t tp_size,
                                             int64_t global_heads,
                                             uint64_t buffer_id,
                                             const std::string& addr) {
  WorkerCacheLayoutManifest manifest;
  manifest.incarnation_id = addr + "-incarnation";
  manifest.layout_generation = 1;
  manifest.fingerprint = "planner-test-model";
  manifest.backend = "cpu";
  manifest.layout_family = "token_head_dim";
  manifest.cluster_id = static_cast<uint64_t>(tp_rank + 1);
  manifest.addr = addr;
  manifest.listen_port = static_cast<uint16_t>(20000 + tp_rank);
  manifest.coordinates.tp_rank = tp_rank;
  manifest.coordinates.tp_size = tp_size;

  const bool replicated = global_heads < tp_size;
  const int64_t local_heads =
      replicated ? 1 : global_heads / static_cast<int64_t>(tp_size);
  const int32_t replica_count =
      replicated ? tp_size / static_cast<int32_t>(global_heads) : 1;
  const int64_t first_head =
      replicated ? tp_rank / replica_count : tp_rank * local_heads;

  CacheTensorManifest tensor;
  tensor.cache_namespace = CacheNamespace::MAIN;
  tensor.layer_id = 0;
  tensor.role = 0;
  tensor.group_id = 7;
  tensor.mooncake_buffer_id = static_cast<int64_t>(buffer_id);
  tensor.scalar_type = 0;
  tensor.element_bytes = 1;
  tensor.shape = {static_cast<int64_t>(kResourceCount),
                  static_cast<int64_t>(kTokenCount),
                  local_heads,
                  1};
  tensor.stride = {
      static_cast<int64_t>(kTokenCount * local_heads), local_heads, 1, 1};
  tensor.contiguous = true;
  tensor.resource_count = kResourceCount;
  tensor.resource_stride_bytes =
      kTokenCount * static_cast<uint64_t>(local_heads);
  tensor.buffer_bytes = tensor.resource_count * tensor.resource_stride_bytes;
  tensor.block_token_capacity = kTokenCount;
  tensor.shard.kind =
      replicated ? LogicalShardKind::REPLICATED : LogicalShardKind::SHARDED;
  tensor.shard.resource_scope = CacheResourceScope::BLOCK;
  tensor.shard.spans.reserve(static_cast<size_t>(local_heads));
  for (int64_t local_head = 0; local_head < local_heads; ++local_head) {
    const int64_t global_head = first_head + local_head;
    LogicalSpan span;
    span.logical_tensor = "key";
    span.logical_offset_bytes = static_cast<uint64_t>(global_head);
    span.physical_offset_bytes = static_cast<uint64_t>(local_head);
    span.bytes_per_region = 1;
    span.repeat_count = kTokenCount;
    span.logical_stride_bytes = static_cast<uint64_t>(global_heads);
    span.physical_stride_bytes = static_cast<uint64_t>(local_heads);
    span.owner_tp_rank = replicated
                             ? static_cast<int32_t>(global_head * replica_count)
                             : tp_rank;
    tensor.shard.spans.emplace_back(std::move(span));
  }
  manifest.tensors.emplace_back(std::move(tensor));
  return manifest;
}

WorkerCacheLayoutManifest make_ssm_manifest(int32_t tp_rank,
                                            int32_t tp_size,
                                            int64_t global_heads,
                                            uint64_t buffer_id,
                                            const std::string& addr,
                                            uint64_t checkpoint_stride = 3) {
  WorkerCacheLayoutManifest manifest =
      make_head_manifest(tp_rank, tp_size, global_heads, buffer_id, addr);
  const int64_t local_heads = global_heads / tp_size;
  const int64_t first_head = tp_rank * local_heads;
  CacheTensorManifest tensor;
  tensor.cache_namespace = CacheNamespace::MAIN;
  tensor.layer_id = 0;
  tensor.role = static_cast<int32_t>(KVCacheTensorRole::SSM);
  tensor.group_id = 7;
  tensor.mooncake_buffer_id = static_cast<int64_t>(buffer_id);
  tensor.scalar_type = 0;
  tensor.element_bytes = 1;
  tensor.shape = {static_cast<int64_t>(kResourceCount * checkpoint_stride),
                  local_heads,
                  1,
                  1};
  tensor.stride = {local_heads, 1, 1, 1};
  tensor.contiguous = true;
  tensor.resource_count = kResourceCount;
  tensor.physical_rows_per_resource = checkpoint_stride;
  tensor.resource_stride_bytes =
      checkpoint_stride * static_cast<uint64_t>(local_heads);
  tensor.buffer_bytes = tensor.resource_count * tensor.resource_stride_bytes;
  tensor.shard.kind = LogicalShardKind::SHARDED;
  tensor.shard.resource_scope = CacheResourceScope::SEQUENCE;
  for (int64_t local_head = 0; local_head < local_heads; ++local_head) {
    LogicalSpan span;
    span.logical_tensor = "ssm";
    span.logical_offset_bytes = static_cast<uint64_t>(first_head + local_head);
    span.physical_offset_bytes = static_cast<uint64_t>(local_head);
    span.bytes_per_region = 1;
    span.repeat_count = checkpoint_stride;
    span.logical_stride_bytes = static_cast<uint64_t>(global_heads);
    span.physical_stride_bytes = static_cast<uint64_t>(local_heads);
    span.owner_tp_rank = tp_rank;
    tensor.shard.spans.emplace_back(std::move(span));
  }
  manifest.tensors = {std::move(tensor)};
  return manifest;
}

WorkerCacheLayoutManifest make_conv_manifest(uint64_t state_count,
                                             uint64_t buffer_id,
                                             const std::string& addr) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(/*tp_rank=*/0,
                                                          /*tp_size=*/1,
                                                          /*global_heads=*/1,
                                                          buffer_id,
                                                          addr);
  CacheTensorManifest tensor;
  tensor.cache_namespace = CacheNamespace::MAIN;
  tensor.layer_id = 0;
  tensor.role = static_cast<int32_t>(KVCacheTensorRole::CONV);
  tensor.group_id = cache_group_id(BlockType::LINEAR);
  tensor.mooncake_buffer_id = static_cast<int64_t>(buffer_id);
  tensor.scalar_type = 0;
  tensor.element_bytes = 1;
  tensor.shape = {static_cast<int64_t>(kResourceCount),
                  static_cast<int64_t>(state_count),
                  1};
  tensor.stride = {static_cast<int64_t>(state_count), 1, 1};
  tensor.contiguous = true;
  tensor.resource_count = kResourceCount;
  tensor.resource_stride_bytes = state_count;
  tensor.buffer_bytes = tensor.resource_count * tensor.resource_stride_bytes;
  tensor.shard.kind = LogicalShardKind::COMPOSITE;
  tensor.shard.resource_scope = CacheResourceScope::SEQUENCE;
  LogicalSpan span;
  span.logical_tensor = "conv";
  span.logical_offset_bytes = 0;
  span.physical_offset_bytes = 0;
  span.bytes_per_region = 1;
  span.repeat_count = state_count;
  span.logical_stride_bytes = 1;
  span.physical_stride_bytes = 1;
  span.owner_tp_rank = 0;
  tensor.shard.spans.emplace_back(std::move(span));
  manifest.tensors = {std::move(tensor)};
  return manifest;
}

WorkerCacheLayoutManifest make_kpool_tail_manifest(
    uint64_t tail_length,
    uint64_t buffer_id,
    const std::string& addr,
    CacheNamespace cache_namespace) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(/*tp_rank=*/0,
                                                          /*tp_size=*/1,
                                                          /*global_heads=*/1,
                                                          buffer_id,
                                                          addr);
  CacheTensorManifest tensor;
  tensor.cache_namespace = cache_namespace;
  tensor.layer_id = 0;
  tensor.role = static_cast<int32_t>(KVCacheTensorRole::KPOOL_TAIL);
  tensor.group_id = cache_group_id(BlockType::LINEAR);
  tensor.mooncake_buffer_id = static_cast<int64_t>(buffer_id);
  tensor.scalar_type = 0;
  tensor.element_bytes = 1;
  tensor.shape = {static_cast<int64_t>(kResourceCount),
                  2,
                  static_cast<int64_t>(tail_length),
                  1};
  tensor.stride = {static_cast<int64_t>(2 * tail_length),
                   static_cast<int64_t>(tail_length),
                   1,
                   1};
  tensor.contiguous = true;
  tensor.resource_count = kResourceCount;
  tensor.resource_stride_bytes = 2 * tail_length;
  tensor.buffer_bytes = tensor.resource_count * tensor.resource_stride_bytes;
  tensor.shard.kind = LogicalShardKind::REPLICATED;
  tensor.shard.resource_scope = CacheResourceScope::SEQUENCE;
  LogicalSpan span;
  span.logical_tensor = "kpool_tail";
  span.bytes_per_region = tensor.resource_stride_bytes;
  span.repeat_count = 1;
  span.owner_tp_rank = 0;
  tensor.shard.spans.emplace_back(std::move(span));
  manifest.tensors = {std::move(tensor)};
  return manifest;
}

WorkerCacheLayoutManifest make_large_head_manifest(int32_t tp_rank,
                                                   int32_t tp_size,
                                                   int64_t global_heads,
                                                   int64_t layer_count,
                                                   uint64_t token_count,
                                                   uint64_t first_buffer_id,
                                                   const std::string& addr) {
  WorkerCacheLayoutManifest manifest =
      make_head_manifest(tp_rank, tp_size, global_heads, first_buffer_id, addr);
  manifest.tensors.clear();
  const int64_t local_heads = global_heads / tp_size;
  const int64_t first_head = tp_rank * local_heads;
  for (int64_t layer_id = 0; layer_id < layer_count; ++layer_id) {
    for (int32_t role = 0; role < 2; ++role) {
      CacheTensorManifest tensor;
      tensor.cache_namespace = CacheNamespace::MAIN;
      tensor.layer_id = layer_id;
      tensor.role = role;
      tensor.group_id = 7;
      tensor.mooncake_buffer_id = static_cast<int64_t>(
          first_buffer_id + static_cast<uint64_t>(layer_id * 2 + role));
      tensor.scalar_type = 0;
      tensor.element_bytes = 1;
      tensor.shape = {static_cast<int64_t>(kResourceCount),
                      static_cast<int64_t>(token_count),
                      local_heads,
                      1};
      tensor.stride = {
          static_cast<int64_t>(token_count) * local_heads, local_heads, 1, 1};
      tensor.contiguous = true;
      tensor.resource_count = kResourceCount;
      tensor.resource_stride_bytes =
          token_count * static_cast<uint64_t>(local_heads);
      tensor.buffer_bytes =
          tensor.resource_count * tensor.resource_stride_bytes;
      tensor.block_token_capacity = token_count;
      tensor.shard.kind = LogicalShardKind::SHARDED;
      tensor.shard.resource_scope = CacheResourceScope::BLOCK;
      for (int64_t local_head = 0; local_head < local_heads; ++local_head) {
        LogicalSpan span;
        span.logical_tensor = role == 0 ? "key" : "value";
        span.logical_offset_bytes =
            static_cast<uint64_t>(first_head + local_head);
        span.physical_offset_bytes = static_cast<uint64_t>(local_head);
        span.bytes_per_region = 1;
        span.repeat_count = token_count;
        span.logical_stride_bytes = static_cast<uint64_t>(global_heads);
        span.physical_stride_bytes = static_cast<uint64_t>(local_heads);
        span.owner_tp_rank = tp_rank;
        tensor.shard.spans.emplace_back(std::move(span));
      }
      manifest.tensors.emplace_back(std::move(tensor));
    }
  }
  return manifest;
}

WorkerCacheLayoutManifest make_virtual_mla_manifest(
    int32_t tp_rank,
    int32_t tp_size,
    const std::vector<bool>& index_layers,
    const std::string& addr) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(
      tp_rank, tp_size, /*global_heads=*/1, /*buffer_id=*/0, addr);
  manifest.layout_family = "mla";
  manifest.tensors.clear();
  manifest.tensors.reserve(index_layers.size() * 3);
  for (size_t layer = 0; layer < index_layers.size(); ++layer) {
    const int32_t role_count = index_layers[layer] ? 3 : 2;
    for (int32_t role = 0; role < role_count; ++role) {
      const uint64_t token_bytes =
          role == KVCacheTensorRole::KEY
              ? 4
              : (role == KVCacheTensorRole::VALUE ? 2 : 1);
      CacheTensorManifest tensor;
      tensor.layer_id = static_cast<int64_t>(layer);
      tensor.role = role;
      tensor.group_id = 7;
      tensor.element_bytes = 1;
      tensor.shape = {static_cast<int64_t>(kResourceCount),
                      static_cast<int64_t>(kTokenCount),
                      static_cast<int64_t>(token_bytes)};
      tensor.stride = {static_cast<int64_t>(kTokenCount * token_bytes),
                       static_cast<int64_t>(token_bytes),
                       1};
      tensor.contiguous = true;
      tensor.resource_count = kResourceCount;
      tensor.resource_stride_bytes = kTokenCount * token_bytes;
      tensor.buffer_bytes = 4096;
      tensor.block_token_capacity = kTokenCount;
      tensor.explicit_resource_offsets = true;
      tensor.shard.kind = LogicalShardKind::REPLICATED;
      LogicalSpan span;
      span.logical_tensor =
          KVCacheTensorRole(static_cast<KVCacheTensorRole::Value>(role))
              .to_string();
      span.bytes_per_region = tensor.resource_stride_bytes;
      span.owner_tp_rank = role == KVCacheTensorRole::INDEX ? tp_size - 1 : 0;
      tensor.shard.spans.emplace_back(std::move(span));
      manifest.tensors.emplace_back(std::move(tensor));
    }
  }
  return manifest;
}

std::vector<ExplicitResourceMapping> make_virtual_mla_mappings() {
  std::vector<ExplicitResourceMapping> mappings;
  mappings.reserve(3);
  for (int32_t role = 0; role < 3; ++role) {
    ExplicitResourceMapping mapping;
    mapping.group_id = 7;
    mapping.role = role;
    mapping.local_ids = {1};
    mapping.remote_ids = {2};
    mapping.local_offsets = {100 + static_cast<uint64_t>(role) * 100};
    mapping.remote_offsets = {600 + static_cast<uint64_t>(role) * 100};
    mappings.emplace_back(std::move(mapping));
  }
  return mappings;
}

WorkerCacheLayoutManifest make_native_pull_mla_manifest(
    int32_t tp_rank,
    const std::string& addr,
    uint64_t buffer_id,
    uint64_t resource_count = kResourceCount) {
  WorkerCacheLayoutManifest manifest = make_virtual_mla_manifest(
      tp_rank, /*tp_size=*/2, {true, false, true}, addr);
  manifest.layout_family = "mla_virtual_memory_v2";
  constexpr std::array<int64_t, 3> kRoleDimensions = {512, 64, 128};
  for (CacheTensorManifest& tensor : manifest.tensors) {
    const int64_t dimension = kRoleDimensions[static_cast<size_t>(tensor.role)];
    tensor.mooncake_buffer_id = static_cast<int64_t>(buffer_id);
    tensor.scalar_type = 15;  // BFloat16, without a Torch dependency.
    tensor.element_bytes = 2;
    tensor.resource_count = resource_count;
    tensor.shape = {static_cast<int64_t>(resource_count),
                    static_cast<int64_t>(kTokenCount),
                    dimension};
    tensor.stride = {
        static_cast<int64_t>(kTokenCount) * dimension, dimension, 1};
    tensor.resource_stride_bytes =
        kTokenCount * static_cast<uint64_t>(dimension) * tensor.element_bytes;
    tensor.buffer_bytes = 65536;
    tensor.shard.spans[0].bytes_per_region = tensor.resource_stride_bytes;
    tensor.shard.spans[0].owner_tp_rank = 0;
  }
  return manifest;
}

std::vector<ExplicitResourceMapping> make_native_pull_mla_mappings() {
  std::vector<ExplicitResourceMapping> mappings = make_virtual_mla_mappings();
  for (ExplicitResourceMapping& mapping : mappings) {
    const uint64_t role = static_cast<uint64_t>(mapping.role);
    mapping.local_offsets = {4096 + role * 8192};
    mapping.remote_offsets = {32768 + role * 8192};
  }
  return mappings;
}

std::vector<WorkerCacheLayoutManifest> make_instance(
    int32_t tp_size,
    int64_t global_heads,
    uint64_t first_buffer_id,
    const std::string& prefix) {
  std::vector<WorkerCacheLayoutManifest> manifests;
  manifests.reserve(static_cast<size_t>(tp_size));
  for (int32_t tp_rank = 0; tp_rank < tp_size; ++tp_rank) {
    manifests.emplace_back(
        make_head_manifest(tp_rank,
                           tp_size,
                           global_heads,
                           first_buffer_id + tp_rank,
                           prefix + std::to_string(tp_rank)));
  }
  return manifests;
}

std::vector<WorkerCacheLayoutManifest> make_cp_instance(
    int32_t cp_size,
    int32_t kv_split_size,
    int32_t tp_size,
    int64_t global_heads,
    uint64_t first_buffer_id,
    const std::string& prefix) {
  std::vector<WorkerCacheLayoutManifest> manifests;
  manifests.reserve(static_cast<size_t>(cp_size * tp_size));
  for (int32_t cp_rank = 0; cp_rank < cp_size; ++cp_rank) {
    for (int32_t tp_rank = 0; tp_rank < tp_size; ++tp_rank) {
      const int32_t worker_rank = cp_rank * tp_size + tp_rank;
      const int32_t kv_split_rank = kv_split_size == cp_size * tp_size
                                        ? worker_rank
                                        : cp_rank * kv_split_size / cp_size;
      WorkerCacheLayoutManifest manifest = make_head_manifest(
          tp_rank,
          tp_size,
          global_heads,
          first_buffer_id + static_cast<uint64_t>(worker_rank),
          prefix + std::to_string(worker_rank));
      manifest.cluster_id = static_cast<uint64_t>(worker_rank + 1);
      manifest.listen_port =
          static_cast<uint16_t>(20000 + static_cast<uint16_t>(worker_rank));
      manifest.coordinates.cp_rank = cp_rank;
      manifest.coordinates.cp_size = cp_size;
      manifest.coordinates.kv_split_rank = kv_split_rank;
      manifest.coordinates.kv_split_size = kv_split_size;
      manifests.emplace_back(std::move(manifest));
    }
  }
  return manifests;
}

void append_tp1_spec_tensor(WorkerCacheLayoutManifest* manifest,
                            int64_t global_heads,
                            uint64_t buffer_id) {
  ASSERT_NE(manifest, nullptr);
  WorkerCacheLayoutManifest draft = make_head_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/1,
      global_heads,
      buffer_id,
      manifest->addr + "-draft");
  CacheTensorManifest spec_tensor = std::move(draft.tensors[0]);
  spec_tensor.cache_namespace = CacheNamespace::SPEC_DRAFT;
  manifest->tensors.emplace_back(std::move(spec_tensor));
  manifest->fingerprint.append("|spec:planner-test-model");
}

void fill_source(const WorkerCacheLayoutManifest& manifest,
                 std::vector<uint8_t>* bytes) {
  const CacheTensorManifest& tensor = manifest.tensors[0];
  bytes->assign(static_cast<size_t>(tensor.buffer_bytes), 0);
  for (uint64_t resource = 0; resource < tensor.resource_count; ++resource) {
    for (const LogicalSpan& span : tensor.shard.spans) {
      for (uint64_t repeat = 0; repeat < span.repeat_count; ++repeat) {
        const uint64_t logical =
            span.logical_offset_bytes + repeat * span.logical_stride_bytes;
        const uint64_t physical = resource * tensor.resource_stride_bytes +
                                  span.physical_offset_bytes +
                                  repeat * span.physical_stride_bytes;
        (*bytes)[static_cast<size_t>(physical)] =
            static_cast<uint8_t>(resource * 31 + logical + 1);
      }
    }
  }
}

void expect_destination_resource(const WorkerCacheLayoutManifest& manifest,
                                 const std::vector<uint8_t>& bytes,
                                 uint64_t destination_resource,
                                 uint64_t source_resource) {
  const CacheTensorManifest& tensor = manifest.tensors[0];
  for (const LogicalSpan& span : tensor.shard.spans) {
    for (uint64_t repeat = 0; repeat < span.repeat_count; ++repeat) {
      const uint64_t logical =
          span.logical_offset_bytes + repeat * span.logical_stride_bytes;
      const uint64_t physical =
          destination_resource * tensor.resource_stride_bytes +
          span.physical_offset_bytes + repeat * span.physical_stride_bytes;
      EXPECT_EQ(bytes[static_cast<size_t>(physical)],
                static_cast<uint8_t>(source_resource * 31 + logical + 1));
    }
  }
}

void run_copy_case(int32_t source_tp,
                   int32_t destination_tp,
                   int64_t global_heads) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(source_tp, global_heads, /*first_buffer_id=*/3, "source");
  std::vector<WorkerCacheLayoutManifest> destinations = make_instance(
      destination_tp, global_heads, /*first_buffer_id=*/17, "destination");
  ReshardPlanner planner;

  std::vector<std::vector<uint8_t>> source_bytes(sources.size());
  for (size_t source_rank = 0; source_rank < sources.size(); ++source_rank) {
    fill_source(sources[source_rank], &source_bytes[source_rank]);
  }
  std::vector<std::vector<uint8_t>> destination_bytes(destinations.size());
  for (size_t destination_rank = 0; destination_rank < destinations.size();
       ++destination_rank) {
    const WorkerCacheLayoutManifest& destination =
        destinations[destination_rank];
    ASSERT_TRUE(
        planner.validate_destination_coverage(sources, destination).ok());
    destination_bytes[destination_rank].assign(
        static_cast<size_t>(destination.tensors[0].buffer_bytes), 0);

    for (size_t source_rank = 0; source_rank < sources.size(); ++source_rank) {
      ReshardPlanTemplate plan;
      ASSERT_TRUE(
          planner.build_outgoing_plan(sources[source_rank], destination, &plan)
              .ok());
      KVTransferMapping mapping;
      mapping.group_id = 7;
      mapping.local_ids = {1, 3};
      mapping.remote_ids = {2, 0};
      RequestRegionBinder binder;
      std::vector<ByteRegion> regions;
      ASSERT_TRUE(binder
                      .bind(plan,
                            {mapping},
                            CacheNamespace::MAIN,
                            /*layer_id=*/0,
                            &regions)
                      .ok());
      for (const ByteRegion& region : regions) {
        EXPECT_EQ(region.local_buffer_id,
                  static_cast<uint64_t>(
                      sources[source_rank].tensors[0].mooncake_buffer_id));
        EXPECT_EQ(
            region.remote_buffer_id,
            static_cast<uint64_t>(destination.tensors[0].mooncake_buffer_id));
        std::memcpy(
            destination_bytes[destination_rank].data() + region.remote_offset,
            source_bytes[source_rank].data() + region.local_offset,
            static_cast<size_t>(region.length));
      }
    }
    expect_destination_resource(destination,
                                destination_bytes[destination_rank],
                                /*destination_resource=*/2,
                                /*source_resource=*/1);
    expect_destination_resource(destination,
                                destination_bytes[destination_rank],
                                /*destination_resource=*/0,
                                /*source_resource=*/3);
  }
}

bool is_legal_head_tp(int64_t global_heads, int32_t tp_size) {
  return global_heads >= tp_size ? global_heads % tp_size == 0
                                 : tp_size % global_heads == 0;
}

TEST(ReshardPlannerTest, EnumeratesLegalHeadAndTpPairs) {
  for (int64_t global_heads = 1; global_heads <= 8; ++global_heads) {
    for (int32_t source_tp = 1; source_tp <= 8; ++source_tp) {
      if (!is_legal_head_tp(global_heads, source_tp)) {
        continue;
      }
      for (int32_t destination_tp = 1; destination_tp <= 8; ++destination_tp) {
        if (!is_legal_head_tp(global_heads, destination_tp)) {
          continue;
        }
        SCOPED_TRACE("heads=" + std::to_string(global_heads) +
                     ", source_tp=" + std::to_string(source_tp) +
                     ", destination_tp=" + std::to_string(destination_tp));
        run_copy_case(source_tp, destination_tp, global_heads);
      }
    }
  }
}

TEST(ReshardPlannerTest, NonIntegerTpTwoToThree) {
  run_copy_case(/*source_tp=*/2, /*destination_tp=*/3, /*global_heads=*/6);
}

TEST(ReshardPlannerTest, ExpandsTpOneToFour) {
  run_copy_case(/*source_tp=*/1, /*destination_tp=*/4, /*global_heads=*/4);
}

TEST(ReshardPlannerTest, ShrinksTpFourToOne) {
  run_copy_case(/*source_tp=*/4, /*destination_tp=*/1, /*global_heads=*/8);
}

TEST(ReshardPlannerTest, HomogeneousTpUsesTheSamePlanner) {
  run_copy_case(/*source_tp=*/2, /*destination_tp=*/2, /*global_heads=*/6);
}

TEST(ReshardPlannerTest, NonIntegerTpThreeToTwo) {
  run_copy_case(/*source_tp=*/3, /*destination_tp=*/2, /*global_heads=*/6);
}

TEST(ReshardPlannerTest, ShrinkTpFourToTwo) {
  run_copy_case(/*source_tp=*/4, /*destination_tp=*/2, /*global_heads=*/8);
}

TEST(ReshardPlannerTest, CheckpointedSsmBindsLogicalSlotsAcrossTp) {
  std::vector<WorkerCacheLayoutManifest> sources;
  for (int32_t rank = 0; rank < 2; ++rank) {
    sources.emplace_back(make_ssm_manifest(
        rank, /*tp_size=*/2, /*global_heads=*/4, 3 + rank, "source"));
  }
  const WorkerCacheLayoutManifest destination = make_ssm_manifest(
      /*tp_rank=*/3, /*tp_size=*/4, /*global_heads=*/4, 17, "destination");
  ReshardPlanner planner;
  ASSERT_TRUE(planner.validate_destination_coverage(sources, destination).ok());

  std::vector<std::vector<uint8_t>> source_bytes(sources.size());
  for (size_t rank = 0; rank < sources.size(); ++rank) {
    fill_source(sources[rank], &source_bytes[rank]);
  }
  std::vector<uint8_t> destination_bytes(
      static_cast<size_t>(destination.tensors[0].buffer_bytes), 0);
  for (size_t rank = 0; rank < sources.size(); ++rank) {
    ReshardPlanTemplate plan;
    ASSERT_TRUE(
        planner.build_outgoing_plan(sources[rank], destination, &plan).ok());
    KVTransferMapping mapping;
    mapping.group_id = sources[rank].tensors[0].group_id;
    mapping.local_ids = {1};
    mapping.remote_ids = {1};
    std::vector<ByteRegion> regions;
    ASSERT_TRUE(RequestRegionBinder()
                    .bind(plan,
                          {mapping},
                          CacheNamespace::MAIN,
                          /*layer_id=*/0,
                          &regions)
                    .ok());
    for (const ByteRegion& region : regions) {
      EXPECT_GE(region.local_offset,
                sources[rank].tensors[0].resource_stride_bytes);
      EXPECT_GE(region.remote_offset,
                destination.tensors[0].resource_stride_bytes);
      std::memcpy(destination_bytes.data() + region.remote_offset,
                  source_bytes[rank].data() + region.local_offset,
                  static_cast<size_t>(region.length));
    }
  }
  expect_destination_resource(destination,
                              destination_bytes,
                              /*destination_resource=*/1,
                              /*source_resource=*/1);
}

TEST(ReshardPlannerTest, CompactSsmSourceCoversExpandedDestination) {
  const WorkerCacheLayoutManifest source = make_ssm_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/1,
      /*global_heads=*/4,
      /*buffer_id=*/3,
      "source",
      /*checkpoint_stride=*/1);
  const WorkerCacheLayoutManifest destination = make_ssm_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/1,
      /*global_heads=*/4,
      /*buffer_id=*/17,
      "destination",
      /*checkpoint_stride=*/3);

  ReshardPlanner planner;
  ASSERT_TRUE(
      planner.validate_destination_coverage({source}, destination).ok());

  ReshardPlanTemplate plan;
  ASSERT_TRUE(planner.build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = source.tensors[0].group_id;
  mapping.local_ids = {1};
  mapping.remote_ids = {1};
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind(plan,
                        {mapping},
                        CacheNamespace::MAIN,
                        /*layer_id=*/0,
                        &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 1U);
  EXPECT_EQ(regions[0].length, 4U);
}

TEST(ReshardPlannerTest, CompactConvSourceCoversExpandedDestination) {
  const WorkerCacheLayoutManifest source =
      make_conv_manifest(/*state_count=*/3, /*buffer_id=*/3, "source");
  const WorkerCacheLayoutManifest destination =
      make_conv_manifest(/*state_count=*/6, /*buffer_id=*/17, "destination");

  ReshardPlanner planner;
  ASSERT_TRUE(
      planner.validate_destination_coverage({source}, destination).ok());

  ReshardPlanTemplate plan;
  ASSERT_TRUE(planner.build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::LINEAR);
  mapping.local_ids = {1};
  mapping.remote_ids = {1};
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind(plan,
                        {mapping},
                        CacheNamespace::MAIN,
                        /*layer_id=*/0,
                        &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 1U);
  EXPECT_EQ(regions[0].length, 3U);
}

TEST(ReshardPlannerTest, CompactConvDoesNotSkipUncoveredPrefix) {
  WorkerCacheLayoutManifest source =
      make_conv_manifest(/*state_count=*/3, /*buffer_id=*/3, "source");
  const WorkerCacheLayoutManifest destination =
      make_conv_manifest(/*state_count=*/6, /*buffer_id=*/17, "destination");
  source.tensors[0].shard.spans[0].logical_offset_bytes = 2;

  const Status status =
      ReshardPlanner().validate_destination_coverage({source}, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("no source writer"), std::string::npos);
}

TEST(ReshardPlannerTest, RejectsDifferentSpecDraftKpoolCapacities) {
  for (bool expanded_destination : {false, true}) {
    SCOPED_TRACE(expanded_destination);
    const WorkerCacheLayoutManifest source = make_kpool_tail_manifest(
        /*tail_length=*/expanded_destination ? 4 : 7,
        /*buffer_id=*/3,
        "source",
        CacheNamespace::SPEC_DRAFT);
    const WorkerCacheLayoutManifest destination = make_kpool_tail_manifest(
        /*tail_length=*/expanded_destination ? 7 : 4,
        /*buffer_id=*/17,
        "destination",
        CacheNamespace::SPEC_DRAFT);

    ReshardPlanner planner;
    const Status coverage =
        planner.validate_destination_coverage({source}, destination);
    EXPECT_FALSE(coverage.ok());
    EXPECT_NE(coverage.message().find("KPool circular-tail layouts differ"),
              std::string::npos);
    ReshardPlanTemplate plan;
    const Status outgoing =
        planner.build_outgoing_plan(source, destination, &plan);
    EXPECT_FALSE(outgoing.ok());
    EXPECT_NE(outgoing.message().find("KPool circular-tail layouts differ"),
              std::string::npos);
  }
}

TEST(ReshardPlannerTest, TransfersEqualSpecDraftKpoolCapacity) {
  const WorkerCacheLayoutManifest source = make_kpool_tail_manifest(
      /*tail_length=*/4,
      /*buffer_id=*/3,
      "source",
      CacheNamespace::SPEC_DRAFT);
  WorkerCacheLayoutManifest destination = make_kpool_tail_manifest(
      /*tail_length=*/4,
      /*buffer_id=*/17,
      "destination",
      CacheNamespace::SPEC_DRAFT);
  CacheTensorManifest& destination_tensor = destination.tensors[0];
  ++destination_tensor.resource_count;
  ++destination_tensor.shape[0];
  destination_tensor.buffer_bytes = destination_tensor.resource_count *
                                    destination_tensor.resource_stride_bytes;

  ReshardPlanner planner;
  ASSERT_TRUE(
      planner.validate_destination_coverage({source}, destination).ok());

  ReshardPlanTemplate plan;
  ASSERT_TRUE(planner.build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::LINEAR);
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind(plan,
                        {mapping},
                        CacheNamespace::SPEC_DRAFT,
                        /*layer_id=*/0,
                        &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 1U);
  EXPECT_EQ(regions[0].local_offset, 8U);
  EXPECT_EQ(regions[0].remote_offset, 16U);
  EXPECT_EQ(regions[0].length, 8U);
}

TEST(ReshardPlannerTest, RejectsDifferentSpecDraftKpoolShapeWithEqualBytes) {
  const WorkerCacheLayoutManifest source = make_kpool_tail_manifest(
      /*tail_length=*/4,
      /*buffer_id=*/3,
      "source",
      CacheNamespace::SPEC_DRAFT);
  WorkerCacheLayoutManifest destination = make_kpool_tail_manifest(
      /*tail_length=*/4,
      /*buffer_id=*/17,
      "destination",
      CacheNamespace::SPEC_DRAFT);
  destination.tensors[0].shape = {
      static_cast<int64_t>(kResourceCount), 2, 2, 2};
  destination.tensors[0].stride = {8, 4, 2, 1};

  ReshardPlanner planner;
  EXPECT_FALSE(
      planner.validate_destination_coverage({source}, destination).ok());
  ReshardPlanTemplate plan;
  EXPECT_FALSE(planner.build_outgoing_plan(source, destination, &plan).ok());
}

TEST(ReshardPlannerTest, HandlesProductionScaleNonMlaLayout) {
  constexpr int64_t kLayerCount = 80;
  constexpr uint64_t kBlockTokenCount = 128;
  const std::vector<WorkerCacheLayoutManifest> sources = {
      make_large_head_manifest(/*tp_rank=*/0,
                               /*tp_size=*/1,
                               /*global_heads=*/8,
                               kLayerCount,
                               kBlockTokenCount,
                               /*first_buffer_id=*/3,
                               "source")};
  const WorkerCacheLayoutManifest destination = make_large_head_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/2,
      /*global_heads=*/8,
      kLayerCount,
      kBlockTokenCount,
      /*first_buffer_id=*/1000,
      "destination");
  ReshardPlanner planner;

  EXPECT_TRUE(planner.validate_destination_coverage(sources, destination).ok());
  ReshardPlanTemplate plan;
  EXPECT_TRUE(planner.build_outgoing_plan(sources[0], destination, &plan).ok());
  EXPECT_FALSE(plan.regions.empty());
}

TEST(ReshardPlannerTest, MqaReplicationUsesOneStaticSourceWriter) {
  const std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/2, /*global_heads=*/1, 3, "source");
  const std::vector<WorkerCacheLayoutManifest> destinations =
      make_instance(/*tp_size=*/4, /*global_heads=*/1, 17, "destination");
  ReshardPlanner planner;
  for (const WorkerCacheLayoutManifest& destination : destinations) {
    std::vector<size_t> selected_indices;
    ASSERT_TRUE(
        planner.select_sources(sources, destination, &selected_indices).ok());
    EXPECT_EQ(selected_indices, std::vector<size_t>({0}));
    ReshardPlanTemplate owner_plan;
    ReshardPlanTemplate replica_plan;
    ASSERT_TRUE(
        planner.build_outgoing_plan(sources[0], destination, &owner_plan).ok());
    ASSERT_TRUE(
        planner.build_outgoing_plan(sources[1], destination, &replica_plan)
            .ok());
    EXPECT_FALSE(owner_plan.regions.empty());
    EXPECT_TRUE(replica_plan.regions.empty());
  }
}

TEST(ReshardPlannerTest, GqaReplicationUsesContiguousSourceWriters) {
  constexpr int32_t kTpSize = 4;
  constexpr int64_t kGlobalHeads = 2;
  constexpr int32_t kReplicaCount =
      static_cast<int32_t>(kTpSize / kGlobalHeads);
  const std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(kTpSize, kGlobalHeads, 3, "source");
  const std::vector<WorkerCacheLayoutManifest> destinations =
      make_instance(kTpSize, kGlobalHeads, 17, "destination");
  ReshardPlanner planner;

  for (const WorkerCacheLayoutManifest& destination : destinations) {
    const int32_t expected_source_rank =
        destination.coordinates.tp_rank / kReplicaCount * kReplicaCount;
    ASSERT_TRUE(
        planner.validate_destination_coverage(sources, destination).ok());
    for (const WorkerCacheLayoutManifest& source : sources) {
      ReshardPlanTemplate plan;
      ASSERT_TRUE(planner.build_outgoing_plan(source, destination, &plan).ok());
      EXPECT_EQ(plan.regions.empty(),
                source.coordinates.tp_rank != expected_source_rank);
    }
  }
}

TEST(ReshardPlannerTest, RejectsMultipleStaticWriters) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/2, /*global_heads=*/1, 3, "source");
  sources[1].tensors[0].shard.spans[0].owner_tp_rank = 1;
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(/*tp_rank=*/0,
                         /*tp_size=*/1,
                         /*global_heads=*/1,
                         /*buffer_id=*/17,
                         "destination");
  ReshardPlanner planner;
  const Status status =
      planner.validate_destination_coverage(sources, destination);
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("multiple writers"), std::string::npos);
}

TEST(ReshardPlannerTest, RejectsDestinationWithoutSourceWriter) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/1, /*global_heads=*/1, 3, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  destination.tensors[0].shard.spans[0].logical_tensor = "missing_key";

  const Status status =
      ReshardPlanner().validate_destination_coverage(sources, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("no source writer"), std::string::npos);
}

TEST(ReshardPlannerTest, RejectsIncompatibleMatchingTensor) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/1, /*global_heads=*/1, 3, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  destination.tensors[0].scalar_type = 1;

  const Status status =
      ReshardPlanner().validate_destination_coverage(sources, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("incompatible"), std::string::npos);
}

TEST(ReshardPlannerTest, RejectsCpPartitionMismatch) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/1, /*global_heads=*/1, 3, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  destination.coordinates.cp_size = 2;
  const Status status =
      ReshardPlanner().validate_destination_coverage(sources, destination);
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("CP/KV-split"), std::string::npos);
}

TEST(ReshardPlannerTest, SelectsMatchingCpPartitionFromCompleteSourceSet) {
  WorkerCacheLayoutManifest cp_zero = make_head_manifest(0, 1, 1, 3, "source0");
  cp_zero.coordinates.cp_size = 2;
  cp_zero.coordinates.kv_split_size = 2;
  WorkerCacheLayoutManifest cp_one = make_head_manifest(0, 1, 1, 4, "source1");
  cp_one.coordinates.cp_size = 2;
  cp_one.coordinates.cp_rank = 1;
  cp_one.coordinates.kv_split_size = 2;
  cp_one.coordinates.kv_split_rank = 1;
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  destination.coordinates.cp_size = 2;
  destination.coordinates.cp_rank = 1;
  destination.coordinates.kv_split_size = 2;
  destination.coordinates.kv_split_rank = 1;

  std::vector<size_t> selected_indices;
  const Status status = ReshardPlanner().select_sources(
      {cp_zero, cp_one}, destination, &selected_indices);

  EXPECT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(selected_indices, std::vector<size_t>({1}));
}

TEST(ReshardPlannerTest, PreservesKvSplitWhenDecodeCollapsesCp) {
  constexpr int32_t kKvSplitSize = 4;
  const std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/kKvSplitSize,
      /*kv_split_size=*/kKvSplitSize,
      /*tp_size=*/1,
      /*global_heads=*/kKvSplitSize,
      /*first_buffer_id=*/3,
      "prefill");
  ReshardPlanner planner;

  for (int32_t kv_split_rank = 0; kv_split_rank < kKvSplitSize;
       ++kv_split_rank) {
    WorkerCacheLayoutManifest destination = make_head_manifest(
        /*tp_rank=*/kv_split_rank,
        /*tp_size=*/kKvSplitSize,
        /*global_heads=*/kKvSplitSize,
        /*buffer_id=*/17 + static_cast<uint64_t>(kv_split_rank),
        "decode" + std::to_string(kv_split_rank));
    destination.coordinates.cp_size = 1;
    destination.coordinates.kv_split_size = kKvSplitSize;
    destination.coordinates.kv_split_rank = kv_split_rank;

    std::vector<size_t> selected_indices;
    ASSERT_TRUE(
        planner.select_sources(sources, destination, &selected_indices).ok());
    EXPECT_EQ(selected_indices,
              std::vector<size_t>({static_cast<size_t>(kv_split_rank)}));

    ReshardPlanTemplate plan;
    ASSERT_TRUE(
        planner
            .build_outgoing_plan(
                sources[static_cast<size_t>(kv_split_rank)], destination, &plan)
            .ok());
    EXPECT_FALSE(plan.regions.empty());
  }
}

TEST(ReshardPlannerTest, PreservesKvSplitWhenDecodeCollapsesCpAndTp) {
  constexpr int32_t kCpSize = 4;
  constexpr int32_t kTpSize = 2;
  constexpr int32_t kKvSplitSize = kCpSize * kTpSize;
  const std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/kCpSize,
      /*kv_split_size=*/kKvSplitSize,
      /*tp_size=*/kTpSize,
      /*global_heads=*/1,
      /*first_buffer_id=*/3,
      "prefill");
  ReshardPlanner planner;

  for (int32_t kv_split_rank = 0; kv_split_rank < kKvSplitSize;
       ++kv_split_rank) {
    WorkerCacheLayoutManifest destination = make_head_manifest(
        /*tp_rank=*/kv_split_rank,
        /*tp_size=*/kKvSplitSize,
        /*global_heads=*/1,
        /*buffer_id=*/17 + static_cast<uint64_t>(kv_split_rank),
        "decode" + std::to_string(kv_split_rank));
    destination.coordinates.cp_size = 1;
    destination.coordinates.kv_split_size = kKvSplitSize;
    destination.coordinates.kv_split_rank = kv_split_rank;

    std::vector<size_t> selected_indices;
    ASSERT_TRUE(
        planner.select_sources(sources, destination, &selected_indices).ok());
    EXPECT_EQ(selected_indices,
              std::vector<size_t>({static_cast<size_t>(kv_split_rank)}));

    ReshardPlanTemplate plan;
    ASSERT_TRUE(
        planner
            .build_outgoing_plan(
                sources[static_cast<size_t>(kv_split_rank)], destination, &plan)
            .ok());
    EXPECT_FALSE(plan.regions.empty());
  }
}

TEST(ReshardPlannerTest, SelectsLowestCpReplicaForPartitionCollapse) {
  const std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/4,
      /*kv_split_size=*/1,
      /*tp_size=*/2,
      /*global_heads=*/4,
      /*first_buffer_id=*/3,
      "source");
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 4, 17, "destination");
  std::vector<size_t> selected_indices;

  const Status status =
      ReshardPlanner().select_sources(sources, destination, &selected_indices);

  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(selected_indices, std::vector<size_t>({0, 1}));
  for (size_t index : selected_indices) {
    EXPECT_EQ(sources[index].coordinates.cp_rank, 0);
  }
}

TEST(ReshardPlannerTest, SelectsSingleOwnerForPcpMqaDecodeWorkers) {
  const std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/4,
      /*kv_split_size=*/1,
      /*tp_size=*/2,
      /*global_heads=*/1,
      /*first_buffer_id=*/3,
      "source");
  const std::vector<WorkerCacheLayoutManifest> destinations =
      make_instance(/*tp_size=*/8,
                    /*global_heads=*/1,
                    /*first_buffer_id=*/17,
                    "destination");
  ReshardPlanner planner;

  for (const WorkerCacheLayoutManifest& destination : destinations) {
    std::vector<size_t> selected_indices;
    ASSERT_TRUE(
        planner.select_sources(sources, destination, &selected_indices).ok());
    EXPECT_EQ(selected_indices, std::vector<size_t>({0}));
  }

  ReshardPlanTemplate replica_plan;
  ASSERT_TRUE(
      planner.build_outgoing_plan(sources[2], destinations[0], &replica_plan)
          .ok());
  EXPECT_FALSE(replica_plan.regions.empty());
}

TEST(ReshardPlannerTest, SelectsOneCpOwnerPerKvSplitPartition) {
  const std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/4,
      /*kv_split_size=*/2,
      /*tp_size=*/2,
      /*global_heads=*/4,
      /*first_buffer_id=*/3,
      "source");
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 4, 17, "destination");
  std::vector<size_t> selected_indices;

  const Status status =
      ReshardPlanner().select_sources(sources, destination, &selected_indices);

  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(selected_indices, std::vector<size_t>({0, 1, 4, 5}));
  EXPECT_EQ(sources[selected_indices[0]].coordinates.cp_rank, 0);
  EXPECT_EQ(sources[selected_indices[2]].coordinates.cp_rank, 2);
}

TEST(ReshardPlannerTest, IgnoresPlanOnlyCpDescriptorMismatch) {
  std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/2,
      /*kv_split_size=*/1,
      /*tp_size=*/2,
      /*global_heads=*/4,
      /*first_buffer_id=*/3,
      "source");
  sources[2].tensors[0].shard.spans[0].logical_offset_bytes = 2;
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 4, 17, "destination");
  std::vector<size_t> selected_indices;

  const Status status =
      ReshardPlanner().select_sources(sources, destination, &selected_indices);

  EXPECT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(selected_indices, std::vector<size_t>({0, 1}));
}

TEST(ReshardPlannerTest, RejectsKvGroupWithoutWriter) {
  std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/4,
      /*kv_split_size=*/2,
      /*tp_size=*/2,
      /*global_heads=*/4,
      /*first_buffer_id=*/3,
      "source");
  for (size_t index : {4U, 5U}) {
    sources[index].tensors[0].shard.spans[0].logical_tensor = "missing_key";
    sources[index].tensors[0].shard.spans[1].logical_tensor = "missing_key";
  }
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 4, 17, "destination");
  std::vector<size_t> selected_indices = {99};

  const Status status =
      ReshardPlanner().select_sources(sources, destination, &selected_indices);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("no source writer"), std::string::npos);
  EXPECT_TRUE(selected_indices.empty());
}

TEST(ReshardPlannerTest, CollapsesPrefillCpAndKvSplitIntoDecodePartition) {
  std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/2,
      /*kv_split_size=*/2,
      /*tp_size=*/2,
      /*global_heads=*/4,
      /*first_buffer_id=*/3,
      "source");
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 4, 17, "destination");
  ReshardPlanner planner;

  std::vector<size_t> selected_indices;
  ASSERT_TRUE(
      planner.select_sources(sources, destination, &selected_indices).ok());
  EXPECT_EQ(selected_indices, std::vector<size_t>({0, 1, 2, 3}));

  std::vector<std::vector<uint8_t>> source_bytes(sources.size());
  std::vector<uint8_t> destination_bytes(
      static_cast<size_t>(destination.tensors[0].buffer_bytes), 0);
  for (size_t source_rank = 0; source_rank < sources.size(); ++source_rank) {
    const WorkerCacheLayoutManifest& source = sources[source_rank];
    fill_source(source, &source_bytes[source_rank]);
    ReshardPlanTemplate plan;
    ASSERT_TRUE(planner.build_outgoing_plan(source, destination, &plan).ok());

    KVTransferMapping mapping;
    mapping.group_id = 7;
    mapping.local_ids = {1};
    mapping.remote_ids = {
        static_cast<uint64_t>(2 + source.coordinates.kv_split_rank)};
    std::vector<ByteRegion> regions;
    ASSERT_TRUE(RequestRegionBinder()
                    .bind(plan,
                          {mapping},
                          CacheNamespace::MAIN,
                          /*layer_id=*/0,
                          &regions)
                    .ok());
    for (const ByteRegion& region : regions) {
      std::memcpy(destination_bytes.data() + region.remote_offset,
                  source_bytes[source_rank].data() + region.local_offset,
                  static_cast<size_t>(region.length));
    }
  }

  expect_destination_resource(destination,
                              destination_bytes,
                              /*destination_resource=*/2,
                              /*source_resource=*/1);
  expect_destination_resource(destination,
                              destination_bytes,
                              /*destination_resource=*/3,
                              /*source_resource=*/1);
}

TEST(ReshardPlannerTest, SupportsTp1SpecDraftBesideShardedMainCache) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/2, /*global_heads=*/4, 3, "source");
  std::vector<WorkerCacheLayoutManifest> destinations =
      make_instance(/*tp_size=*/2, /*global_heads=*/4, 17, "destination");
  for (WorkerCacheLayoutManifest& source : sources) {
    append_tp1_spec_tensor(&source, /*global_heads=*/4, /*buffer_id=*/30);
  }
  for (WorkerCacheLayoutManifest& destination : destinations) {
    append_tp1_spec_tensor(&destination, /*global_heads=*/4, /*buffer_id=*/40);
  }
  ReshardPlanner planner;

  ASSERT_TRUE(
      planner.validate_destination_coverage(sources, destinations[1]).ok());
  ReshardPlanTemplate source_zero_plan;
  ReshardPlanTemplate source_one_plan;
  ASSERT_TRUE(
      planner
          .build_outgoing_plan(sources[0], destinations[1], &source_zero_plan)
          .ok());
  ASSERT_TRUE(
      planner.build_outgoing_plan(sources[1], destinations[1], &source_one_plan)
          .ok());
  EXPECT_TRUE(std::any_of(source_zero_plan.regions.begin(),
                          source_zero_plan.regions.end(),
                          [](const StridedRegionTemplate& region) {
                            return region.cache_namespace ==
                                   CacheNamespace::SPEC_DRAFT;
                          }));
  EXPECT_FALSE(std::any_of(source_one_plan.regions.begin(),
                           source_one_plan.regions.end(),
                           [](const StridedRegionTemplate& region) {
                             return region.cache_namespace ==
                                    CacheNamespace::SPEC_DRAFT;
                           }));
  EXPECT_TRUE(std::any_of(source_one_plan.regions.begin(),
                          source_one_plan.regions.end(),
                          [](const StridedRegionTemplate& region) {
                            return region.cache_namespace ==
                                   CacheNamespace::MAIN;
                          }));
}

TEST(ReshardPlannerTest, RejectsIncompleteSourceWorkerSet) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/2, /*global_heads=*/2, 3, "source");
  sources.pop_back();
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 2, 17, "destination");

  const Status status =
      ReshardPlanner().validate_destination_coverage(sources, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("incomplete"), std::string::npos);
}

TEST(ReshardPlannerTest, RejectsNonDivisibleCpAndKvSplitSizes) {
  const std::vector<WorkerCacheLayoutManifest> sources = make_cp_instance(
      /*cp_size=*/3,
      /*kv_split_size=*/2,
      /*tp_size=*/1,
      /*global_heads=*/1,
      /*first_buffer_id=*/3,
      "source");
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");

  const Status status =
      ReshardPlanner().validate_destination_coverage(sources, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("divisible"), std::string::npos);
}

TEST(ReshardPlannerTest, RejectsDuplicateSourceRank) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/2, /*global_heads=*/2, 3, "source");
  sources[1].coordinates.tp_rank = 0;
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 2, 17, "destination");

  const Status status =
      ReshardPlanner().validate_destination_coverage(sources, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("duplicate rank"), std::string::npos);
}

TEST(ReshardPlannerTest, RejectsSourceGenerationMismatch) {
  std::vector<WorkerCacheLayoutManifest> sources =
      make_instance(/*tp_size=*/2, /*global_heads=*/2, 3, "source");
  sources[1].layout_generation = 2;
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 2, 17, "destination");

  const Status status =
      ReshardPlanner().validate_destination_coverage(sources, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("disagree"), std::string::npos);
}

TEST(ReshardPlannerTest, KeepsCacheNamespacesIsolated) {
  WorkerCacheLayoutManifest source = make_head_manifest(0, 1, 1, 3, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  source.tensors[0].cache_namespace = CacheNamespace::SPEC_DRAFT;
  destination.tensors[0].cache_namespace = CacheNamespace::SPEC_DRAFT;
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = 7;
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  RequestRegionBinder binder;
  std::vector<ByteRegion> regions;

  ASSERT_TRUE(binder
                  .bind(plan,
                        {mapping},
                        CacheNamespace::MAIN,
                        /*layer_id=*/0,
                        &regions)
                  .ok());
  EXPECT_TRUE(regions.empty());
  ASSERT_TRUE(binder
                  .bind(plan,
                        {mapping},
                        CacheNamespace::SPEC_DRAFT,
                        /*layer_id=*/0,
                        &regions)
                  .ok());
  EXPECT_FALSE(regions.empty());
}

TEST(ReshardPlannerTest, SupportsSequenceScopedResources) {
  WorkerCacheLayoutManifest source = make_head_manifest(0, 1, 1, 3, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  source.tensors[0].shard.resource_scope = CacheResourceScope::SEQUENCE;
  destination.tensors[0].shard.resource_scope = CacheResourceScope::SEQUENCE;
  ReshardPlanTemplate plan;

  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = 7;
  mapping.local_ids = {3};
  mapping.remote_ids = {1};
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind(plan,
                        {mapping},
                        CacheNamespace::MAIN,
                        /*layer_id=*/0,
                        &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 1U);
  EXPECT_EQ(regions[0].local_offset, 3 * kTokenCount);
  EXPECT_EQ(regions[0].remote_offset, kTokenCount);
  EXPECT_EQ(regions[0].length, kTokenCount);
}

TEST(ReshardPlannerTest, SupportsCompositeDescriptors) {
  WorkerCacheLayoutManifest source = make_head_manifest(0, 1, 1, 3, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  for (WorkerCacheLayoutManifest* manifest : {&source, &destination}) {
    LogicalShardDescriptor& shard = manifest->tensors[0].shard;
    shard.kind = LogicalShardKind::COMPOSITE;
    shard.spans.clear();
    LogicalSpan prefix;
    prefix.logical_tensor = "composite_prefix";
    prefix.bytes_per_region = 1;
    shard.spans.emplace_back(prefix);
    LogicalSpan suffix;
    suffix.logical_tensor = "composite_suffix";
    suffix.physical_offset_bytes = 1;
    suffix.bytes_per_region = kTokenCount - 1;
    shard.spans.emplace_back(suffix);
  }
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = 7;
  mapping.local_ids = {0};
  mapping.remote_ids = {0};
  std::vector<ByteRegion> regions;

  ASSERT_TRUE(RequestRegionBinder()
                  .bind(plan,
                        {mapping},
                        CacheNamespace::MAIN,
                        /*layer_id=*/0,
                        &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 2U);
  EXPECT_EQ(regions[0].length + regions[1].length, kTokenCount);
}

WorkerCacheLayoutManifest make_pinned_mla_manifest(const std::string& addr) {
  auto worker = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {true}, addr);
  worker.schema_version = kCacheLayoutSchemaVersion;
  worker.layout_family += kVirtualPageRangeSuffix;
  auto& partition = worker.partitions[CacheNamespace::MAIN];
  partition.mla = true;
  auto& layer = partition.layers.emplace_back();
  layer.kv_source = 0;
  layer.owns_index = true;
  layer.topk_source = 0;
  for (auto& tensor : worker.tensors) {
    tensor.group_id = cache_group_id(BlockType::KV);
  }
  return worker;
}

WorkerCacheLayoutManifest make_source_partition_manifest(bool paged) {
  auto worker = make_head_manifest(/*tp_rank=*/0,
                                   /*tp_size=*/2,
                                   /*global_heads=*/1,
                                   /*buffer_id=*/0,
                                   "prefill");
  worker.schema_version = kCacheLayoutSchemaVersion;
  worker.layout_family = kSourcePartitionFamily;
  if (paged) {
    worker.layout_family += kVirtualPageRangeSuffix;
  }
  auto& partition = worker.partitions[CacheNamespace::MAIN];
  partition.sliding_window = 3;
  partition.prefix_checkpoint_ratio = 2;
  partition.layers.resize(3);
  auto& c1 = partition.layers[0];
  c1.kv_source = 0;
  c1.topk_source = 0;
  c1.history_ratio = 1;
  c1.owns_index = true;
  auto& reuse = partition.layers[1];
  reuse.kv_source = 0;
  reuse.topk_source = 1;
  reuse.reindex = true;
  auto& c2 = partition.layers[2];
  c2.kv_source = 2;
  c2.topk_source = 2;
  c2.history_ratio = 2;
  c2.owns_index = true;

  using Role = KVCacheTensorRole;
  worker.tensors.clear();
  worker.tensors.reserve(9);
  const auto add = [&](int64_t layer, BlockType pool, Role role) {
    const bool state = role == Role::KV_STATE || role == Role::SCORE_STATE;
    CacheTensorManifest tensor;
    tensor.layer_id = layer;
    tensor.group_id = cache_group_id(pool);
    tensor.role = static_cast<Role::Value>(role);
    tensor.scalar_type = state ? 6 : 15;
    tensor.element_bytes = state ? 4 : 2;
    tensor.shape = {kResourceCount, kTokenCount, 1};
    tensor.stride = {kTokenCount, 1, 1};
    tensor.contiguous = true;
    tensor.resource_count = kResourceCount;
    tensor.resource_stride_bytes = kTokenCount * tensor.element_bytes;
    tensor.block_token_capacity = kTokenCount;
    tensor.explicit_resource_offsets = paged;
    tensor.mooncake_buffer_id =
        paged ? 0 : static_cast<int64_t>(worker.tensors.size());
    tensor.buffer_bytes =
        paged ? 256 : kResourceCount * tensor.resource_stride_bytes;
    auto& span = tensor.shard.spans.emplace_back();
    span.logical_tensor = role.to_string();
    span.bytes_per_region = tensor.resource_stride_bytes;
    worker.tensors.emplace_back(std::move(tensor));
  };
  add(/*layer=*/0, BlockType::SWA, Role::WINDOW);
  add(/*layer=*/0, BlockType::C1, Role::KEY);
  add(/*layer=*/0, BlockType::C1, Role::INDEX);
  add(/*layer=*/1, BlockType::SWA, Role::WINDOW);
  add(/*layer=*/2, BlockType::SWA, Role::WINDOW);
  add(/*layer=*/2, BlockType::C2, Role::KEY);
  add(/*layer=*/2, BlockType::C2, Role::INDEX);
  add(/*layer=*/2, BlockType::SWA, Role::KV_STATE);
  add(/*layer=*/2, BlockType::SWA, Role::SCORE_STATE);
  return worker;
}

TEST(RequestRegionBinderTest, NativePullBindsPhysicalSourceBuffersByRole) {
  auto source = make_source_partition_manifest(/*paged=*/false);
  source.coordinates.tp_rank = 1;
  auto destination = source;
  destination.addr = "decode";
  std::reverse(destination.tensors.begin(), destination.tensors.end());
  for (auto& tensor : destination.tensors) {
    tensor.mooncake_buffer_id += 10;
  }

  ReshardPlanTemplate plan;
  const Status status =
      ReshardPlanner().build_native_pull_plan(destination, source, &plan);
  ASSERT_TRUE(status.ok()) << status.message();
  const std::vector<KVTransferMapping> mappings = {
      {cache_group_id(BlockType::C1), {3, 1}, {1, 0}},
      {cache_group_id(BlockType::C2), {0}, {1}},
      {cache_group_id(BlockType::SWA), {2}, {3}}};
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind(plan,
                        mappings,
                        CacheNamespace::MAIN,
                        /*layer_id=*/-1,
                        &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 11U);
  // The reindex layer has one window. Both compressor tensors follow the SWA
  // block, independent of the C2 history IDs.
  for (const auto& region : regions) {
    EXPECT_EQ(region.local_buffer_id, region.remote_buffer_id + 10);
    if (region.remote_buffer_id == 3) {
      EXPECT_EQ(region.local_offset, 12U);
      EXPECT_EQ(region.remote_offset, 18U);
    } else if (region.remote_buffer_id >= 7) {
      EXPECT_EQ(region.local_offset, 24U);
      EXPECT_EQ(region.remote_offset, 36U);
      EXPECT_EQ(region.length, 12U);
    }
  }
}

TEST(RequestRegionBinderTest, PushBindsReplicatedSourcePartitionsAcrossTp) {
  using Role = KVCacheTensorRole;
  const auto source = make_source_partition_manifest(/*paged=*/true);
  auto replica = source;
  replica.coordinates.tp_rank = 1;
  auto destination = source;
  destination.addr = "decode";
  destination.coordinates.tp_size = 4;
  destination.coordinates.tp_rank = 3;
  ReshardPlanner planner;
  std::vector<size_t> selected;
  const Status status =
      planner.select_sources({source, replica}, destination, &selected);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(selected, std::vector<size_t>({0}));
  ReshardPlanTemplate plan;
  ASSERT_TRUE(planner.build_outgoing_plan(source, destination, &plan).ok());

  // This chunk has no new C1 blocks. Its window still changes on every layer.
  constexpr int32_t kWindow = cache_group_id(BlockType::SWA);
  constexpr int32_t kHistory = cache_group_id(BlockType::C2);
  std::vector<KVTransferMapping> mappings = {
      {kHistory, {0}, {1}},
      {kWindow, {2}, {3}},
      {cache_group_id(BlockType::C1), {}, {}}};
  PinnedKVPartitions local;
  local.tensors = {{kWindow, 0, Role::WINDOW, {{{0, 6}}}},
                   {kWindow, 1, Role::WINDOW, {{{8, 6}}}},
                   {kWindow, 2, Role::WINDOW, {{{16, 6}}}},
                   {kHistory, 2, Role::KEY, {{{24, 6}}}},
                   {kHistory, 2, Role::INDEX, {{{32, 6}}}},
                   {kWindow, 2, Role::KV_STATE, {{{48, 12}}}},
                   {kWindow, 2, Role::SCORE_STATE, {{{76, 4}, {96, 8}}}}};
  auto remote = local;
  std::reverse(remote.tensors.begin(), remote.tensors.end());
  remote.tensors.front().blocks = {{{120, 8}, {64, 4}}};
  std::vector<std::vector<ByteRegion>> layers;
  const auto bind = [&] {
    layers.resize(3);
    return RequestRegionBinder().bind_partition_ranges(
        plan, mappings, local, remote, &layers);
  };
  ASSERT_TRUE(bind().ok());
  ASSERT_EQ(layers.size(), 3U);
  ASSERT_EQ(layers[0].size(), 1U);
  ASSERT_EQ(layers[1].size(), 1U);
  EXPECT_EQ(layers[1].front().remote_offset, 8U);
  std::array<uint8_t, 128> prefill{};
  std::array<uint8_t, 128> decode{};
  for (size_t i = 0; i < prefill.size(); ++i) {
    prefill[i] = static_cast<uint8_t>(i);
  }
  for (const auto& region : layers[2]) {
    ASSERT_LE(region.local_offset + region.length, prefill.size());
    ASSERT_LE(region.remote_offset + region.length, decode.size());
    std::memcpy(decode.data() + region.remote_offset,
                prefill.data() + region.local_offset,
                region.length);
  }
  EXPECT_EQ(decode[24], 24);
  EXPECT_EQ(decode[32], 32);
  EXPECT_EQ(decode[59], 59);
  EXPECT_EQ(decode[120], 76);
  EXPECT_EQ(decode[127], 99);
  EXPECT_EQ(decode[64], 100);
  EXPECT_EQ(decode[67], 103);
  EXPECT_EQ(decode[68], 0);

  remote.tensors.front().blocks.front().back().bytes = 3;
  EXPECT_FALSE(bind().ok());
  EXPECT_TRUE(layers.empty());
  remote.tensors.front() = remote.tensors.back();
  EXPECT_FALSE(bind().ok());
  remote.tensors.erase(remote.tensors.begin());
  EXPECT_FALSE(bind().ok());
  EXPECT_TRUE(layers.empty());
}

TEST(RequestRegionBinderTest, NativePullSplitsAtBothPinnedPageBoundaries) {
  const auto source = make_pinned_mla_manifest("source");
  auto destination = make_pinned_mla_manifest("destination");
  destination.layout_family = "mla_virtual_memory_v2";
  ReshardPlanTemplate plan;
  ReshardPlanner planner;
  EXPECT_FALSE(planner.build_native_pull_plan(destination, source, &plan).ok());
  destination.layout_family = source.layout_family;
  const Status status =
      planner.build_native_pull_plan(destination, source, &plan);
  ASSERT_TRUE(status.ok()) << status.message();

  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  PinnedKVBlocks local;
  PinnedKVBlocks remote;
  VmmKVBlockRanges dst;
  dst.key = {{28, 4}, {8, 8}};
  dst.value = {{40, 6}};
  dst.index = {{48, 3}};
  local.layers = {{dst}};
  VmmKVBlockRanges src;
  src.key = {{14, 2}, {0, 8}, {24, 2}};
  src.value = {{39, 1}, {32, 5}};
  src.index = {{53, 3}};
  remote.layers = {{src}};
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind_page_ranges(plan,
                                    mapping,
                                    local,
                                    remote,
                                    /*layer_id=*/0,
                                    &regions)
                  .ok());
  const std::array<ByteRegion, 7> expected = {{{0, 28, 0, 14, 2},
                                               {0, 30, 0, 0, 2},
                                               {0, 8, 0, 2, 6},
                                               {0, 14, 0, 24, 2},
                                               {0, 40, 0, 39, 1},
                                               {0, 41, 0, 32, 5},
                                               {0, 48, 0, 53, 3}}};
  ASSERT_EQ(regions.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(regions[i].local_buffer_id, 0U);
    EXPECT_EQ(regions[i].remote_buffer_id, 0U);
    EXPECT_EQ(regions[i].local_offset, expected[i].local_offset);
    EXPECT_EQ(regions[i].remote_offset, expected[i].remote_offset);
    EXPECT_EQ(regions[i].length, expected[i].length);
  }
}

TEST(RequestRegionBinderTest, PushReshardsOnlyOwnedHeadsAcrossPinnedPages) {
  auto source = make_head_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/1,
      /*global_heads=*/4,
      /*buffer_id=*/0,
      "source");
  auto destination = make_head_manifest(
      /*tp_rank=*/1,
      /*tp_size=*/2,
      /*global_heads=*/4,
      /*buffer_id=*/0,
      "destination");
  for (auto* worker : {&source, &destination}) {
    worker->schema_version = kCacheLayoutSchemaVersion;
    worker->partitions[CacheNamespace::MAIN].layers.emplace_back().kv_source =
        0;
    worker->layout_family += kVirtualPageRangeSuffix;
    worker->tensors.front().group_id = cache_group_id(BlockType::KV);
    worker->tensors.front().explicit_resource_offsets = true;
    worker->tensors.front().buffer_bytes = 64;
  }
  ReshardPlanTemplate plan;
  const Status status =
      ReshardPlanner().build_outgoing_plan(source, destination, &plan);
  ASSERT_TRUE(status.ok()) << status.message();
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {0};
  mapping.remote_ids = {3};
  PinnedKVBlocks local;
  PinnedKVBlocks remote;
  VmmKVBlockRanges src;
  src.key = {{13, 3}, {32, 8}, {0, 1}};
  local.layers = {{src}};
  VmmKVBlockRanges dst;
  dst.key = {{14, 2}, {0, 4}};
  remote.layers = {{dst}};
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind_page_ranges(plan,
                                    mapping,
                                    local,
                                    remote,
                                    /*layer_id=*/0,
                                    &regions)
                  .ok());

  // Each token has four heads on P. Rank one on D consumes the last two.
  std::array<uint8_t, 64> prefill{};
  std::array<uint8_t, 64> decode{};
  prefill[15] = 3;
  prefill[32] = 4;
  prefill[35] = 7;
  prefill[36] = 8;
  prefill[39] = 11;
  prefill[0] = 12;
  decode.fill(255);
  for (const auto& region : regions) {
    ASSERT_LE(region.local_offset + region.length, prefill.size());
    ASSERT_LE(region.remote_offset + region.length, decode.size());
    std::memcpy(decode.data() + region.remote_offset,
                prefill.data() + region.local_offset,
                region.length);
  }
  std::array<uint8_t, 64> expected{};
  expected.fill(255);
  expected[14] = 3;
  expected[15] = 4;
  expected[0] = 7;
  expected[1] = 8;
  expected[2] = 11;
  expected[3] = 12;
  EXPECT_EQ(decode, expected);
}

TEST(RequestRegionBinderTest, InvalidPinnedPageDoesNotPublishPartialRegions) {
  const auto source = make_pinned_mla_manifest("source");
  const auto destination = make_pinned_mla_manifest("destination");
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  PinnedKVBlocks local;
  VmmKVBlockRanges block;
  block.key = {{0, 12}};
  block.value = {{16, 6}};
  block.index = {{32, 3}};
  local.layers = {{block}};
  PinnedKVBlocks remote = local;
  std::vector<ByteRegion> regions;
  const auto bind = [&] {
    return RequestRegionBinder().bind_page_ranges(
        plan, mapping, local, remote, /*layer_id=*/0, &regions);
  };
  ASSERT_TRUE(bind().ok());
  ASSERT_FALSE(regions.empty());
  auto& index = remote.layers.front().front().index;
  index.clear();
  EXPECT_FALSE(bind().ok());
  EXPECT_TRUE(regions.empty());
  index = {{32, 2}};
  EXPECT_FALSE(bind().ok());
  index = {{32, 4}};
  EXPECT_FALSE(bind().ok());
  index = {{32, 0}, {64, 3}};
  EXPECT_FALSE(bind().ok());
  index = {{4094, 3}};
  EXPECT_FALSE(bind().ok());
  index = {{std::numeric_limits<uint64_t>::max(), 3}};
  EXPECT_FALSE(bind().ok());
  index = block.index;
  mapping.local_ids.front() = kResourceCount;
  EXPECT_FALSE(bind().ok());
  mapping.local_ids.front() = 1;
  remote.layers.front().clear();
  EXPECT_FALSE(bind().ok());
  EXPECT_TRUE(regions.empty());
}

TEST(RequestRegionBinderTest, BindsExplicitVirtualMemoryResourceOffsets) {
  WorkerCacheLayoutManifest source = make_head_manifest(0, 1, 1, 0, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 0, "destination");
  source.tensors[0].explicit_resource_offsets = true;
  source.tensors[0].buffer_bytes = 1024;
  destination.tensors[0].explicit_resource_offsets = true;
  destination.tensors[0].buffer_bytes = 1024;
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  ExplicitResourceMapping mapping;
  mapping.group_id = 7;
  mapping.role = source.tensors[0].role;
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  mapping.local_offsets = {100};
  mapping.remote_offsets = {500};
  std::vector<ByteRegion> regions;

  ASSERT_TRUE(RequestRegionBinder()
                  .bind_explicit(plan,
                                 {mapping},
                                 CacheNamespace::MAIN,
                                 /*layer_id=*/0,
                                 &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 1U);
  EXPECT_EQ(regions[0].local_buffer_id, 0U);
  EXPECT_EQ(regions[0].remote_buffer_id, 0U);
  EXPECT_EQ(regions[0].local_offset, 100U);
  EXPECT_EQ(regions[0].remote_offset, 500U);
  EXPECT_EQ(regions[0].length, kTokenCount);
}

TEST(RequestRegionBinderTest,
     BindsUnequalVirtualMlaRolesAtIndependentPhysicalOffsets) {
  const WorkerCacheLayoutManifest source = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {true, false}, "source");
  const WorkerCacheLayoutManifest destination = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {true, false}, "destination");
  ReshardPlanTemplate plan;
  ASSERT_TRUE(ReshardPlanner()
                  .validate_destination_coverage({source}, destination)
                  .ok());
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  std::vector<ByteRegion> regions;

  ASSERT_TRUE(RequestRegionBinder()
                  .bind_explicit(plan,
                                 make_virtual_mla_mappings(),
                                 CacheNamespace::MAIN,
                                 /*layer_id=*/0,
                                 &regions)
                  .ok());

  ASSERT_EQ(regions.size(), 3U);
  std::sort(regions.begin(),
            regions.end(),
            [](const ByteRegion& lhs, const ByteRegion& rhs) {
              return lhs.local_offset < rhs.local_offset;
            });
  for (size_t role = 0; role < regions.size(); ++role) {
    const ByteRegion& region = regions[role];
    EXPECT_EQ(region.local_buffer_id, 0U);
    EXPECT_EQ(region.remote_buffer_id, 0U);
    EXPECT_EQ(region.local_offset, 100 + role * 100);
    EXPECT_EQ(region.remote_offset, 600 + role * 100);
    EXPECT_EQ(region.length, kTokenCount * (4U >> role));
  }
}

TEST(ReshardPlannerTest, SelectsSparseVirtualIndexOwnerAcrossLayers) {
  const std::vector<WorkerCacheLayoutManifest> sources = {
      make_virtual_mla_manifest(
          /*tp_rank=*/0, /*tp_size=*/2, {false, false}, "source0"),
      make_virtual_mla_manifest(
          /*tp_rank=*/1, /*tp_size=*/2, {false, true}, "source1")};
  const WorkerCacheLayoutManifest destination = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {false, true}, "destination");
  ReshardPlanner planner;
  std::vector<size_t> selected;
  ASSERT_TRUE(planner.select_sources(sources, destination, &selected).ok());
  EXPECT_EQ(selected, std::vector<size_t>({0, 1}));

  for (size_t rank : selected) {
    ReshardPlanTemplate plan;
    ASSERT_TRUE(
        planner.build_outgoing_plan(sources[rank], destination, &plan).ok());
    for (int64_t layer = 0; layer < 2; ++layer) {
      std::vector<ExplicitResourceMapping> mappings =
          make_virtual_mla_mappings();
      mappings.resize(layer == 0 ? 2 : 3);
      std::vector<ByteRegion> regions;
      ASSERT_TRUE(RequestRegionBinder()
                      .bind_explicit(
                          plan, mappings, CacheNamespace::MAIN, layer, &regions)
                      .ok());
      const size_t expected_count = rank == 0 ? 2 : static_cast<size_t>(layer);
      ASSERT_EQ(regions.size(), expected_count);
      for (size_t index = 0; index < regions.size(); ++index) {
        const size_t role = rank == 0 ? index : 2;
        EXPECT_EQ(regions[index].local_offset, 100 + role * 100);
        EXPECT_EQ(regions[index].remote_offset, 600 + role * 100);
        EXPECT_EQ(regions[index].length, kTokenCount * (4U >> role));
      }
    }
  }
}

TEST(RequestRegionBinderTest, RejectsVirtualMlaRequestMissingIndexMapping) {
  const WorkerCacheLayoutManifest source = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {true, false}, "source");
  const WorkerCacheLayoutManifest destination = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {true, false}, "destination");
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  std::vector<ExplicitResourceMapping> mappings = make_virtual_mla_mappings();
  mappings.pop_back();
  std::vector<ByteRegion> regions(1);

  const Status status = RequestRegionBinder().bind_explicit(
      plan, mappings, CacheNamespace::MAIN, /*layer_id=*/0, &regions);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("missing an explicit cache tensor mapping"),
            std::string::npos);
  EXPECT_TRUE(regions.empty());
}

TEST(ReshardPlannerTest, RejectsVirtualMlaDestinationIndexWithoutSourceOwner) {
  const WorkerCacheLayoutManifest source = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {false, false}, "source");
  const WorkerCacheLayoutManifest destination = make_virtual_mla_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, {false, true}, "destination");

  const Status status =
      ReshardPlanner().validate_destination_coverage({source}, destination);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("no source writer"), std::string::npos);
}

TEST(ReshardPlannerTest, NativePullCopiesAllMlaRolesOnNonOwnerRank) {
  const WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  ReshardPlanTemplate outgoing_plan;
  ASSERT_TRUE(ReshardPlanner()
                  .build_outgoing_plan(source, destination, &outgoing_plan)
                  .ok());
  ASSERT_TRUE(outgoing_plan.regions.empty());
  ReshardPlanTemplate plan;

  const Status status =
      ReshardPlanner().build_native_pull_plan(destination, source, &plan);

  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(plan.source_incarnation, source.incarnation_id);
  EXPECT_EQ(plan.destination_incarnation, destination.incarnation_id);
  EXPECT_EQ(plan.source_layout_generation, source.layout_generation);
  EXPECT_EQ(plan.destination_layout_generation, destination.layout_generation);
  EXPECT_EQ(plan.destination_addr, destination.addr);
  EXPECT_EQ(plan.source_coordinates.tp_rank, 1);
  EXPECT_EQ(plan.destination_coordinates.tp_rank, 1);
  ASSERT_EQ(plan.regions.size(), 8U);
  for (size_t index = 0; index < plan.regions.size(); ++index) {
    const StridedRegionTemplate& region = plan.regions[index];
    const CacheTensorManifest& tensor = destination.tensors[index];
    EXPECT_EQ(region.layer_id, tensor.layer_id);
    EXPECT_EQ(region.role, tensor.role);
    EXPECT_EQ(region.local_buffer_id, 3U);
    EXPECT_EQ(region.remote_buffer_id, 7U);
    EXPECT_EQ(region.bytes_per_region, tensor.resource_stride_bytes);
    EXPECT_EQ(region.repeat_count, 1U);
    EXPECT_EQ(region.local_resource_stride, tensor.resource_stride_bytes);
    EXPECT_EQ(region.remote_resource_stride, tensor.resource_stride_bytes);
    EXPECT_TRUE(region.local_explicit_resource_offsets);
    EXPECT_TRUE(region.remote_explicit_resource_offsets);
  }
}

TEST(RequestRegionBinderTest, NativePullReadsIndependentMlaRoleOffsets) {
  const WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
  const std::vector<ExplicitResourceMapping> mappings =
      make_native_pull_mla_mappings();
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind_explicit(plan,
                                 mappings,
                                 CacheNamespace::MAIN,
                                 /*layer_id=*/0,
                                 &regions)
                  .ok());
  ASSERT_EQ(regions.size(), 3U);
  std::vector<uint8_t> remote(65536, 0);
  std::vector<uint8_t> local(65536, 0);
  for (size_t role = 0; role < mappings.size(); ++role) {
    const uint64_t offset = mappings[role].remote_offsets[0];
    const uint64_t bytes = source.tensors[role].resource_stride_bytes;
    std::fill_n(remote.begin() + offset, bytes, static_cast<uint8_t>(role + 1));
  }
  for (const ByteRegion& region : regions) {
    EXPECT_EQ(region.local_buffer_id, 3U);
    EXPECT_EQ(region.remote_buffer_id, 7U);
    std::memcpy(local.data() + region.local_offset,
                remote.data() + region.remote_offset,
                region.length);
  }
  for (size_t role = 0; role < mappings.size(); ++role) {
    const uint64_t offset = mappings[role].local_offsets[0];
    const uint64_t bytes = destination.tensors[role].resource_stride_bytes;
    EXPECT_TRUE(std::all_of(local.begin() + offset,
                            local.begin() + offset + bytes,
                            [role](uint8_t value) {
                              return value == static_cast<uint8_t>(role + 1);
                            }));
    EXPECT_EQ(local[offset - 1], 0);
    EXPECT_EQ(local[offset + bytes], 0);
  }
  ASSERT_TRUE(RequestRegionBinder()
                  .bind_explicit(plan,
                                 mappings,
                                 CacheNamespace::MAIN,
                                 /*layer_id=*/1,
                                 &regions)
                  .ok());
  EXPECT_EQ(regions.size(), 2U);
}

TEST(ReshardPlannerTest, NativePullAllowsDifferentResourceCountsAndDpRanks) {
  WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7, /*resource_count=*/4);
  WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3, /*resource_count=*/2);
  source.coordinates.dp_size = 2;
  destination.coordinates.dp_size = 2;
  destination.coordinates.dp_rank = 1;
  ReshardPlanTemplate plan;

  ASSERT_TRUE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
  for (const StridedRegionTemplate& region : plan.regions) {
    EXPECT_EQ(region.local_resource_count, 2U);
    EXPECT_EQ(region.remote_resource_count, 4U);
  }
  std::vector<ExplicitResourceMapping> mappings =
      make_native_pull_mla_mappings();
  for (ExplicitResourceMapping& mapping : mappings) {
    mapping.local_ids = {1};
    mapping.remote_ids = {3};
  }
  std::vector<ByteRegion> regions;
  ASSERT_TRUE(RequestRegionBinder()
                  .bind_explicit(plan,
                                 mappings,
                                 CacheNamespace::MAIN,
                                 /*layer_id=*/0,
                                 &regions)
                  .ok());
  EXPECT_EQ(regions.size(), 3U);
  mappings[0].local_ids = {2};
  EXPECT_FALSE(RequestRegionBinder()
                   .bind_explicit(plan,
                                  mappings,
                                  CacheNamespace::MAIN,
                                  /*layer_id=*/0,
                                  &regions)
                   .ok());
  EXPECT_TRUE(regions.empty());
}

TEST(ReshardPlannerTest, NativePullRejectsMissingOrDifferentSparseRoles) {
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  ReshardPlanTemplate plan;
  source.tensors.pop_back();
  EXPECT_FALSE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
  source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  source.tensors[2].layer_id = 1;
  ASSERT_TRUE(validate_worker_cache_layout(source).ok());
  EXPECT_FALSE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
}

TEST(ReshardPlannerTest, NativePullRejectsOwnershipAndLogicalShardMismatch) {
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  ReshardPlanTemplate plan;
  source.tensors[0].shard.spans[0].owner_tp_rank = 1;
  ASSERT_TRUE(validate_worker_cache_layout(source).ok());
  EXPECT_FALSE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
  source.tensors[0].shard.spans[0].owner_tp_rank = 0;
  source.tensors[0].shard.spans[0].logical_offset_bytes = 2;
  ASSERT_TRUE(validate_worker_cache_layout(source).ok());
  EXPECT_FALSE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
}

TEST(ReshardPlannerTest, NativePullRejectsDtypeAndResourceGeometryMismatch) {
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  ReshardPlanTemplate plan;
  source.tensors[0].scalar_type = 5;
  ASSERT_TRUE(validate_worker_cache_layout(source).ok());
  EXPECT_FALSE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
  source.tensors[0].scalar_type = destination.tensors[0].scalar_type;
  source.tensors[0].shape = {4, 6, 256};
  source.tensors[0].stride = {1536, 256, 1};
  ASSERT_TRUE(validate_worker_cache_layout(source).ok());
  EXPECT_FALSE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
}

TEST(ReshardPlannerTest, NativePullRejectsIncompatibleLayoutIdentity) {
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  const WorkerCacheLayoutManifest original_source =
      make_native_pull_mla_manifest(
          /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  ReshardPlanTemplate plan;
  for (int32_t field = 0; field < 4; ++field) {
    WorkerCacheLayoutManifest source = original_source;
    switch (field) {
      case 0:
        source.schema_version += 1;
        break;
      case 1:
        source.fingerprint.append("-different");
        break;
      case 2:
        source.backend.append("-different");
        break;
      case 3:
        source.layout_family.append("-different");
        break;
    }
    EXPECT_FALSE(ReshardPlanner()
                     .build_native_pull_plan(destination, source, &plan)
                     .ok())
        << field;
  }
}

TEST(ReshardPlannerTest, NativePullRejectsTopologyMismatch) {
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  const WorkerCacheLayoutManifest original_source =
      make_native_pull_mla_manifest(
          /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  ReshardPlanTemplate plan;
  for (int32_t field = 0; field < 5; ++field) {
    WorkerCacheLayoutManifest source = original_source;
    switch (field) {
      case 0:
        source.coordinates.dp_size = 2;
        break;
      case 1:
        source.coordinates.tp_size = 4;
        break;
      case 2:
        source.coordinates.tp_rank = 0;
        break;
      case 3:
        source.coordinates.cp_size = 2;
        source.coordinates.cp_rank = 1;
        break;
      case 4:
        source.coordinates.kv_split_size = 2;
        source.coordinates.kv_split_rank = 1;
        break;
    }
    ASSERT_TRUE(validate_worker_cache_layout(source).ok());
    EXPECT_FALSE(ReshardPlanner()
                     .build_native_pull_plan(destination, source, &plan)
                     .ok())
        << field;
  }
}

TEST(ReshardPlannerTest, NativePullRejectsUnsupportedTensorSemantics) {
  const WorkerCacheLayoutManifest original_destination =
      make_native_pull_mla_manifest(/*tp_rank=*/1, "decode", /*buffer_id=*/3);
  const WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  ReshardPlanTemplate plan;
  for (int32_t field = 0; field < 5; ++field) {
    WorkerCacheLayoutManifest destination = original_destination;
    CacheTensorManifest& tensor = destination.tensors[0];
    switch (field) {
      case 0:
        tensor.cache_namespace = CacheNamespace::SPEC_DRAFT;
        break;
      case 1:
        tensor.group_id += 1;
        break;
      case 2:
        tensor.explicit_resource_offsets = false;
        break;
      case 3:
        tensor.shard.resource_scope = CacheResourceScope::SEQUENCE;
        break;
      case 4:
        tensor.role = KVCacheTensorRole::SSM;
        break;
    }
    ASSERT_TRUE(validate_worker_cache_layout(destination).ok());
    EXPECT_FALSE(ReshardPlanner()
                     .build_native_pull_plan(destination, source, &plan)
                     .ok())
        << field;
  }
}

TEST(RequestRegionBinderTest,
     NativePullRejectsUnmappedAndOutOfBoundsResources) {
  const WorkerCacheLayoutManifest source = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "prefill", /*buffer_id=*/7);
  const WorkerCacheLayoutManifest destination = make_native_pull_mla_manifest(
      /*tp_rank=*/1, "decode", /*buffer_id=*/3);
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_native_pull_plan(destination, source, &plan).ok());
  std::vector<ExplicitResourceMapping> mappings =
      make_native_pull_mla_mappings();
  mappings.pop_back();
  std::vector<ByteRegion> regions;
  EXPECT_FALSE(RequestRegionBinder()
                   .bind_explicit(plan,
                                  mappings,
                                  CacheNamespace::MAIN,
                                  /*layer_id=*/0,
                                  &regions)
                   .ok());
  EXPECT_TRUE(regions.empty());
  for (bool invalid_local : {true, false}) {
    mappings = make_native_pull_mla_mappings();
    std::vector<uint64_t>& offsets =
        invalid_local ? mappings[0].local_offsets : mappings[0].remote_offsets;
    offsets[0] = 65535;
    EXPECT_FALSE(RequestRegionBinder()
                     .bind_explicit(plan,
                                    mappings,
                                    CacheNamespace::MAIN,
                                    /*layer_id=*/0,
                                    &regions)
                     .ok());
    EXPECT_TRUE(regions.empty());
  }
}

TEST(CacheLayoutTest, ManifestProtoRoundTripPreservesSparseVirtualMlaRoles) {
  const WorkerCacheLayoutManifest original = make_virtual_mla_manifest(
      /*tp_rank=*/1, /*tp_size=*/2, {false, true}, "source");
  proto::WorkerCacheLayoutManifest wire;
  cache_layout_to_proto(original, &wire);
  WorkerCacheLayoutManifest decoded;

  const Status status = cache_layout_from_proto(wire, &decoded);

  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(decoded.tensors.size(), 5U);
  for (size_t index = 0; index < original.tensors.size(); ++index) {
    const CacheTensorManifest& expected = original.tensors[index];
    const CacheTensorManifest& actual = decoded.tensors[index];
    EXPECT_EQ(actual.layer_id, expected.layer_id);
    EXPECT_EQ(actual.role, expected.role);
    EXPECT_EQ(actual.shape, expected.shape);
    EXPECT_EQ(actual.stride, expected.stride);
    EXPECT_EQ(actual.resource_stride_bytes, expected.resource_stride_bytes);
    EXPECT_EQ(actual.block_token_capacity, kTokenCount);
    EXPECT_TRUE(actual.explicit_resource_offsets);
    ASSERT_EQ(actual.shard.spans.size(), 1U);
    EXPECT_EQ(actual.shard.spans[0].logical_tensor,
              expected.shard.spans[0].logical_tensor);
    EXPECT_EQ(actual.shard.spans[0].bytes_per_region,
              expected.shard.spans[0].bytes_per_region);
    EXPECT_EQ(actual.shard.spans[0].owner_tp_rank,
              expected.shard.spans[0].owner_tp_rank);
  }
}

TEST(RequestRegionBinderTest, RejectsExplicitOffsetOutsideManifestBuffer) {
  WorkerCacheLayoutManifest source = make_head_manifest(0, 1, 1, 0, "source");
  WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 0, "destination");
  source.tensors[0].explicit_resource_offsets = true;
  source.tensors[0].buffer_bytes = 1024;
  destination.tensors[0].explicit_resource_offsets = true;
  destination.tensors[0].buffer_bytes = 1024;
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  ExplicitResourceMapping mapping;
  mapping.group_id = 7;
  mapping.role = source.tensors[0].role;
  mapping.local_ids = {0};
  mapping.remote_ids = {0};
  mapping.local_offsets = {1023};
  mapping.remote_offsets = {0};
  std::vector<ByteRegion> regions;

  const Status status = RequestRegionBinder().bind_explicit(
      plan, {mapping}, CacheNamespace::MAIN, /*layer_id=*/0, &regions);
  EXPECT_FALSE(status.ok());
  EXPECT_TRUE(regions.empty());
}

TEST(CacheLayoutTest, LegacyDefaultsCannotMaskMissingPartitionMetadata) {
  auto layout = make_head_manifest(0, 1, 1, 3, "source");
  layout.tensors.front().group_id = cache_group_id(BlockType::KV);
  proto::WorkerCacheLayoutManifest wire;
  cache_layout_to_proto(layout, &wire);
  wire.mutable_tensors(0)->clear_cache_namespace();
  wire.mutable_tensors(0)->clear_physical_rows_per_resource();
  WorkerCacheLayoutManifest decoded;
  ASSERT_TRUE(cache_layout_from_proto(wire, &decoded).ok());
  EXPECT_EQ(decoded.tensors.front().cache_namespace, CacheNamespace::MAIN);
  EXPECT_EQ(decoded.tensors.front().physical_rows_per_resource, 1U);

  layout.schema_version = kCacheLayoutSchemaVersion;
  layout.partitions[CacheNamespace::MAIN].layers.emplace_back().kv_source = 0;
  EXPECT_TRUE(layout.validate_peer(decoded).ok());
  layout.tensors.front().packing = CachePacking::NZ;
  EXPECT_FALSE(layout.select_version(kLegacyCacheLayoutSchemaVersion));
  EXPECT_FALSE(decoded.validate_peer(layout).ok());
  cache_layout_to_proto(layout, &wire);
  ASSERT_TRUE(cache_layout_from_proto(wire, &decoded).ok());
  EXPECT_EQ(decoded.tensors.front().packing, CachePacking::NZ);
  EXPECT_EQ(decoded.partitions, layout.partitions);

  auto incomplete = wire;
  incomplete.mutable_tensors(0)->clear_cache_namespace();
  EXPECT_FALSE(cache_layout_from_proto(incomplete, &decoded).ok());
  incomplete = wire;
  incomplete.mutable_tensors(0)->clear_physical_rows_per_resource();
  EXPECT_FALSE(cache_layout_from_proto(incomplete, &decoded).ok());
  incomplete = wire;
  incomplete.mutable_tensors(0)->clear_packing();
  EXPECT_FALSE(cache_layout_from_proto(incomplete, &decoded).ok());
  incomplete = wire;
  incomplete.set_schema_version(kLegacyCacheLayoutSchemaVersion);
  EXPECT_FALSE(cache_layout_from_proto(incomplete, &decoded).ok());
  incomplete = wire;
  incomplete.set_schema_version(99);
  EXPECT_FALSE(cache_layout_from_proto(incomplete, &decoded).ok());
  incomplete = wire;
  *incomplete.add_partitions() = wire.partitions(0);
  EXPECT_FALSE(cache_layout_from_proto(incomplete, &decoded).ok());
  auto* layer = wire.mutable_partitions(0)->mutable_layers(0);
  layer->GetReflection()->MutableUnknownFields(layer)->AddVarint(100, 1);
  EXPECT_FALSE(cache_layout_from_proto(wire, &decoded).ok());
}

TEST(ReshardPlannerTest,
     RejectsDifferentProducersWithIdenticalPhysicalStorage) {
  auto source = make_native_pull_mla_manifest(0, "source", 3);
  source.schema_version = kCacheLayoutSchemaVersion;
  auto& partition = source.partitions[CacheNamespace::MAIN];
  partition.checkpoint_id = "checkpoint-a";
  partition.mla = true;
  partition.kv_lora_rank = 512;
  partition.qk_rope_head_dim = 64;
  partition.layers.resize(3);
  for (int32_t id = 0; id < 3; ++id) {
    auto& layer = partition.layers[id];
    layer.kv_source = id;
    layer.owns_index = id != 1;
    layer.topk_source = id == 1 ? 0 : id;
  }
  for (auto& tensor : source.tensors) {
    tensor.group_id = cache_group_id(BlockType::KV);
  }
  proto::WorkerCacheLayoutManifest wire;
  cache_layout_to_proto(source, &wire);
  WorkerCacheLayoutManifest destination;
  ASSERT_TRUE(cache_layout_from_proto(wire, &destination).ok());
  ASSERT_EQ(destination.partitions, source.partitions);
  destination.addr = "destination";
  ReshardPlanner planner;
  ReshardPlanTemplate plan;
  ASSERT_TRUE(planner.build_native_pull_plan(destination, source, &plan).ok());
  ASSERT_FALSE(plan.regions.empty());

  auto& peer = destination.partitions.at(CacheNamespace::MAIN);
  peer.layers[1].topk_source.reset();
  EXPECT_FALSE(planner.build_native_pull_plan(destination, source, &plan).ok());
  EXPECT_TRUE(plan.regions.empty());
  peer = partition;
  ASSERT_TRUE(planner.build_outgoing_plan(source, destination, &plan).ok());
  ASSERT_FALSE(plan.regions.empty());
  peer.layers[1].kv_source = 0;
  EXPECT_FALSE(planner.build_outgoing_plan(source, destination, &plan).ok());
  EXPECT_TRUE(plan.regions.empty());
  peer = partition;
  peer.checkpoint_id = "checkpoint-b";
  EXPECT_FALSE(planner.build_outgoing_plan(source, destination, &plan).ok());
  peer = partition;
  peer.kv_lora_rank = 448;
  peer.qk_rope_head_dim = 128;
  EXPECT_FALSE(planner.build_outgoing_plan(source, destination, &plan).ok());
  peer = partition;
  destination.tensors.front().packing = CachePacking::NZ;
  EXPECT_FALSE(planner.build_outgoing_plan(source, destination, &plan).ok());
}

TEST(ReshardPlannerTest, NegotiatesCompactStateAcrossTpAndScratchRows) {
  auto source =
      make_ssm_manifest(0, 1, 4, 3, "source", /*checkpoint_stride=*/1);
  auto destination =
      make_ssm_manifest(0, 2, 4, 5, "destination", /*checkpoint_stride=*/3);
  for (auto* layout : {&source, &destination}) {
    layout->schema_version = kCacheLayoutSchemaVersion;
    layout->tensors.front().group_id = cache_group_id(BlockType::LINEAR);
    auto& partition = layout->partitions[CacheNamespace::MAIN];
    partition.layers.resize(1);
    partition.checkpoint_id = "checkpoint-a";
  }
  ReshardPlanner planner;
  std::vector<size_t> selected;
  ASSERT_TRUE(planner.select_sources({source}, destination, &selected).ok());
  ASSERT_EQ(selected.size(), 1U);
  destination.partitions.at(CacheNamespace::MAIN).checkpoint_id =
      "checkpoint-b";
  EXPECT_FALSE(planner.select_sources({source}, destination, &selected).ok());
  EXPECT_TRUE(selected.empty());
}

TEST(CacheLayoutTest, ManifestProtoRoundTripPreservesLayoutIdentityAndSpans) {
  WorkerCacheLayoutManifest original = make_head_manifest(0, 1, 1, 3, "source");
  original.incarnation_id = "restart-safe-incarnation";
  original.layout_generation = 9;
  original.tensors[0].storage_offset_bytes = 7;
  original.tensors[0].buffer_bytes += 7;
  original.tensors[0].explicit_resource_offsets = true;
  proto::WorkerCacheLayoutManifest wire;
  cache_layout_to_proto(original, &wire);
  WorkerCacheLayoutManifest decoded;

  const Status status = cache_layout_from_proto(wire, &decoded);

  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(decoded.schema_version, original.schema_version);
  EXPECT_EQ(decoded.incarnation_id, original.incarnation_id);
  EXPECT_EQ(decoded.layout_generation, original.layout_generation);
  ASSERT_EQ(decoded.tensors.size(), 1U);
  const CacheTensorManifest& tensor = decoded.tensors[0];
  EXPECT_EQ(tensor.storage_offset_bytes, 7U);
  EXPECT_TRUE(tensor.contiguous);
  EXPECT_TRUE(tensor.explicit_resource_offsets);
  EXPECT_EQ(tensor.physical_rows_per_resource, 1U);
  EXPECT_EQ(tensor.shape, original.tensors[0].shape);
  EXPECT_EQ(tensor.stride, original.tensors[0].stride);
  ASSERT_EQ(tensor.shard.spans.size(), 1U);
  EXPECT_EQ(tensor.shard.spans[0].logical_tensor, "key");
  EXPECT_EQ(tensor.shard.spans[0].repeat_count, kTokenCount);
}

TEST(CacheLayoutTest, ManifestProtoRoundTripPreservesSsmResourceGeometry) {
  const WorkerCacheLayoutManifest original = make_ssm_manifest(
      /*tp_rank=*/0, /*tp_size=*/1, /*global_heads=*/4, 3, "source");
  proto::WorkerCacheLayoutManifest wire;
  cache_layout_to_proto(original, &wire);
  WorkerCacheLayoutManifest decoded;

  const Status status = cache_layout_from_proto(wire, &decoded);

  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(decoded.tensors.size(), 1U);
  EXPECT_EQ(decoded.tensors[0].resource_count, kResourceCount);
  EXPECT_EQ(decoded.tensors[0].physical_rows_per_resource, 3U);
  EXPECT_EQ(decoded.tensors[0].resource_stride_bytes,
            original.tensors[0].resource_stride_bytes);
}

TEST(CacheLayoutTest, RejectsDescriptorWithPhysicalGap) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(0, 1, 1, 3, "source");
  manifest.tensors[0].shard.spans[0].repeat_count = kTokenCount - 1;

  const Status status = validate_worker_cache_layout(manifest);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("physical bytes"), std::string::npos);
}

TEST(CacheLayoutTest, RejectsDescriptorWithPhysicalOverlap) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(0, 1, 2, 3, "source");
  manifest.tensors[0].shard.spans[1].physical_offset_bytes = 0;

  const Status status = validate_worker_cache_layout(manifest);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("overlapping"), std::string::npos);
}

TEST(CacheLayoutTest, RejectsDescriptorOffsetOverflow) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(0, 1, 1, 3, "source");
  LogicalSpan& span = manifest.tensors[0].shard.spans[0];
  span.logical_offset_bytes = std::numeric_limits<uint64_t>::max();

  const Status status = validate_worker_cache_layout(manifest);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("overflows"), std::string::npos);
}

TEST(CacheLayoutTest, RejectsNonContiguousStrideMetadata) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(0, 1, 1, 3, "source");
  manifest.tensors[0].stride[1] += 1;

  const Status status = validate_worker_cache_layout(manifest);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("contiguous"), std::string::npos);
}

TEST(CacheLayoutTest, RejectsInvalidPhysicalRowsPerResource) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(0, 1, 1, 3, "source");
  manifest.tensors[0].physical_rows_per_resource = 0;

  const Status status = validate_worker_cache_layout(manifest);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("incomplete"), std::string::npos);
}

TEST(CacheLayoutTest, RejectsDuplicateTensorKey) {
  WorkerCacheLayoutManifest manifest = make_head_manifest(0, 1, 1, 3, "source");
  manifest.tensors.emplace_back(manifest.tensors[0]);

  const Status status = validate_worker_cache_layout(manifest);

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("duplicate tensor key"), std::string::npos);
}

TEST(RequestRegionBinderTest, RejectsOutOfRangeNonContiguousResourceIds) {
  const WorkerCacheLayoutManifest source =
      make_head_manifest(0, 1, 1, 3, "source");
  const WorkerCacheLayoutManifest destination =
      make_head_manifest(0, 1, 1, 17, "destination");
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = 7;
  mapping.local_ids = {kResourceCount};
  mapping.remote_ids = {0};
  std::vector<ByteRegion> regions;
  const Status status = RequestRegionBinder().bind(
      plan, {mapping}, CacheNamespace::MAIN, 0, &regions);
  EXPECT_FALSE(status.ok());
  EXPECT_TRUE(regions.empty());
}

}  // namespace

}  // namespace xllm
