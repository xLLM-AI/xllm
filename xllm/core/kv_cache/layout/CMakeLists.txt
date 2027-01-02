# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# https://github.com/xLLM-AI/xllm/blob/main/LICENSE
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(cc_library)

cc_library(
  NAME
    cache_allocation_snapshots
  HDRS
    cache_growth_requirements.h
    cache_capacity_snapshot.h
  DEPS
    :paged_cache_partition
)

cc_library(
  NAME
    cache_restore
  HDRS
    cache_restore.h
  DEPS
    glog::glog
)

cc_library(
  NAME
    recurrent_state_growth_plan
  HDRS
    recurrent_state_growth_plan.h
  DEPS
    :cache_restore
    glog::glog
)

cc_library(
  NAME
    sliding_window_retention
  HDRS
    sliding_window_retention.h
  DEPS
    glog::glog
)

cc_library(
  NAME
    history_growth_plan
  HDRS
    history_growth_plan.h
  DEPS
    glog::glog
)

cc_library(
  NAME
    paged_cache_partition
  HDRS
    cache_partition.h
    sequence_cache_view.h
    paged_cache_partition.h
  SRCS
    paged_cache_partition.cpp
  DEPS
    glog::glog
)

cc_library(
  NAME
    recurrent_cache_partition
  HDRS
    recurrent_cache_partition.h
  SRCS
    recurrent_cache_partition.cpp
  DEPS
    glog::glog
)

cc_library(
  NAME
    static_kv_layout
  HDRS
    static_kv_layout.h
  SRCS
    static_kv_layout.cpp
  DEPS
    glog::glog
    torch
)

cc_library(
  NAME
    vmm_kv_page_layout
  HDRS
    vmm_kv_page_layout.h
  DEPS
    glog::glog
)

cc_library(
  NAME
    deepseek_v4_cache_policy
  HDRS
    deepseek_v4_cache_policy.h
  DEPS
    torch
)

cc_library(
  NAME
    cache_table_layout
  HDRS
    cache_table_layout.h
  SRCS
    cache_table_layout.cpp
  DEPS
    :kv_cache_block_types
    :paged_cache_partition
    glog::glog
    torch
)

cc_library(
  NAME
    model_cache_layout
  HDRS
    model_cache_layout.h
    cache_allocation_row.h
    kv_cache_capacity.h
    cache_layout_types.h
    kv_cache_layout_policy.h
    cache_partition_builder.h
  SRCS
    model_cache_layout.cpp
    layer_cache_table.cpp
    kv_cache_layout_policy.cpp
    cache_partition_builder.cpp
  DEPS
    :common
    :config
    :util
    :platform
    :cache_table_layout
    :deepseek_v4_cache_policy
    :paged_cache_partition
    :recurrent_cache_partition
    glog::glog
    torch
)

cc_library(
  NAME
    kv_cache_shape
  HDRS
    kv_cache_allocation.h
    kv_cache_shape.h
    kv_shard_layout.h
    vmm_kv_layout.h
  SRCS
    kv_cache_allocation.cpp
    kv_cache_shape.cpp
    kv_shard_layout.cpp
    vmm_kv_layout.cpp
  DEPS
    :model_cache_layout
    :vmm_kv_page_layout
    :common
    glog::glog
    proto::xllm_proto
    torch
)

cc_library(
  NAME
    kv_cache_estimation
  HDRS
    kv_cache_estimation.h
  SRCS
    kv_cache_estimation.cpp
  DEPS
    :runtime_options
    :util
    :common
    :config
    :deepseek_v4_cache_policy
    :platform
    :static_kv_layout
    :model_cache_layout
    glog::glog
    proto::xllm_proto
    torch
)
