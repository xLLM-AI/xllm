# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(cc_library)

cc_library(
  NAME
    kv_cache_manager_options
  HDRS
    kv_cache_manager_options.h
  DEPS
    :kv_cache_block_types
    :paged_cache_partition
    :common
)

cc_library(
  NAME
    multi_dp_group_block_manager
  HDRS
    multi_dp_group_block_manager.h
  SRCS
    multi_dp_group_block_manager.cpp
  DEPS
    :composite_block_manager
    :block
    :request
)

# Scheduler and engine consumers depend on request operations, not pool leaves.
cc_library(
  NAME
    kv_cache_manager_interface
  HDRS
    kv_cache_manager.h
  DEPS
    :batch
    :kv_connector
    :cache_allocation_snapshots
    :cache_restore
    :pd_cache_transfer
    :request
)

# Actual DP selection, sequence transitions and cache-tier orchestration.
cc_library(
  NAME
    kv_cache_manager
  HDRS
    block_manager_pool.h
  SRCS
    block_manager_pool.cpp
  DEPS
    :kv_cache_manager_interface
    :kv_cache_manager_options
    :composite_block_manager
    :host_kv_connector
    :multi_dp_group_block_manager
    :remote_prefix_loader
    :block
    :paged_cache_partition
    :recurrent_cache_partition
    :cache_restore
    :kv_cache_block
    :kv_cache_memory_interfaces
    :kv_cache_events
    :config
    :common
    :request
    glog::glog
    torch
)

# The construction boundary binds model layouts to the selected cache backend.
cc_library(
  NAME
    kv_cache_manager_factory
  HDRS
    kv_cache_manager_factory.h
  SRCS
    kv_cache_manager_factory.cpp
  DEPS
    :kv_cache_manager
    :kv_cache
    :static_kv_tensor_allocator
    :distributed_vmm_coordinator
)
