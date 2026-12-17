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
    kv_connector
  HDRS
    kv_connector.h
  SRCS
    kv_connector.cpp
  DEPS
    :kv_transfer_completion
    :common
    Folly::folly
    glog::glog
)

cc_library(
  NAME
    host_kv_connector
  HDRS
    host_kv_connector.h
    prefill_restore_batch.h
  SRCS
    host_kv_connector.cpp
    host_store_prefetch.cpp
    prefill_restore_batch.cpp
  DEPS
    :kv_connector
    :kv_cache_manager_options
    :content_hash
    :util
    proto::xllm_proto
    :multi_dp_group_block_manager
    :kv_cache_block
    :cache_restore
    :batch
    :request
    :kv_transfer_completion
    :common
    glog::glog
    Folly::folly
    torch
)

cc_library(
  NAME
    global_kv_connector
  HDRS
    global_kv_connector.h
  SRCS
    global_kv_connector.cpp
  DEPS
    :host_kv_connector
    :kv_transfer
    :util
    :composite_block_manager
    :cache_restore
    :batch
    :request
    :kv_transfer_completion
    :common
    glog::glog
    Folly::folly
    torch
)

cc_library(
  NAME
    hierarchy_cache_connector
  HDRS
    hierarchy_cache_connector.h
    kv_cache_lookup_executor.h
  SRCS
    hierarchy_cache_connector.cpp
  DEPS
    :global_kv_connector
    :host_kv_connector
    :request
    :common
    glog::glog
)
