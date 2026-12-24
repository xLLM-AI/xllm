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
    kv_cache
  HDRS
    cache_layout_builder.h
    deepseek_v4_kv_cache_impl.h
    indexed_kv_cache_impl.h
    kpool_kv_cache_impl.h
    kv_cache.h
    kv_cache_impl.h
    kv_cache_create_options.h
    kv_cache_tensors.h
    kv_cache_tensor_factory.h
    host_cache_layout.h
    host_page_aligned_region.h
    tensor_byte_size.h
    linear_attention_kv_cache_impl.h
    linear_state_slot_table.h
    quantized_kv_cache_impl.h
  SRCS
    cache_layout_builder.cpp
    deepseek_v4_kv_cache_impl.cpp
    indexed_kv_cache_impl.cpp
    kpool_kv_cache_impl.cpp
    kv_cache.cpp
    kv_cache_impl.cpp
    kv_tensor_allocator.cpp
    kv_cache_create_options.cpp
    kv_cache_tensor_factory.cpp
    host_cache_layout.cpp
    host_page_aligned_region.cpp
    linear_attention_kv_cache_impl.cpp
    linear_state_slot_table.cpp
    quantized_kv_cache_impl.cpp
  DEPS
    :util
    :common
    :deepseek_v4_cache_policy
    :kv_cache_shape
    :paged_cache_partition
    :recurrent_cache_partition
    :kv_cache_memory_interfaces
    :static_kv_layout
    glog::glog
    torch
    $<$<BOOL:${USE_MLU}>:cndrv>
    $<$<BOOL:${USE_NPU}>:ascendcl>
    $<$<BOOL:${USE_NPU}>:torch_npu>
)

cc_library(
  NAME
    static_kv_tensor_allocator
  HDRS
    static_kv_tensor_allocator.h
  SRCS
    static_kv_tensor_allocator.cpp
    static_kv_tensor_allocator_factory.cpp
  DEPS
    :static_kv_layout
    :kv_cache_memory_interfaces
    :kv_cache
    :vmm_kv_page_layout
    glog::glog
    torch
)

cc_library(
  NAME
    vmm_kv_page_allocator_impl
  HDRS
    vmm_kv_page_allocator_impl.h
  SRCS
    vmm_kv_page_allocator_impl.cpp
  DEPS
    :kv_cache_memory_interfaces
    :vmm_kv_page_state
    glog::glog
)

cc_library(
  NAME
    vmm_kv_cache_storage
  HDRS
    vmm_kv_regions.h
    vmm_kv_registry.h
    vmm_kv_tensor_allocator.h
  SRCS
    vmm_kv_regions.cpp
    vmm_kv_registry.cpp
    vmm_kv_tensor_allocator.cpp
  DEPS
    :kv_cache_memory_interfaces
    :kv_cache_shape
    :virtual_memory_torch
    glog::glog
    torch
)

cc_library(
  NAME
    linear_state_restore
  HDRS
    linear_state_restore.h
  SRCS
    linear_state_restore.cpp
  DEPS
    :common
    :kv_cache
    glog::glog
    torch
)
