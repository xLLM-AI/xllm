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

#include "core/kv_cache/layout/kv_shard_layout.h"

#include <glog/logging.h>

namespace xllm {

KVShardLayout::KVShardLayout(int32_t physical_block_size,
                             int32_t dcp_size,
                             int32_t dcp_rank)
    : physical_block_size_(physical_block_size),
      dcp_size_(dcp_size),
      dcp_rank_(dcp_rank) {
  CHECK_GT(physical_block_size_, 0) << "physical_block_size must be positive";
  CHECK_GT(dcp_size_, 0) << "dcp_size must be positive";
  CHECK_GE(dcp_rank_, 0) << "dcp_rank must be non-negative";
  CHECK_LT(dcp_rank_, dcp_size_) << "dcp_rank must be smaller than dcp_size";
}

}  // namespace xllm
