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

#pragma once

#include <cstdint>

#include "core/layers/common/attention_metadata.h"

namespace xllm {
class ModelParams;

namespace layer {

class ExpandedDecodeMetadataBuilder final {
 public:
  template <typename Source>
  static void populate(ModelParams& target,
                       const Source& source,
                       int32_t block_size);

  static void populate_expanded_layout(ModelParams& target, int32_t block_size);

  static void reset_expanded_decode_metadata(ModelParams& target);

  static bool update_expanded_decode_host_metadata(ModelParams& target);

  static void update_expanded_decode_metadata(ModelParams& target,
                                              int32_t block_size);

  static ExpandedDecodeMetadata build(const ModelParams& params);
};

}  // namespace layer
}  // namespace xllm
