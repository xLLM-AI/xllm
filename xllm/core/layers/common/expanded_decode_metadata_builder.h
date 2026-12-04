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
class ModelParamsView;

namespace layer {

class ExpandedDecodeMetadataBuilder final {
 public:
  template <typename Source>
  static void populate(ModelParamsView target,
                       const Source& source,
                       int32_t block_size);

  static void populate_expanded_layout(ModelParamsView target,
                                       int32_t block_size);

  static void reset_expanded_decode_metadata(ModelParamsView target);

  static bool update_expanded_decode_host_metadata(ModelParamsView target);

  static void update_expanded_decode_metadata(ModelParamsView target,
                                              int32_t block_size);

  static ExpandedDecodeMetadata build(const ModelParamsView& params);
};

}  // namespace layer
}  // namespace xllm
