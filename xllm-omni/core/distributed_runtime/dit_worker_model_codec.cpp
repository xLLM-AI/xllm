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

#include "xllm-omni/core/distributed_runtime/dit_worker_model_codec.h"

#include "xllm/core/common/metrics.h"
#include "xllm/core/util/timer.h"

namespace xllm_omni {

bool encode_dit_output(const DiTForwardOutput& output,
                       xllm::proto::DITForwardResponse* response) {
  if (!response) {
    return false;
  }
  xllm::Timer timer;
  xllm::proto::DITForwardResponse encoded;
  if (!output.to_proto(encoded.mutable_dit_forward_output())) {
    return false;
  }
  response->Swap(&encoded);
  COUNTER_ADD(proto_latency_seconds_o2proto, timer.elapsed_seconds());
  return true;
}

bool decode_dit_output(const xllm::proto::DITForwardResponse& response,
                       DiTForwardOutput& output) {
  xllm::Timer timer;
  if (!output.from_proto(response.dit_forward_output())) {
    return false;
  }
  COUNTER_ADD(proto_latency_seconds_proto2o, timer.elapsed_seconds());
  return true;
}

}  // namespace xllm_omni
