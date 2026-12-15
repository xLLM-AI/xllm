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

#include <glog/logging.h>
#include <torch/types.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <mutex>

#include "platform/npu/device_capture_lock.h"

namespace xllm::npu {

class DSparkProposalGraph final {
 public:
  template <typename Propose>
  DSparkProposalGraph(const torch::Tensor& logits,
                      const torch::Tensor& anchors,
                      Propose&& propose)
      : logits_(torch::zeros_like(logits)),
        anchors_(torch::zeros_like(anchors)) {
    // Materialize the embedding and projection kernels before capture.
    propose(logits_, anchors_);
    const auto device = logits.get_device();
    auto& lock = DeviceCaptureLock::get_instance().get_lock(device);
    std::lock_guard<std::mutex> guard(lock);
    const auto current = c10_npu::getCurrentNPUStream(device);
    const auto capture =
        c10_npu::getStreamFromPool(/*isHighPriority=*/true, device);
    c10_npu::NPUEvent ready;
    ready.record(current);
    ready.block(capture);
    c10_npu::NPUStreamGuard stream_guard(capture);
    CHECK_EQ(aclrtSynchronizeStream(capture.stream()), ACL_SUCCESS);
    graph_.capture_begin(
        c10_npu::graph_pool_handle(),
        aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL);
    try {
      tokens_ = propose(logits_, anchors_);
    } catch (...) {
      graph_.capture_end();
      throw;
    }
    graph_.capture_end();
  }

  torch::Tensor replay(const torch::Tensor& logits,
                       const torch::Tensor& anchors) {
    logits_.copy_(logits);
    anchors_.copy_(anchors);
    graph_.replay();
    // Verification can outlive the current invocation of this bucket.
    return tokens_.clone();
  }

 private:
  torch::Tensor logits_;
  torch::Tensor anchors_;
  torch::Tensor tokens_;
  c10_npu::NPUGraph graph_;
};

}  // namespace xllm::npu
