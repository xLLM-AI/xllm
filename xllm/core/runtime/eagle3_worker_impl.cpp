/* Copyright 2025-2026 The xLLM Authors.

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

#include "eagle3_worker_impl.h"

#include <glog/logging.h>

#include "core/framework/model/aux_hidden_capture.h"
#include "runtime/llm_worker_impl.h"

namespace xllm {

Eagle3WorkerImpl::Eagle3WorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options,
                                   WorkerType worker_type)
    : MTPWorkerImpl(
          parallel_args,
          device,
          options,
          [&options] {
            auto draft_opts = MTPWorkerImpl::draft_options(options);
            draft_opts.enable_graph(/*enable_graph=*/false)
                .enable_graph_mode_decode_no_padding(
                    /*enable_graph_mode_decode_no_padding=*/false)
                .enable_prefill_piecewise_graph(
                    /*enable_prefill_piecewise_graph=*/false);
            return draft_opts;
          }(),
          worker_type) {}

int64_t Eagle3WorkerImpl::get_embedding_placeholder_size() const {
  const auto& args = context_.get_model_args();
  constexpr int64_t kDefaultCaptureLayers = 3;
  return args.layers_to_capture().empty()
             ? kDefaultCaptureLayers * args.hidden_size()
             : AuxHiddenCapture::aux_hidden_dim(args);
}

}  // namespace xllm
