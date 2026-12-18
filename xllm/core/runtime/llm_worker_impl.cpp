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

#include "core/runtime/llm_worker_impl.h"

#include <glog/logging.h>

#include "core/framework/config/model_config.h"
#if defined(USE_CUDA) || defined(USE_MUSA)
#include "core/layers/cuda/flashinfer_workspace.h"
#endif
#include "core/util/env_var.h"
#include "models/model_registry.h"

namespace xllm {

LLMWorkerImpl::LLMWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options,
                             bool is_input_release_deferred)
    : DecoderWorkerImpl(parallel_args,
                        device,
                        options,
                        is_input_release_deferred) {
  device_.set_device();
#if defined(USE_CUDA) || defined(USE_MUSA)
  if (!ModelConfig::is_python_model_impl(options_.model_impl())) {
    threadpool_.schedule([this]() mutable {
      // initialize flashinfer workspace
      ::xllm::layer::flashinfer::FlashinferWorkspace::get_instance().initialize(
          device_);
    });
  }
#endif
}

bool LLMWorkerImpl::init_model(ModelContext& context) {
#if defined(USE_MUSA)
  static const bool use_pool_compute_stream = util::get_bool_env(
      "XLLM_MUSA_POOL_COMPUTE_STREAM", /*default_value=*/true);
  const bool is_qwen3 = context.get_model_args().model_type() == "qwen3";
  if (use_pool_compute_stream && !is_qwen3) {
    compute_stream_ = device_.get_stream_from_pool();
  } else if (use_pool_compute_stream) {
    LOG(WARNING) << "MUSA pool compute streams are not validated for Qwen3 "
                    "attention; using the default compute stream.";
  }
#endif

#if defined(USE_CUDA) || defined(USE_MUSA)
  // Ensure FlashinferWorkspace is initialized on the calling thread before
  // constructing model layers. When called synchronously from
  // SpeculativeWorkerImpl (e.g. MTP target/draft setup), init_model runs on
  // the MTP worker's thread (T_MTP) rather than on the LLMWorkerImpl's own
  // threadpool thread (T_worker) where the scheduled initialize() runs.
  // FlashinferWorkspace is thread_local, so T_MTP's instance must be
  // explicitly initialized here; otherwise FlashInferAttentionImpl captures
  // an undefined int_workspace_buffer_ and crashes at prefill time.
  //
  // Skip when model_impl=python: Python executor uses flashinfer's Python API
  // directly; initializing the C++ workspace would conflict with Python-side
  // TVM-FFI type registration.
  if (!ModelConfig::is_python_model_impl(context.get_model_impl())) {
    auto& ws = ::xllm::layer::flashinfer::FlashinferWorkspace::get_instance();
    if (!ws.get_int_workspace_buffer().defined()) {
      ws.initialize(device_);
    }
  }
#endif

  return init_decoder(context, create_llm_model(context));
}

#if defined(USE_NPU)
void LLMWorkerImpl::prepare_decode_graph_tasks(
    const DecodeGraphTaskSignal& signal,
    const Stream& signal_stream) {
  if (model_executor_ != nullptr) {
    model_executor_->prepare_decode_graph_tasks(signal, signal_stream);
  }
}
#endif

bool LLMWorkerImpl::write_context_kv(const torch::Tensor& target_hidden,
                                     const torch::Tensor& positions,
                                     const torch::Tensor& slots,
                                     const ModelParams& params) {
  return model_executor_->write_context_kv(
      target_hidden, positions, slots, kv_caches_, params);
}

}  // namespace xllm
