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

#include "core/runtime/vlm_worker_impl.h"

#include <glog/logging.h>

#include "core/framework/config/model_config.h"
#if defined(USE_CUDA) || defined(USE_MUSA)
#include "core/layers/cuda/flashinfer_workspace.h"
#endif
#include "core/util/env_var.h"
#include "models/model_registry.h"

namespace xllm {

VLMWorkerImpl::VLMWorkerImpl(const ParallelArgs& parallel_args,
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
    threadpool_.schedule([this]() {
      ::xllm::layer::flashinfer::FlashinferWorkspace::get_instance().initialize(
          device_);
    });
  }
#endif
}

bool VLMWorkerImpl::init_model(ModelContext& context) {
#if defined(USE_MUSA)
  static const bool use_pool_compute_stream = util::get_bool_env(
      "XLLM_MUSA_POOL_COMPUTE_STREAM", /*default_value=*/true);
  const bool is_qwen3 = context.get_model_args().model_type() == "qwen3";
  if (use_pool_compute_stream &&
      !context.get_model_args().supports_multimodal() && !is_qwen3) {
    compute_stream_ = device_.get_stream_from_pool();
  } else if (use_pool_compute_stream && is_qwen3) {
    LOG(WARNING) << "MUSA pool compute streams are not validated for Qwen3 "
                    "attention; using the default compute stream.";
  }
#endif

#if defined(USE_CUDA) || defined(USE_MUSA)
  // A speculative worker can construct layers on a different thread from
  // its decoder pool. FlashInfer keeps the workspace thread-local. Python
  // owns its own TVM-FFI registrations and must skip the native workspace.
  if (!ModelConfig::is_python_model_impl(context.get_model_impl())) {
    auto& ws = ::xllm::layer::flashinfer::FlashinferWorkspace::get_instance();
    if (!ws.get_int_workspace_buffer().defined()) {
      ws.initialize(device_);
    }
  }
#endif

  context.set_encoder_embedding_mode(false);
  return init_decoder(context, create_decoder_model);
}

bool VLMWorkerImpl::virtual_memory_sleep(MasterStatus master_status) {
  model_executor_->clear_multimodal_cache();
  return WorkerImpl::virtual_memory_sleep(master_status);
}

}  // namespace xllm
