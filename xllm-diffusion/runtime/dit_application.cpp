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

#include "xllm-diffusion/runtime/dit_application.h"

#include "core/framework/parallel_state/parallel_args.h"
#include "core/runtime/backend_registry.h"
#include "xllm-diffusion/distributed_runtime/dit_worker_service.h"
#include "xllm-diffusion/parallel_state/dit_collective_communicator.h"
#include "xllm-diffusion/runtime/dit_worker_impl.h"

namespace xllm {
void register_diffusion_backend() {
  register_application_backend(
      "dit",
      ApplicationBackend{
          .worker_type = WorkerType::DIT,
          .create_worker =
              [](const ParallelArgs& args,
                 const torch::Device& device,
                 const runtime::Options& options) {
                return std::make_unique<DiTWorkerImpl>(args, device, options);
              },
          .create_worker_service =
              [](const runtime::Options& options, const torch::Device& device) {
                return std::make_shared<DiTWorkerService>(options, device);
              },
          .create_communicator =
              [](const ParallelArgs& args, const runtime::Options& options) {
                return std::make_unique<DiTCollectiveCommunicator>(
                    args.rank(),
                    args.world_size(),
                    options.dp_size(),
                    options.tp_size(),
                    options.sp_size(),
                    options.cfg_size(),
                    options.vae_size(),
                    options.text_encoder_tp_size());
              }});
}
}  // namespace xllm
