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
#include <functional>
#include <memory>
#include <vector>

#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/batch/forward_input_factory.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/runtime/forward_params.h"

namespace xllm {

class KVTransferCoordinatorBase;
class ModelLoader;
class VmmKVLayout;

// A target owns the workers and the scheduler's cache manager. An external
// draft shares those workers and contributes its own cache requirements.
class DecoderEngine : public Engine {
 public:
  using ModelInitCallback = std::function<
      bool(const ModelLoader&, int64_t, int32_t, int32_t, MasterStatus)>;

  const runtime::Options& options() const { return options_; }
  std::shared_ptr<DistributedWorkerManager> get_distributed_worker_manager()
      const {
    return distributed_worker_manager_;
  }

  bool init(MasterStatus master_status) override;
  bool init(MasterStatus master_status,
            const ModelInitCallback& prepare_model,
            std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator =
                nullptr);

  virtual ForwardOutput step(BatchGroup& batch) = 0;
  virtual std::vector<RawForwardOutput> collect_step_outputs(
      const BatchGroup& batch) = 0;

 protected:
  DecoderEngine(const runtime::Options& options, bool use_vlm_transport);

  runtime::Options options_;
  torch::ScalarType dtype_;
  int64_t initial_weight_reservation_bytes_ = 0;
  std::shared_ptr<DistributedWorkerManager> distributed_worker_manager_;
  std::vector<std::shared_ptr<WorkerClient>> worker_clients_;
  uint32_t dp_size_;
  uint32_t worker_clients_num_;
  uint32_t dp_local_size_;
  uint32_t dp_local_tp_size_;
  std::unique_ptr<EplbController> eplb_controller_;
  std::unique_ptr<ForwardInputFactory> forward_input_factory_;

 private:
  friend class SpeculativeEngine;
  virtual bool init_model(MasterStatus master_status,
                          const ModelInitCallback& prepare_model) = 0;
  void initialize_eplb();
  KVCacheCapacity estimate_kv_cache_capacity(bool initialize_virtual_memory);
  virtual bool allocate_kv_cache(
      const KVCacheCapacity& kv_cache_cap,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
      const VmmKVLayout* shared_vmm_layout = nullptr) = 0;
};

}  // namespace xllm
