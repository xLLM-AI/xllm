/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <mutex>
#include <vector>

#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/batch/forward_input_factory.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/runtime/forward_params.h"

namespace xllm {

class KVTransferCoordinatorBase;
class ModelLoader;
class KVCachePlan;
class KVCapacityPlanner;

// A target owns the workers and the scheduler's cache manager. An external
// draft shares those workers and contributes its own cache requirements.
class LLMEngine final : public Engine {
 public:
  using ModelInitCallback = std::function<
      bool(const ModelLoader&, int64_t, int32_t, int32_t, MasterStatus)>;

  explicit LLMEngine(const runtime::Options& options);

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

  ForwardOutput step(BatchGroup& batch);
  std::vector<RawForwardOutput> collect_step_outputs(const BatchGroup& batch);
  bool accepts_eagle_draft(const EagleDraftInput& input) const override;
  bool start_profile() override;
  bool stop_profile() override;

 private:
  friend class SpeculativeEngine;
  bool uses_first_draft_cache() const;

  bool init_model(MasterStatus master_status,
                  const ModelInitCallback& prepare_model);
  void initialize_eplb();
  KVCachePlan plan_kv_cache(const KVCapacityPlanner* draft_planner = nullptr);
  bool allocate_kv_cache(
      const KVCachePlan& plan,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);
  void attach_embedding_output_metadata(const std::vector<Sequence*>& sequences,
                                        RawForwardOutput& output) const;
  bool profile_workers(bool is_start);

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
  std::mutex profile_mutex_;
};

}  // namespace xllm
