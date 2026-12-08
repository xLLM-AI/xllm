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

#pragma once

#include <concepts>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/common/macros.h"
#include "core/common/prefill_policy.h"
#include "core/common/types.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/batch_factory.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/runtime/options.h"
#include "core/scheduler/profile/time_predictor.h"

namespace xllm {
class DistributedWorkerManager;

class ProfileManager {
 private:
  using StepCallback = std::function<ForwardOutput(BatchGroup&)>;
  using ResultCallback = std::function<void(BatchGroup&)>;

 public:
  struct Options {
    PROPERTY(std::string, model_id);

    PROPERTY(std::string, model_impl);

    PROPERTY(bool, model_is_resident) = true;

    PROPERTY(bool, enable_graph) = false;

    PROPERTY(bool, disable_graph_warmup) = false;

    PROPERTY(bool, enable_fia_decode) = false;

    PROPERTY(bool, enable_schedule_overlap) = false;

    PROPERTY(int32_t, dp_size) = 1;

    PROPERTY(bool, enable_dp_fair_token_budget) = true;

    PROPERTY(DecodeGraphWarmupConfig, decode_graph_warmup_config) = {};

    PROPERTY(bool, enable_chunked_prefill) = true;

    PROPERTY(int32_t, max_tokens_per_chunk_for_prefill) = -1;

    // config for profile
    PROPERTY(bool, enable_profile_step_time) = false;

    PROPERTY(bool, enable_profile_token_budget) = false;

    PROPERTY(int32_t, profile_max_prompt_length) = 2048;

    PROPERTY(bool, enable_profile_kv_blocks) = true;

    PROPERTY(int32_t,
             max_tokens_per_batch) = std::numeric_limits<int32_t>::max();

    PROPERTY(int32_t, max_seqs_per_batch) = 1024;

    PROPERTY(int32_t, max_concurrent_requests) = 200;

    PROPERTY(int32_t, max_global_ttft_ms) = std::numeric_limits<int32_t>::max();

    PROPERTY(int32_t, max_global_tpot_ms) = std::numeric_limits<int32_t>::max();

    PROPERTY(InstanceRole, instance_role) = InstanceRole::DEFAULT;

    PROPERTY(bool, enable_disagg_pd) = false;
  };

  template <typename TargetEngine>
    requires requires(TargetEngine* engine, BatchGroup& batch) {
      static_cast<Engine*>(engine);
      { engine->step(batch) } -> std::same_as<ForwardOutput>;
      {
        engine->collect_step_outputs(batch)
      } -> std::same_as<std::vector<RawForwardOutput>>;
    }
  ProfileManager(TargetEngine* engine,
                 const Options& options,
                 std::shared_ptr<DistributedWorkerManager>
                     distributed_worker_manager = nullptr)
      : ProfileManager(
            static_cast<Engine*>(engine),
            options,
            [engine](BatchGroup& batch) { return engine->step(batch); },
            [engine](BatchGroup& batch) {
              batch.apply_outputs(engine->collect_step_outputs(batch),
                                  BatchOutputAction::COMMIT_PENDING);
            },
            std::move(distributed_worker_manager)) {}

  int32_t get_token_budget();

  int32_t get_max_copy_block_num(double latency_budget);

  double predict_copy_blocks_time(size_t num_copy_blocks,
                                  bool if_need_add_constant_term = true);

  // for single sequence
  double predict_step_time(int32_t length,
                           int32_t prefix_length = 0,
                           bool if_need_add_constant_term = true,
                           bool force_use_prefill_predictor = false);

  double predict_step_time(Sequence* sequence,
                           bool if_need_add_constant_term = true,
                           bool force_use_prefill_predictor = false);
  // Generate a request of token_length and prefix_length, finally
  // executing and returning the inference time.
  double run_request(int32_t token_length,
                     int32_t prefix_length,
                     int32_t batch_size = 1);
  // Generate a batch of decode requests in DECODE stage and execute one decode
  // step, then return the step latency.
  double profile_decode_step_time(int32_t token_length,
                                  int32_t batch_size,
                                  int32_t min_context_len,
                                  int32_t max_context_len);

  void train_prefill_time_predictor(
      const std::vector<std::tuple<int32_t, int32_t, double>>&
          time_profiling_data);

  void train_prefill_time_predictor(
      const std::vector<std::pair<int32_t, double>>& time_profiling_data);

  double get_constant_overhead();

 private:
  void profile_step_time();

  std::shared_ptr<Request> generate_single_request(int32_t token_length,
                                                   int32_t prefix_length);
  std::shared_ptr<Request> generate_single_decode_request(
      int32_t total_length,
      std::optional<int32_t> dp_rank = std::nullopt);
  std::shared_ptr<Request> try_generate_single_decode_request(
      int32_t total_length,
      std::optional<int32_t> dp_rank = std::nullopt);
  int32_t measure_graph_decode_capacity(int32_t configured_max_seqs,
                                        int32_t total_length);

  void profile_token_budget();

  // Warm up eager NPU operators before the service becomes ready.
  void warmup_for_eager();

  // Warmup ACL graph executor according to the instance role.
  void warmup_for_graph();

  void warmup_prefill_for_graph();

  void warmup_decode_for_graph();

  void warmup_unified_for_graph();

  // Generate a batch of random decode requests with an average total sequence
  // length of token_length.
  void generate_random_decode_batch(int32_t total_length,
                                    int32_t batch_size,
                                    int32_t min_context_len,
                                    int32_t max_context_len,
                                    std::vector<int32_t>& token_length_vec);

  double run_profile_batch(
      const std::vector<std::shared_ptr<Request>>& requests,
      size_t max_tokens_per_sequence);

  std::pair<double, double> copy_block_coefficients() const;

 private:
  friend class ContinuousSchedulerBase;

  ProfileManager(
      Engine* engine,
      const Options& options,
      StepCallback step_callback,
      ResultCallback result_callback,
      std::shared_ptr<DistributedWorkerManager> distributed_worker_manager);

  std::unique_ptr<TimePredictor> prefill_time_predictor_;
  std::unique_ptr<TimePredictor> decode_time_predictor_;

  const Options options_;
  const PrefillPolicy prefill_policy_;

  Engine* engine_;
  std::shared_ptr<DistributedWorkerManager> distributed_worker_manager_;
  StepCallback step_callback_;
  ResultCallback result_callback_;
  BatchFactory batch_factory_;

  KVCacheManager* kv_cache_manager_;

  int32_t profile_length_step_ = 256;

  int32_t profile_count_per_step_ = 3;

  int32_t profile_token_budget_ = std::numeric_limits<int32_t>::max();
};

}  // namespace xllm
