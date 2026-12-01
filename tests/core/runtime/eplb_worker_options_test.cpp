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

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/platform/platform.h"
#include "core/runtime/llm_worker_impl.h"
#include "core/runtime/options.h"
#include "core/runtime/speculative_worker_impl.h"
#include "core/runtime/vlm_worker_impl.h"
#include "core/util/scope_guard.h"
#include "models/model_registry.h"

namespace xllm {
namespace {

class EplbLoadTestModel final : public CausalLM {
 public:
  explicit EplbLoadTestModel(const ModelContext& context)
      : options_(context.get_tensor_options()) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& /*positions*/,
                      std::vector<KVCache>& /*kv_caches*/,
                      const ModelParamsView& parameters) override {
    updates_at_forward = updates.load();
    if (parameters.expert.expert_load_data.defined()) {
      parameters.expert.expert_load_data.fill_(7);
    }
    return ModelOutput(tokens.unsqueeze(/*dim=*/1));
  }

  torch::Tensor logits(const torch::Tensor& /*hidden_states*/,
                       const torch::Tensor& /*selected_idxes*/) override {
    return {};
  }

  void load_model(std::unique_ptr<ModelLoader> /*loader*/) override {}

  torch::Device device() const override { return options_.device(); }

  const torch::TensorOptions& options() const override { return options_; }

  bool supports_eplb() const override { return true; }

  void prepare_expert_weight(
      int32_t /*layer_id*/,
      const std::vector<int32_t>& /*expert_ids*/) override {
    ++prepares;
  }

  void start_expert_weight_transfer(int32_t /*layer_id*/) override {
    ++transfers;
  }
  void update_expert_weight(int32_t /*layer_id*/) override { ++updates; }

  std::atomic<int32_t> prepares{0};
  int32_t transfers = 0;
  std::atomic<int32_t> updates{0};
  int32_t updates_at_forward = -1;

 private:
  torch::TensorOptions options_;
};

template <typename Worker>
class EplbInitWorkerBase final : public Worker {
 public:
  using Worker::Worker;
  static constexpr const char* kModelType =
      std::is_same_v<Worker, VLMWorkerImpl> ? "vlm_eplb_worker_load_test"
                                            : "eplb_worker_load_test";

  bool initialize_model() {
    static const bool registered = ModelRegistry::register_causallm_factory(
        kModelType, "native", [](const ModelContext& context) {
          return std::make_unique<EplbLoadTestModel>(context);
        });
    if (!registered) {
      return false;
    }
    this->context_ = make_context();
    return this->init_model(this->context_);
  }

  ModelContext make_context() {
    ModelArgs args;
    args.model_type(kModelType)
        .dtype("float32")
        .n_layers(3)
        .first_k_dense_replace(1)
        .n_routed_experts(4);
    return this->load_model_config(std::move(args),
                                   QuantArgs{},
                                   /*tokenizer=*/nullptr);
  }

  const torch::Tensor& expert_load_data() const {
    return this->expert_load_data_;
  }

  bool has_eplb_executor() const { return this->eplb_executor_ != nullptr; }

  void disable_result_driver() {
    this->driver_ = false;
    this->dp_driver_ = false;
  }

  EplbLoadTestModel& model() {
    return static_cast<EplbLoadTestModel&>(*this->model_);
  }
};

using EplbInitWorker = EplbInitWorkerBase<LLMWorkerImpl>;

class EplbWorkerOptionsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    EPLBConfig& eplb = EPLBConfig::get_instance();
    previous_eplb_.enabled = eplb.enable_eplb();
    previous_eplb_.redundant_experts_num = eplb.redundant_experts_num();
    previous_eplb_.use_decode_only_load = eplb.eplb_use_decode_only_load();
    previous_model_impl_ = ModelConfig::get_instance().model_impl();
    previous_kernel_backend_ =
        KernelConfig::get_instance().npu_kernel_backend();
    previous_enable_graph_ = ExecutionConfig::get_instance().enable_graph();
    ModelConfig::get_instance().model_impl("native");
    KernelConfig::get_instance().npu_kernel_backend("TORCH");
    ExecutionConfig::get_instance().enable_graph(false);
  }

  void TearDown() override {
    EPLBConfig::get_instance()
        .enable_eplb(previous_eplb_.enabled)
        .redundant_experts_num(previous_eplb_.redundant_experts_num)
        .eplb_use_decode_only_load(previous_eplb_.use_decode_only_load);
    ModelConfig::get_instance().model_impl(previous_model_impl_);
    KernelConfig::get_instance().npu_kernel_backend(previous_kernel_backend_);
    ExecutionConfig::get_instance().enable_graph(previous_enable_graph_);
  }

 private:
  EplbWorkerConfig previous_eplb_;
  std::string previous_model_impl_;
  std::string previous_kernel_backend_;
  bool previous_enable_graph_ = false;
};

TEST_F(EplbWorkerOptionsTest,
       RetainsWorkerSnapshotAcrossTargetAndDraftContexts) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for worker construction.";
  }
  const torch::Device device(Platform::type_torch(), /*index=*/0);
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    EPLBConfig::get_instance()
        .enable_eplb(!enabled)
        .redundant_experts_num(99)
        .eplb_use_decode_only_load(false);
    EplbWorkerConfig config;
    config.enabled = enabled;
    config.redundant_experts_num = 3;
    config.use_decode_only_load = true;
    runtime::Options options;
    options.backend("llm")
        .enable_graph(false)
        .enable_speculative_decode(true)
        .num_speculative_tokens(4)
        .eplb_worker_config(config);
    runtime::Options draft_options = options;
    draft_options.is_draft_engine(true);
    ParallelArgs parallel_args(/*rank=*/0,
                               /*world_size=*/1,
                               /*process_group=*/nullptr);
    EplbWorkerConfig conflicting_config;
    conflicting_config.enabled = !enabled;
    parallel_args.eplb_worker_config(conflicting_config);
    EplbInitWorker target(parallel_args, device, options);
    EplbInitWorker draft(parallel_args, device, draft_options);
    options.eplb_worker_config(EplbWorkerConfig{});
    draft_options.eplb_worker_config(EplbWorkerConfig{});
    parallel_args.eplb_worker_config(EplbWorkerConfig{});

    ModelContext target_context = target.make_context();
    ModelContext draft_context = draft.make_context();
    const ModelContext copied_context = target_context;
    const ModelContext quantized_context =
        draft_context.with_quant_args(QuantArgs{});
    const EplbWorkerConfig* snapshots[] = {
        &target.options().eplb_worker_config(),
        &draft.options().eplb_worker_config(),
        &target_context.get_parallel_args().eplb_worker_config(),
        &draft_context.get_parallel_args().eplb_worker_config(),
        &copied_context.get_parallel_args().eplb_worker_config(),
        &quantized_context.get_parallel_args().eplb_worker_config()};
    for (const EplbWorkerConfig* snapshot : snapshots) {
      EXPECT_EQ(snapshot->enabled, enabled);
      EXPECT_EQ(snapshot->redundant_experts_num, 3);
      EXPECT_TRUE(snapshot->use_decode_only_load);
    }
    EXPECT_FALSE(target.options().is_draft_engine());
    EXPECT_TRUE(draft.options().is_draft_engine());
    EXPECT_EQ(target.options().num_speculative_tokens(), 4);
    EXPECT_EQ(draft.options().num_speculative_tokens(), 4);
  }
}

TEST_F(EplbWorkerOptionsTest,
       BatchLimitsFollowIndependentTargetAndDraftOptions) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for worker construction.";
  }
  SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  const int32_t previous_tokens = scheduler_config.max_tokens_per_batch();
  const int32_t previous_seqs = scheduler_config.max_seqs_per_batch();
  ScopeGuard restore_config([&] {
    scheduler_config.max_tokens_per_batch(previous_tokens)
        .max_seqs_per_batch(previous_seqs);
  });
  scheduler_config.max_tokens_per_batch(1).max_seqs_per_batch(1);

  runtime::Options target_options;
  target_options.backend("llm")
      .enable_graph(false)
      .enable_speculative_decode(true)
      .num_speculative_tokens(4)
      .max_tokens_per_batch(17)
      .max_seqs_per_batch(5);
  runtime::Options draft_options = target_options;
  draft_options.is_draft_engine(true)
      .max_tokens_per_batch(9)
      .max_seqs_per_batch(3);
  const torch::Device device(Platform::type_torch(), /*index=*/0);
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  EplbInitWorker target(parallel_args, device, target_options);
  EplbInitWorker draft(parallel_args, device, draft_options);
  target_options.max_tokens_per_batch(99).max_seqs_per_batch(99);
  draft_options.max_tokens_per_batch(99).max_seqs_per_batch(99);

  const ModelContext target_context = target.make_context();
  const ModelContext draft_context = draft.make_context();
  scheduler_config.max_tokens_per_batch(2).max_seqs_per_batch(2);
  const ModelContext parallel_context =
      target_context.with_parallel_args(parallel_args);
  const ModelContext quant_context = draft_context.with_quant_args(QuantArgs{});
  EXPECT_EQ(target_context.batch_limits().max_tokens_per_batch, 17);
  EXPECT_EQ(target_context.batch_limits().max_seqs_per_batch, 5);
  EXPECT_EQ(parallel_context.batch_limits().max_tokens_per_batch, 17);
  EXPECT_EQ(parallel_context.batch_limits().max_seqs_per_batch, 5);
  EXPECT_EQ(draft_context.batch_limits().max_tokens_per_batch, 9);
  EXPECT_EQ(draft_context.batch_limits().max_seqs_per_batch, 3);
  EXPECT_EQ(quant_context.batch_limits().max_tokens_per_batch, 9);
  EXPECT_EQ(quant_context.batch_limits().max_seqs_per_batch, 3);
  EXPECT_EQ(target_context.num_decode_tokens_per_req(), 5);
  EXPECT_EQ(draft_context.num_decode_tokens_per_req(), 1);

  // Capture more rows than the conflicting singleton permits.
  ModelArgs capture_args;
  capture_args.hidden_size(2).layers_to_capture({0});
  const ModelContext* contexts[] = {&parallel_context, &quant_context};
  for (const ModelContext* context : contexts) {
    const int32_t tokens = context->batch_limits().max_tokens_per_batch;
    AuxHiddenCapture capture(
        capture_args, context->get_tensor_options(), tokens);
    const torch::Tensor hidden =
        torch::ones({tokens, 2}, context->get_tensor_options());
    capture.capture_layer(/*layer_idx=*/0, hidden, std::nullopt);
    const ModelOutput output = capture.finalize(hidden);
    ASSERT_TRUE(output.aux_hidden_states.defined());
    EXPECT_EQ(output.aux_hidden_states.sizes(), hidden.sizes());
    EXPECT_TRUE(torch::equal(output.aux_hidden_states, hidden));
  }
}

TEST_F(EplbWorkerOptionsTest,
       FiaDecodeFollowsIndependentTargetAndDraftOptions) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for worker construction.";
  }
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  const bool previous_fia_decode = execution_config.enable_fia_decode();
  ScopeGuard restore_config(
      [&]() { execution_config.enable_fia_decode(previous_fia_decode); });
  const torch::Device device(Platform::type_torch(), /*index=*/0);
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  for (const bool enable_fia_decode : {false, true}) {
    SCOPED_TRACE(enable_fia_decode);
    execution_config.enable_fia_decode(!enable_fia_decode);
    runtime::Options target_options;
    target_options.backend("llm").enable_fia_decode(enable_fia_decode);
    runtime::Options draft_options = target_options;
    draft_options.is_draft_engine(true).enable_fia_decode(!enable_fia_decode);
    EplbInitWorker target(parallel_args, device, target_options);
    EplbInitWorker draft(parallel_args, device, draft_options);
    target_options.enable_fia_decode(!enable_fia_decode);
    draft_options.enable_fia_decode(enable_fia_decode);

    const ModelContext target_context = target.make_context();
    const ModelContext draft_context = draft.make_context();
    execution_config.enable_fia_decode(enable_fia_decode);
    const ModelContext parallel_context =
        target_context.with_parallel_args(parallel_args);
    const ModelContext quant_context =
        draft_context.with_quant_args(QuantArgs{});
    EXPECT_EQ(target_context.enable_fia_decode(), enable_fia_decode);
    EXPECT_EQ(parallel_context.enable_fia_decode(), enable_fia_decode);
    EXPECT_EQ(draft_context.enable_fia_decode(), !enable_fia_decode);
    EXPECT_EQ(quant_context.enable_fia_decode(), !enable_fia_decode);
  }
}

TEST_F(EplbWorkerOptionsTest, EmptyVerifyShardPreservesSelectedPhase) {
  ParallelArgs parallel(
      /*rank=*/0, /*world_size=*/16, /*process_group=*/nullptr);
  parallel.dp_size(4);
  ModelContext target(parallel,
                      ModelArgs{},
                      QuantArgs{},
                      torch::TensorOptions().device(torch::kCPU),
                      /*num_speculative_tokens=*/5);
  target.set_model_impl("python");
  for (const BatchForwardType phase :
       {BatchForwardType::DECODE, BatchForwardType::CHUNKED_PREFILL}) {
    LlmForwardInput input;
    input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    prepare_dummy_input(input, target, phase);
    const auto& params = input.input_params;
    EXPECT_EQ(input.token_ids.numel(), 6);
    EXPECT_EQ(params.meta.num_sequences, 0);
    EXPECT_EQ(params.meta.execution_batch.num_reqs, 0);
    EXPECT_EQ(params.meta.execution_batch.num_tokens, 6);
    EXPECT_EQ(params.meta.batch_forward_type.value(), phase.value());
    EXPECT_EQ(params.meta.q_max_seq_len, phase.is_decode() ? 0 : 6);
    if (phase.is_chunked_prefill()) {
      EXPECT_EQ(params.attention.host.new_cache_slots,
                std::vector<int32_t>(6, -1));
    }
  }
}

TEST_F(EplbWorkerOptionsTest, ModelImplementationFollowsTargetAndDraftOptions) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for worker construction.";
  }
  const torch::Device device(Platform::type_torch(), /*index=*/0);
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  for (const std::string implementation : {"native", "python", "py", ""}) {
    SCOPED_TRACE(implementation);
    const bool is_python = ModelConfig::is_python_model_impl(implementation);
    ModelConfig::get_instance().model_impl(is_python ? "native" : "python");
    runtime::Options target_options;
    target_options.backend("llm").model_impl(implementation);
    runtime::Options draft_options = target_options;
    draft_options.is_draft_engine(true);
    EplbInitWorker target(parallel_args, device, target_options);
    EplbInitWorker draft(parallel_args, device, draft_options);
    target_options.model_impl("other");
    draft_options.model_impl("other");

    const ModelContext target_context = target.make_context();
    const ModelContext draft_context = draft.make_context();
    EXPECT_EQ(target_context.get_model_impl(), implementation);
    EXPECT_EQ(draft_context.get_model_impl(), implementation);
    const ModelContext derived_context =
        draft_context.with_quant_args(QuantArgs{});
    ModelConfig::get_instance().model_impl("changed_after_context_creation");
    EXPECT_EQ(derived_context.get_model_impl(), implementation);

    auto verify_dummy_input = [&]<typename Input>(const ModelContext& context) {
      Input input;
      auto& batch = input.input_params.meta.execution_batch;
      batch.num_reqs = 2;
      batch.num_tokens = 2;
      batch.num_scheduled_tokens = {1, 1};
      batch.num_computed_tokens = {5, 6};
      batch.is_prefilling = {false, false};
      batch.query_start_loc = {0, 1, 2};
      build_dummy_forward_input(input, /*query_width=*/3, context);
      EXPECT_EQ(input.token_ids.numel(), 3);
      EXPECT_EQ(input.token_ids.device(), device);
      EXPECT_EQ(input.positions.numel(), 3);
      EXPECT_EQ(input.input_params.embedding.linear_state_indices.numel(), 3);
      EXPECT_EQ(batch.num_reqs, is_python ? 0 : 2);
      EXPECT_EQ(batch.num_tokens, is_python ? 3 : 2);
      EXPECT_EQ(batch.num_scheduled_tokens.empty(), is_python);
      EXPECT_EQ(batch.num_computed_tokens.empty(), is_python);
      EXPECT_EQ(batch.is_prefilling.empty(), is_python);
      const std::vector<int32_t> expected_starts =
          is_python ? std::vector<int32_t>{0} : std::vector<int32_t>{0, 1, 2};
      EXPECT_EQ(batch.query_start_loc, expected_starts);
    };
    verify_dummy_input.template operator()<LlmForwardInput>(target_context);
    verify_dummy_input.template operator()<VlmForwardInput>(derived_context);
  }
}

template <typename Worker>
class EplbWorkerInitializationTest : public EplbWorkerOptionsTest {};
using EplbWorkers = testing::Types<LLMWorkerImpl, VLMWorkerImpl>;
TYPED_TEST_SUITE(EplbWorkerInitializationTest, EplbWorkers);

TYPED_TEST(EplbWorkerInitializationTest,
           LoadsFollowInjectedConfigAndExecutorBelongsToTarget) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for worker initialization.";
  }
  const torch::Device device(Platform::type_torch(), /*index=*/0);
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    EPLBConfig::get_instance()
        .enable_eplb(!enabled)
        .redundant_experts_num(99)
        .eplb_use_decode_only_load(false);
    EplbWorkerConfig config;
    config.enabled = enabled;
    config.redundant_experts_num = 3;
    config.use_decode_only_load = true;
    runtime::Options target_options;
    target_options.backend("llm")
        .enable_graph(false)
        .enable_speculative_decode(true)
        .num_speculative_tokens(4)
        .eplb_worker_config(config);
    runtime::Options draft_options = target_options;
    draft_options.is_draft_engine(true);
    EplbInitWorkerBase<TypeParam> target(parallel_args, device, target_options);
    EplbInitWorkerBase<TypeParam> draft(parallel_args, device, draft_options);
    target_options.eplb_worker_config(EplbWorkerConfig{});
    draft_options.eplb_worker_config(EplbWorkerConfig{});

    ASSERT_TRUE(target.initialize_model());
    ASSERT_TRUE(draft.initialize_model());
    EXPECT_EQ(target.has_eplb_executor(), enabled);
    EXPECT_FALSE(draft.has_eplb_executor());
    EXPECT_EQ(target.expert_load_data().defined(), enabled);
    EXPECT_EQ(draft.expert_load_data().defined(), enabled);
    if (!enabled) {
      continue;
    }
    const std::vector<int64_t> expected_shape{2, 7};
    ASSERT_TRUE(target.expert_load_data().defined());
    ASSERT_TRUE(draft.expert_load_data().defined());
    EXPECT_EQ(target.expert_load_data().sizes().vec(), expected_shape);
    EXPECT_EQ(draft.expert_load_data().sizes().vec(), expected_shape);
    EXPECT_EQ(target.expert_load_data().scalar_type(), torch::kInt64);
    EXPECT_EQ(draft.expert_load_data().scalar_type(), torch::kInt64);
    EXPECT_EQ(target.expert_load_data().device(), device);
    EXPECT_EQ(draft.expert_load_data().device(), device);
    EXPECT_NE(target.expert_load_data().data_ptr(),
              draft.expert_load_data().data_ptr());
    EXPECT_EQ(
        target.expert_load_data().count_nonzero().template item<int64_t>(), 0);
    EXPECT_EQ(draft.expert_load_data().count_nonzero().template item<int64_t>(),
              0);
  }
}

TYPED_TEST(EplbWorkerInitializationTest,
           NonDriverReportsLoadsAndPreparationInBothSyncModes) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for worker execution.";
  }
  using Input = std::conditional_t<std::is_same_v<TypeParam, LLMWorkerImpl>,
                                   LlmForwardInput,
                                   VlmForwardInput>;
  const torch::Device device(Platform::type_torch(), /*index=*/0);
  const ParallelArgs parallel_args(/*rank=*/0,
                                   /*world_size=*/1,
                                   /*process_group=*/nullptr);
  for (bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    runtime::Options options;
    options.backend(std::is_same_v<TypeParam, LLMWorkerImpl> ? "llm" : "vlm")
        .enable_graph(false)
        .enable_schedule_overlap(overlap)
        .eplb_worker_config(EplbWorkerConfig{.enabled = true});
    EplbInitWorkerBase<TypeParam> worker(parallel_args, device, options);
    ASSERT_TRUE(worker.initialize_model());
    worker.disable_result_driver();
    Device execution_device(device);
    auto stream = execution_device.get_stream_from_pool();
    Input input;
    input.token_ids = torch::tensor({1}, torch::kInt32);
    input.positions = torch::zeros_like(input.token_ids);
    input.input_params.meta.num_sequences = 1;
    input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    input.input_params.expert.eplb_info.prepare_layer_id = 0;
    input.input_params.expert.eplb_info.prepare_token = 19;
    input.input_params.expert.eplb_info.expert_ids = {0, 1, 2, 3};
    auto execute = [&]() {
      Input processed;
      worker.prepare_work_before_execute(input, processed);
      WorkerImpl& leaf = worker;
      auto output = overlap ? leaf.execute_no_sync_on_stream(
                                  processed,
                                  *stream,
                                  WorkerImpl::ForwardCompletion::RECORD_EVENT)
                            : leaf.step(processed);
      EXPECT_EQ(stream->synchronize(), 0);
      return output;
    };
    auto output = execute();
    ASSERT_TRUE(output.has_value());
    ASSERT_TRUE(output->expert_load_data.defined());
    EXPECT_TRUE(torch::equal(output->expert_load_data,
                             torch::full_like(worker.expert_load_data(), 7)));
    EXPECT_FALSE(output->logits.defined());
    input.input_params.expert.eplb_info = EplbInfo{};
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (output->prepared_token == -1 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      output = execute();
      ASSERT_TRUE(output.has_value());
    }
    EXPECT_EQ(output->prepared_token, 19);
    EXPECT_EQ(worker.model().prepares.load(), 1);
    input.input_params.expert.eplb_info.update_layer_id = 0;
    output = execute();
    ASSERT_TRUE(output.has_value());
    EXPECT_EQ(output->prepared_token, -1);
    EXPECT_EQ(worker.model().transfers, 1);
    EXPECT_EQ(worker.model().updates_at_forward, 0);
    EXPECT_EQ(worker.model().updates.load(), 1);
    if constexpr (std::is_same_v<TypeParam, VLMWorkerImpl>) {
      input = Input{};
      output = execute();
      ASSERT_TRUE(output.has_value());
      ASSERT_TRUE(output->expert_load_data.defined());
      EXPECT_EQ(
          output->expert_load_data.count_nonzero().template item<int64_t>(), 0);
      EXPECT_EQ(output->prepared_token, -1);
      if (overlap) {
        EXPECT_NE(output->ready_event, nullptr);
      }
    }
  }
}

}  // namespace
}  // namespace xllm
