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

#include <acl/acl.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/embedding_cache.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/transfer/kv_transfer.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/platform/device.h"
#include "core/platform/npu/npu_layer_synchronizer.h"
#include "core/runtime/dflash_worker_impl.h"
#include "core/runtime/llm_worker_impl.h"
#include "core/runtime/speculative_worker_impl.h"
#include "core/runtime/vlm_worker_impl.h"
#include "models/model_registry.h"

namespace xllm {
namespace {

using ForwardCompletion = WorkerImpl::ForwardCompletion;

template <typename T>
class ScopedConfigValue final {
 public:
  ScopedConfigValue(T& value, T new_value)
      : value_(value), old_value_(std::exchange(value, std::move(new_value))) {}

  ~ScopedConfigValue() { value_ = std::move(old_value_); }

 private:
  T& value_;
  T old_value_;
};

struct ForwardObservation {
  torch::Tensor hidden_states;
  torch::Tensor aux_hidden_states_;
  torch::Tensor logits;
  MtpTopkStatePtr mtp_topk_state;
  const SamplingParameters* sampling_params = nullptr;
  bool forward_saw_sampling_history = false;
  bool logits_saw_sampling_history = false;
  aclrtStream execution_stream = nullptr;
  bool weights_loaded = false;
  bool emit_hidden = true;
  std::function<void()> on_forward;
  std::shared_ptr<NPULayerEventRecorder> push_synchronizer;
};

class CompletionTestModel final : public CausalVLM {
 public:
  CompletionTestModel(const ModelContext& context,
                      std::shared_ptr<ForwardObservation> observation,
                      std::string executor_type)
      : options_(context.get_tensor_options()),
        observation_(std::move(observation)),
        executor_type_(std::move(executor_type)) {}

  // The shared fixture also serves LLM inputs, which have no vision domain.
  std::string executor_type() const override { return executor_type_; }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& /*positions*/,
                      std::vector<KVCache>& /*kv_caches*/,
                      const ModelParams& parameters) override {
    observation_->forward_saw_sampling_history =
        observation_->sampling_params != nullptr &&
        observation_->sampling_params->prefix_tokens().defined();
    observation_->execution_stream =
        c10_npu::getCurrentNPUStream(tokens.device().index()).stream();
    observation_->hidden_states = tokens.add(/*other=*/5).unsqueeze(/*dim=*/1);
    observation_->push_synchronizer = parameters.parallel.layer_synchronizer;
    if (observation_->push_synchronizer != nullptr) {
      EXPECT_TRUE(observation_->push_synchronizer->record_event(
          /*layer_index=*/0, options_.device().index()));
    }
    if (observation_->on_forward) {
      observation_->on_forward();
    }
    ModelOutput output;
    output.aux_hidden_states = observation_->aux_hidden_states_;
    output.mtp_topk_state = observation_->mtp_topk_state;
    if (observation_->emit_hidden) {
      output.hidden_states = observation_->hidden_states;
    }
    return output;
  }

  torch::Tensor logits(const torch::Tensor& /*hidden_states*/,
                       const torch::Tensor& /*selected_idxes*/) override {
    observation_->logits_saw_sampling_history =
        observation_->sampling_params != nullptr &&
        observation_->sampling_params->prefix_tokens().defined();
    return observation_->logits;
  }

  void load_model(std::unique_ptr<ModelLoader> /*loader*/) override {
    observation_->weights_loaded = true;
  }

  torch::Device device() const override { return options_.device(); }

  const torch::TensorOptions& options() const override { return options_; }

  void prepare_expert_weight(
      int32_t /*layer_id*/,
      const std::vector<int32_t>& /*expert_ids*/) override {}

  void update_expert_weight(int32_t /*layer_id*/) override {}

  MMDict encode(const ModelParams& /*parameters*/) override { return {}; }

  torch::Tensor get_input_embeddings(const torch::Tensor& /*input_ids*/,
                                     ModelParams& /*input_params*/) override {
    return {};
  }

 private:
  torch::TensorOptions options_;
  std::shared_ptr<ForwardObservation> observation_;
  std::string executor_type_;
};

class DeferredPushTransfer final : public KVTransfer {
 public:
  void register_kv_cache(const std::vector<KVCache>& caches,
                         const KVCacheShape&,
                         torch::ScalarType,
                         CacheNamespace) override {
    registered_layers_ = static_cast<int32_t>(caches.size());
  }
  int32_t registered_layers() const { return registered_layers_; }

  void get_cache_info(uint64_t& /*cluster_id*/,
                      std::string& /*addr*/) override {}
  bool link_clusters(const std::vector<uint64_t>& /*cluster_ids*/,
                     const std::vector<std::string>& /*remote_addrs*/,
                     const std::vector<uint16_t>& /*ports*/) override {
    return true;
  }
  bool unlink_cluster(const uint64_t& /*cluster_id*/,
                      const std::string& /*remote_addr*/,
                      const uint16_t /*port*/,
                      bool /*force*/) override {
    return true;
  }
  bool pull_kv_blocks(
      const uint64_t /*cluster_id*/,
      const std::string& /*addr*/,
      const std::vector<KVTransferMapping>& /*mappings*/) override {
    return true;
  }
  void merge_kv_blocks(
      std::unordered_map<std::string, KVCacheInfo>& /*infos*/,
      const std::vector<TransferKVInfo>& /*transfers*/) override {}
  std::vector<std::string> push_kv_blocks(
      std::unordered_map<std::string, KVCacheInfo>& /*infos*/,
      std::shared_ptr<KVPushSynchronizerImpl>& /*synchronizer*/,
      CacheNamespace,
      int32_t /*kv_split_rank*/,
      int32_t /*kv_split_size*/) override {
    return {};
  }
  folly::SemiFuture<std::vector<std::string>> push_kv_blocks_async(
      const std::vector<TransferKVInfo>& /*transfers*/,
      const ParallelArgs& /*parallel_args*/,
      std::shared_ptr<KVPushSynchronizerImpl> synchronizer,
      CacheNamespace cache_namespace) override {
    EXPECT_EQ(cache_namespace, CacheNamespace::MAIN);
    ++calls_;
    synchronizer_ = std::move(synchronizer);
    return completion_.getSemiFuture();
  }
  void finish(std::vector<std::string> failed_request_ids) {
    completion_.setValue(std::move(failed_request_ids));
  }
  int32_t calls() const { return calls_; }
  const std::shared_ptr<KVPushSynchronizerImpl>& synchronizer() const {
    return synchronizer_;
  }

 private:
  int32_t registered_layers_ = 0;
  int32_t calls_ = 0;
  folly::Promise<std::vector<std::string>> completion_;
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer_;
};

template <typename Worker>
class PushTestWorker final : public Worker {
 public:
  using Worker::Worker;

  bool allocate_registered_cache(const KVCacheShape& shape,
                                 std::shared_ptr<KVTransfer> transfer) {
    this->dtype_ = torch::kFloat32;
    auto layout =
        this->resolve_cache_layout(shape, std::nullopt, CacheNamespace::MAIN);
    return layout && this->allocate_kv_cache_with_transfer(std::move(transfer),
                                                           {shape, layout});
  }
  void disable_result_driver() {
    this->driver_ = false;
    this->dp_driver_ = false;
  }
};

enum class WorkerKind : int8_t { LLM, VLM };

class DFlashInputTestWorker final : public DFlashWorkerImpl {
 public:
  using DFlashWorkerImpl::DFlashWorkerImpl;
  using DFlashWorkerImpl::make_draft_query_input;
  using DFlashWorkerImpl::prepare_decode_input;

  void set_verified_batch() {
    embedding_cache_ = std::make_unique<EmbeddingCache>(/*total_nums=*/2);
    auto tokens =
        torch::tensor({{11, 12, -1, -1}, {21, 22, 23, -1}}, torch::kInt64);
    embedding_cache_->defer_target_context(
        /*embedding_ids=*/{0, 1},
        /*request_ids=*/{"finished", "continuing"},
        tokens,
        tokens,
        nullptr);
  }

  const runtime::Options& target_options() const { return impl_->options(); }
  const runtime::Options& draft_options() const {
    return draft_impl_->options();
  }

  void prepare_dummy(ForwardInput& input) {
    ::xllm::prepare_dummy_input(input, *impl_);
  }

  void set_hybrid_target_context(ModelContext context) {
    context.set_model_impl("python");
    this->impl_->context_ = std::move(context);
    this->target_is_hybrid_recurrent_ = true;
  }
};

TEST(DFlashInputTest, DraftPositionsFollowTargetAxesRegardlessOfTransport) {
  const torch::Device device(torch::kPrivateUse1, /*index=*/0);
  ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  runtime::Options options;
  options.backend(/*value=*/"vlm")
      .model_impl(/*value=*/"python")
      .draft_model_path(/*value=*/"draft")
      .speculative_algorithm(/*value=*/"DFlash2")
      .num_speculative_tokens(/*value=*/7)
      .block_size(/*value=*/128);
  DFlashInputTestWorker worker(parallel_args, device, options, WorkerType::VLM);

  ForwardInput text(/*is_multimodal=*/true);
  text.token_ids = torch::tensor({11, 12}, torch::kInt32);
  text.positions = torch::tensor({3, 4}, torch::kInt32);
  const auto text_draft = worker.make_draft_query_input(text);
  EXPECT_TRUE(torch::equal(text_draft.host_positions(), text.positions));

  ForwardInput rotary;
  rotary.token_ids = text.token_ids;
  rotary.positions = torch::tensor({{1, 1}, {0, 1}, {2, 3}}, torch::kInt32);
  rotary.input_params.attention.host.q_cu_seq_lens = {0, 2};
  rotary.input_params.attention.host.kv_seq_lens = {5};
  const auto rotary_draft = worker.make_draft_query_input(rotary);
  EXPECT_TRUE(torch::equal(rotary_draft.host_positions(), text.positions));
}

TEST(DFlashInputTest, ReorderedBatchAdvancesOnlyTheContinuingRequest) {
  const torch::Device device(torch::kPrivateUse1, /*index=*/0);
  ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  runtime::Options options;
  options.backend("llm")
      .model_impl("python")
      .draft_model_path(/*value=*/"draft")
      .speculative_algorithm("DFlash")
      .num_speculative_tokens(3)
      .enable_schedule_overlap(true);
  DFlashInputTestWorker worker(parallel_args, device, options);
  worker.set_verified_batch();

  ForwardInput raw;
  raw.input_params.meta.num_sequences = 2;
  raw.input_params.embedding.embedding_ids = {1, 0};
  raw.input_params.embedding.request_ids = {"continuing", "new"};
  raw.input_params.embedding.linear_state_ids = {1, 0};
  raw.input_params.attention.host.kv_seq_lens = {128, 9};
  raw.token_ids_host = torch::tensor({-1, 45}, torch::kInt32);
  raw.positions_host = torch::tensor({127, 8}, torch::kInt32);
  raw.sampling_params.min_token_positions() =
      torch::tensor({135, 10}, torch::kInt32);

  auto input = raw.clone();
  worker.prepare_decode_input(input);
  EXPECT_TRUE(torch::equal(input.token_ids_host, torch::tensor({23, 45})));
  EXPECT_TRUE(torch::equal(input.positions_host, torch::tensor({129, 8})));
  EXPECT_EQ(input.input_params.attention.host.kv_seq_lens,
            (std::vector<int32_t>{130, 9}));
  EXPECT_TRUE(torch::equal(input.sampling_params.min_tokens_remaining(),
                           torch::tensor({6, 2})));
  EXPECT_EQ(raw.input_params.attention.host.kv_seq_lens.front(), 128);
}

TEST(DFlashInputPaddingTest,
     IdleBlockTargetsRetainGraphCompatibleVerificationMetadata) {
  const auto verify_padding = [](const std::string& algorithm,
                                 bool is_multimodal) {
    const std::string backend = is_multimodal ? "vlm" : "llm";
    SCOPED_TRACE(backend);
    const torch::Device device(torch::kPrivateUse1, /*index=*/0);
    ParallelArgs parallel_args(
        /*rank=*/0, /*world_size=*/2, /*process_group=*/nullptr);
    parallel_args.dp_size(2);
    runtime::Options options;
    options.backend(backend)
        .model_impl("python")
        .model_path(/*value=*/"target")
        .draft_model_path(/*value=*/"draft")
        .speculative_algorithm(algorithm)
        .num_speculative_tokens(7)
        .block_size(128);
    DFlashInputTestWorker worker(
        parallel_args,
        device,
        options,
        is_multimodal ? WorkerType::VLM : WorkerType::LLM);
    EXPECT_EQ(worker.target_options().backend(), backend);
    EXPECT_EQ(worker.target_options().model_path(), "target");
    EXPECT_EQ(worker.target_options().cache_namespace(), CacheNamespace::MAIN);
    EXPECT_EQ(worker.draft_options().backend(), "llm");
    EXPECT_EQ(worker.draft_options().model_path(), "draft");
    EXPECT_EQ(worker.draft_options().cache_namespace(),
              CacheNamespace::SPEC_DRAFT);
    EXPECT_FALSE(worker.draft_options().enable_schedule_overlap());
    EXPECT_FALSE(worker.draft_options().enable_torch_compile());
    ModelArgs args;
    args.layer_types({"linear_attention", "full_attention"});
    worker.set_hybrid_target_context(
        ModelContext(parallel_args,
                     args,
                     QuantArgs{},
                     torch::TensorOptions().device(device),
                     options.num_speculative_tokens()));
    for (const bool is_decode : {false, true}) {
      SCOPED_TRACE(is_decode ? "decode" : "prefill");
      ForwardInput input(is_multimodal);
      input.token_ids = torch::empty(
          {0}, torch::TensorOptions().dtype(torch::kInt32).device(device));
      input.positions = torch::empty_like(input.token_ids);
      input.input_params.meta.batch_forward_type =
          is_decode ? BatchForwardType::DECODE
                    : BatchForwardType::CHUNKED_PREFILL;
      input.input_params.parallel.dp_global_token_nums = {0, 8};
      input.input_params.parallel.dp_is_decode =
          is_decode ? std::vector<int32_t>{1, 1} : std::vector<int32_t>{0, 0};

      worker.prepare_dummy(input);
      const auto metadata = layer::AttentionMetadataBuilder::build(
          input.input_params, /*enable_mla=*/false);
      EXPECT_EQ(input.input_params.meta.num_sequences, 0);
      EXPECT_EQ(input.token_ids.numel(), 8);
      EXPECT_TRUE(torch::all(metadata.slot_mapping == -1).item<bool>());
      if (is_decode) {
        EXPECT_FALSE(metadata.is_prefill() || metadata.is_chunked_prefill());
        ASSERT_TRUE(metadata.block_table.defined());
        EXPECT_EQ(metadata.block_table.size(/*dim=*/0), 1);
        EXPECT_EQ(metadata.kv_seq_lens_host_vec, (std::vector<int64_t>{8}));
      } else {
        EXPECT_TRUE(metadata.is_chunked_prefill());
      }
    }
  };
  for (const std::string algorithm : {"DFlash2", "DSpark"}) {
    SCOPED_TRACE(algorithm);
    verify_padding(algorithm, /*is_multimodal=*/false);
    verify_padding(algorithm, /*is_multimodal=*/true);
  }
}

TEST(SpeculativeInputTest, IdleMtpPrefillProvidesPagedMlaTable) {
  const torch::Device device(torch::kPrivateUse1, /*index=*/0);
  ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/2, /*process_group=*/nullptr);
  parallel_args.dp_size(2);
  runtime::Options options;
  options.backend("llm")
      .model_impl("python")
      .speculative_algorithm("MTP")
      .num_speculative_tokens(3);
  LLMWorkerImpl target(parallel_args, device, options);
  target.context_ = ModelContext(parallel_args,
                                 ModelArgs{},
                                 QuantArgs{},
                                 torch::TensorOptions().device(device),
                                 options.num_speculative_tokens());
  target.context_.set_model_impl(options.model_impl());
  ForwardInput input;
  input.input_params.meta.batch_forward_type = BatchForwardType::PREFILL;
  input.input_params.parallel.dp_global_token_nums = {0, 8};

  ::xllm::prepare_dummy_input(input, target);
  const auto metadata = layer::AttentionMetadataBuilder::build(
      input.input_params, /*enable_mla=*/true);
  EXPECT_EQ(input.input_params.meta.num_sequences, 0);
  EXPECT_TRUE(metadata.is_chunked_prefill());
  EXPECT_EQ(metadata.slot_mapping.numel(), 4);
  EXPECT_TRUE(torch::all(metadata.slot_mapping == kPadSlotId).item<bool>());
  ASSERT_TRUE(metadata.block_table.defined());
  EXPECT_EQ(metadata.block_table.device(), device);
  EXPECT_EQ(metadata.block_table.sizes(), torch::IntArrayRef({1, 1}));
  EXPECT_EQ(metadata.block_table.item<int32_t>(), kPaddingBlockId);
}

using CompletionCase = std::tuple<WorkerKind, ForwardCompletion, bool>;

class WorkerForwardCompletionTest
    : public ::testing::TestWithParam<CompletionCase> {
 protected:
  template <typename Worker, typename Input>
  void verify_completion(const std::string& backend) {
    const ForwardCompletion completion = std::get<1>(GetParam());
    const bool overlap_enabled = std::get<2>(GetParam());
    const torch::Device device(torch::kPrivateUse1, /*index=*/0);
    const ParallelArgs parallel_args(/*rank=*/0,
                                     /*world_size=*/1,
                                     /*process_group=*/nullptr);
    runtime::Options options;
    options.backend(backend);
    options.enable_schedule_overlap(overlap_enabled);
    options.enable_graph(false);
    Worker worker(parallel_args, device, options);
    Device execution_device(device);
    std::unique_ptr<Stream> stream = execution_device.get_stream_from_pool();

    auto observation = std::make_shared<ForwardObservation>();
    ASSERT_TRUE(
        initialize_model(worker, parallel_args, device, backend, observation));

    auto owner_released = std::make_shared<std::atomic<bool>>(false);
    Input input(/*is_multimodal=*/backend == "vlm");
    {
      auto guard = stream->set_stream_guard();
      input.token_ids = torch::tensor(
          {7}, torch::TensorOptions().dtype(torch::kInt32).device(device));
      input.positions = torch::zeros_like(input.token_ids);
    }
    input.input_params.meta.num_sequences = 1;
    input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    auto owner = std::make_unique<int32_t>(42);
    input.runtime.retained_device_tensors.emplace_back(torch::from_blob(
        owner.release(),
        {1},
        [owner_released](void* data) {
          delete static_cast<int32_t*>(data);
          owner_released->store(true);
        },
        torch::TensorOptions().dtype(torch::kInt32)));

    WorkerImpl& leaf = worker;
    std::optional<ForwardOutput> output =
        leaf.execute_no_sync_on_stream(input, *stream, completion);
    input.runtime.retained_device_tensors.clear();
    const bool owner_released_before_completion = owner_released->load();
    bool event_synchronized = true;
    if (output.has_value() && output->ready_event != nullptr) {
      event_synchronized = output->ready_event->synchronize();
    }
    const int32_t stream_result = stream->synchronize();

    EXPECT_EQ(observation->execution_stream, stream->get_stream()->stream());
    EXPECT_FALSE(observation->weights_loaded);
    EXPECT_FALSE(owner_released_before_completion);
    EXPECT_EQ(stream_result, 0);
    ASSERT_TRUE(output.has_value());
    if (completion == ForwardCompletion::RECORD_EVENT) {
      ASSERT_NE(output->ready_event, nullptr);
      EXPECT_TRUE(event_synchronized);
    } else {
      EXPECT_EQ(output->ready_event, nullptr);
    }
    ASSERT_EQ(output->retained_inputs.size(), 1);
    auto retained =
        std::static_pointer_cast<const Input>(output->retained_inputs.front());
    ASSERT_EQ(retained->runtime.retained_device_tensors.size(), 1);
    EXPECT_EQ(retained->runtime.retained_device_tensors.front()
                  .template item<int32_t>(),
              42);
    EXPECT_EQ(
        observation->hidden_states.to(torch::kCPU).template item<int32_t>(),
        12);
    EXPECT_FALSE(owner_released->load());
    retained.reset();
    output.reset();
    EXPECT_TRUE(owner_released->load());
  }

  template <typename Worker, typename Input>
  void verify_sampling_history(const std::string& backend) {
    const ForwardCompletion completion = std::get<1>(GetParam());
    const torch::Device device(torch::kPrivateUse1, /*index=*/0);
    const ParallelArgs parallel_args(/*rank=*/0,
                                     /*world_size=*/1,
                                     /*process_group=*/nullptr);
    runtime::Options options;
    options.backend(backend);
    options.enable_schedule_overlap(std::get<2>(GetParam()));
    options.enable_graph(false);
    Worker worker(parallel_args, device, options);
    Device execution_device(device);
    std::unique_ptr<Stream> stream = execution_device.get_stream_from_pool();
    auto observation = std::make_shared<ForwardObservation>();
    ASSERT_TRUE(
        initialize_model(worker, parallel_args, device, backend, observation));

    Input input(/*is_multimodal=*/backend == "vlm");
    torch::Tensor prior_tokens;
    {
      auto guard = stream->set_stream_guard();
      const auto int_options =
          torch::TensorOptions().dtype(torch::kInt32).device(device);
      const auto long_options = int_options.dtype(torch::kInt64);
      const auto float_options = int_options.dtype(torch::kFloat32);
      input.token_ids = torch::tensor({2, 1, 7}, int_options);
      input.positions = torch::zeros_like(input.token_ids);
      input.input_params.meta.num_sequences = 3;
      input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
      // Reorder continuing rows and leave the inserted row without history.
      input.sample_prior_output_rows = {1, 0, -1};
      auto& sampling = input.sampling_params;
      sampling.logits_indices() = torch::arange(3, long_options);
      sampling.bad_words() =
          torch::tensor({{{2, 3}}, {{2, 3}}, {{2, 3}}}, long_options);
      sampling.bad_word_suffix() = torch::full({3, 1}, -1, long_options);
      sampling.repetition_penalties() =
          torch::tensor({1.0F, 2.0F, 1.0F}, float_options);
      sampling.frequency_penalties() =
          torch::tensor({0.0F, 1.0F, 0.0F}, float_options);
      sampling.presence_penalties() =
          torch::tensor({0.0F, 1.0F, 0.0F}, float_options);
      sampling.unique_token_ids() = torch::zeros({3, 1}, long_options);
      sampling.unique_token_counts() = torch::zeros({3, 1}, int_options);
      sampling.unique_token_ids_lens() = torch::zeros({3}, int_options);
      sampling.seeds() = torch::tensor({100, 200, 300}, long_options);
      sampling.seed_offsets() = torch::tensor({7, 11, 13}, long_options);
      prior_tokens = torch::tensor({{1, 1}, {2, -1}}, int_options);
      // History must block token 3 in row zero and penalize token 1 enough
      // to select token 2 in row one. The inserted row still selects token 3.
      observation->logits = torch::tensor({{4.0F, 0.0F, 0.0F, 10.0F},
                                           {0.0F, 8.0F, 2.0F, 0.0F},
                                           {3.0F, 0.0F, 0.0F, 8.0F}},
                                          float_options);
    }
    observation->sampling_params = &input.sampling_params;
    WorkerImpl& leaf = worker;
    std::optional<ForwardOutput> output = leaf.execute_no_sync_on_stream(
        input, *stream, completion, [&input, &prior_tokens]() {
          advance_sampling_history(input.sampling_params,
                                   prior_tokens,
                                   torch::tensor(input.sample_prior_output_rows,
                                                 /*options=*/torch::kLong)
                                       .to(prior_tokens.device()));
        });
    EXPECT_EQ(stream->synchronize(), 0);

    ASSERT_TRUE(output.has_value());
    ASSERT_TRUE(output->sample_output.next_tokens.defined());
    EXPECT_FALSE(observation->forward_saw_sampling_history);
    EXPECT_FALSE(observation->logits_saw_sampling_history);
    EXPECT_TRUE(torch::equal(output->sample_output.next_tokens.to(torch::kCPU),
                             torch::tensor({0, 2, 3}, torch::kInt64)));
    EXPECT_TRUE(torch::equal(
        input.sampling_params.prefix_tokens().to(torch::kCPU),
        torch::tensor({{2, -1}, {1, 1}, {-1, -1}}, torch::kInt64)));
    EXPECT_TRUE(
        torch::equal(input.sampling_params.bad_word_suffix().to(torch::kCPU),
                     torch::tensor({{2}, {1}, {-1}}, torch::kInt64)));
    EXPECT_TRUE(
        torch::equal(input.sampling_params.seed_offsets().to(torch::kCPU),
                     torch::tensor({8, 13, 13}, torch::kInt64)));
  }

  template <typename Worker>
  void verify_min_tokens(const std::string& backend) {
    const bool overlap = std::get<2>(GetParam());
    const torch::Device device(torch::kPrivateUse1, /*index=*/0);
    const ParallelArgs parallel_args(
        /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
    runtime::Options options;
    options.backend(backend).enable_schedule_overlap(overlap).enable_graph(
        false);
    Worker worker(parallel_args, device, options);
    auto observation = std::make_shared<ForwardObservation>();
    ASSERT_TRUE(
        initialize_model(worker, parallel_args, device, backend, observation));

    Device execution_device(device);
    auto stream = execution_device.current_stream();
    for (const bool use_mrope : {false, true}) {
      SCOPED_TRACE(use_mrope);
      ForwardInput input(/*is_multimodal=*/backend == "vlm");
      auto& params = input.input_params;
      params.meta.num_sequences = 3;
      params.meta.batch_forward_type = BatchForwardType::PREFILL;
      const auto integers =
          torch::TensorOptions().device(device).dtype(torch::kInt32);
      const auto longs = integers.dtype(torch::kInt64);
      input.token_ids = torch::tensor({1, 2, 3, 4, 5}, integers);
      // The middle chunk has no logits. The selected tokens are at logical
      // positions 6 and 7 even when the rotary coordinates are compressed.
      input.positions = use_mrope ? torch::zeros({3, 5}, integers)
                                  : torch::tensor({5, 6, 3, 4, 7}, integers);
      params.attention.device.q_cu_seq_lens =
          torch::tensor({0, 2, 4, 5}, integers);
      params.attention.device.kv_seq_lens = torch::tensor({7, 5, 8}, integers);
      auto& sampling = input.sampling_params;
      sampling.logits_indices() = torch::tensor({1, 4}, integers);
      sampling.min_token_positions() = torch::tensor({7, 7}, longs);
      sampling.min_token_ids() = torch::tensor({{2}, {2}}, longs);
      sampling.min_tokens_remaining() = torch::tensor({0, 1}, longs);
      observation->logits =
          torch::tensor({{0.0F, 1.0F, 9.0F}, {0.0F, 1.0F, 9.0F}},
                        integers.dtype(torch::kFloat32));
      auto output = overlap ? worker.execute_no_sync_on_stream(
                                  input, *stream, std::get<1>(GetParam()))
                            : worker.step(input);
      ASSERT_EQ(stream->synchronize(), 0);
      ASSERT_TRUE(output.has_value());
      EXPECT_TRUE(torch::equal(output->sample_output.next_tokens.cpu(),
                               torch::tensor({1, 2}, torch::kInt64)));
      EXPECT_TRUE(torch::equal(sampling.min_tokens_remaining().cpu(),
                               torch::tensor({0, 1}, torch::kInt64)));
    }
  }

  template <typename Worker, typename Input>
  void verify_kv_push(const std::string& backend,
                      bool emit_hidden,
                      bool non_driver) {
    const ForwardCompletion completion = std::get<1>(GetParam());
    const torch::Device device(torch::kPrivateUse1, /*index=*/0);
    const ParallelArgs parallel_args(/*rank=*/0,
                                     /*world_size=*/1,
                                     /*process_group=*/nullptr);
    runtime::Options options;
    options.backend(backend)
        .enable_schedule_overlap(std::get<2>(GetParam()))
        .enable_graph(false)
        .enable_disagg_pd(true)
        .instance_role(InstanceRole::PREFILL)
        .block_size(4);
    PushTestWorker<Worker> worker(parallel_args, device, options);
    Device execution_device(device);
    std::unique_ptr<Stream> stream = execution_device.get_stream_from_pool();
    auto observation = std::make_shared<ForwardObservation>();
    observation->emit_hidden = emit_hidden;
    ASSERT_TRUE(
        initialize_model(worker, parallel_args, device, backend, observation));
    if (non_driver) {
      worker.disable_result_driver();
    }
    auto transfer = std::make_shared<DeferredPushTransfer>();
    KVCacheCapacity capacity;
    capacity.n_blocks(2).block_size(4);
    const KVCacheShape shape(
        capacity, worker.context_.get_model_args(), /*world_size=*/1);
    ASSERT_TRUE(worker.allocate_registered_cache(shape, transfer));
    EXPECT_EQ(transfer->registered_layers(), 1);
    Input input(/*is_multimodal=*/backend == "vlm");
    {
      auto guard = stream->set_stream_guard();
      input.token_ids = torch::tensor(
          {7}, torch::TensorOptions().dtype(torch::kInt32).device(device));
      input.positions = torch::zeros_like(input.token_ids);
    }
    input.input_params.meta.num_sequences = 1;
    input.input_params.meta.batch_forward_type = BatchForwardType::PREFILL;
    TransferKVInfo info;
    info.request_id = "request";
    input.transfer_kv_infos.emplace_back(std::move(info));
    std::promise<void> forward_entered;
    std::future<void> entered = forward_entered.get_future();
    observation->on_forward = [&]() { forward_entered.set_value(); };
    WorkerImpl& leaf = worker;
    auto result = std::async(std::launch::async, [&]() {
      return leaf.execute_no_sync_on_stream(input, *stream, completion);
    });
    EXPECT_EQ(entered.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(50)),
              std::future_status::timeout);
    transfer->finish({});
    result.get();
    EXPECT_EQ(stream->synchronize(), 0);
    EXPECT_EQ(transfer->calls(), 1);
    ASSERT_NE(transfer->synchronizer(), nullptr);
    EXPECT_EQ(transfer->synchronizer()->get_event_size(), 1u);
    EXPECT_EQ(observation->push_synchronizer, transfer->synchronizer());
  }

  template <typename Worker, typename Input>
  void verify_speculative_outputs(const std::string& backend) {
    const torch::Device device(torch::kPrivateUse1, /*index=*/0);
    const ParallelArgs parallel_args(/*rank=*/0,
                                     /*world_size=*/1,
                                     /*process_group=*/nullptr);
    runtime::Options options;
    options.backend(backend)
        .enable_graph(/*value=*/false)
        .enable_schedule_overlap(std::get<2>(GetParam()))
        .num_speculative_tokens(/*value=*/1);
    Worker worker(parallel_args, device, options);
    Device execution_device(device);
    auto stream = execution_device.get_stream_from_pool();
    auto observation = std::make_shared<ForwardObservation>();
    ASSERT_TRUE(
        initialize_model(worker, parallel_args, device, backend, observation));
    Input input(/*is_multimodal=*/backend == "vlm");
    {
      auto guard = stream->set_stream_guard();
      const auto integers =
          torch::TensorOptions().dtype(torch::kInt32).device(device);
      input.token_ids = torch::tensor({2, 7, 4}, integers);
      input.positions = torch::zeros_like(input.token_ids);
      input.sampling_params.logits_indices() =
          torch::tensor({2, 0, 1}, integers.dtype(torch::kLong));
      observation->logits =
          torch::zeros({3, 5}, integers.dtype(torch::kFloat32));
      observation->mtp_topk_state =
          MtpTopkState::from_tensor(torch::tensor({{3}, {1}, {2}}, integers));
    }
    input.input_params.meta.num_sequences = 3;
    input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    input.lm_head_output = LmHeadOutput::LOGITS_AND_HIDDEN;
    input.skip_sampling_for_logits_only = true;
    WorkerImpl& leaf = worker;
    auto output =
        leaf.execute_no_sync_on_stream(input, *stream, std::get<1>(GetParam()));
    ASSERT_EQ(stream->synchronize(), 0);
    ASSERT_TRUE(output.has_value());
    ASSERT_TRUE(output->selected_hidden.defined());
    // Equal row counts still require the non-identity logits permutation.
    EXPECT_TRUE(torch::equal(output->selected_hidden.to(torch::kCPU),
                             torch::tensor({{9}, {7}, {12}}, torch::kInt32)));
    EXPECT_EQ(output->mtp_topk_state, observation->mtp_topk_state);
    EXPECT_TRUE(torch::equal(output->logits, observation->logits));
    EXPECT_FALSE(output->sample_output.next_tokens.defined());
    EXPECT_EQ(output->sample_output.embeddings.data_ptr(),
              output->selected_hidden.data_ptr());

    input.lm_head_output = LmHeadOutput::HIDDEN_ONLY;
    output =
        leaf.execute_no_sync_on_stream(input, *stream, std::get<1>(GetParam()));
    ASSERT_EQ(stream->synchronize(), 0);
    ASSERT_TRUE(output.has_value());
    EXPECT_FALSE(output->logits.defined());
    EXPECT_FALSE(output->sample_output.next_tokens.defined());
    EXPECT_TRUE(torch::equal(output->selected_hidden.to(torch::kCPU),
                             torch::tensor({{9}, {7}, {12}}, torch::kInt32)));

    {
      auto guard = stream->set_stream_guard();
      observation->aux_hidden_states_ =
          torch::tensor({{11}, {12}, {13}}, input.token_ids.options());
    }
    input.input_params.meta.batch_forward_type = BatchForwardType::PREFILL;
    input.lm_head_output = LmHeadOutput::LOGITS;
    output =
        leaf.execute_no_sync_on_stream(input, *stream, std::get<1>(GetParam()));
    ASSERT_EQ(stream->synchronize(), 0);
    ASSERT_TRUE(output.has_value());
    EXPECT_FALSE(output->selected_hidden.defined());
    EXPECT_EQ(output->sample_output.embeddings.data_ptr(),
              observation->aux_hidden_states_.data_ptr());
    EXPECT_TRUE(torch::equal(
        output->sample_output.selected_embeddings.to(/*device=*/torch::kCPU),
        torch::tensor({{13}, {11}, {12}}, /*options=*/torch::kInt32)));
  }

 private:
  bool initialize_model(
      WorkerImpl& worker,
      const ParallelArgs& parallel_args,
      const torch::Device& device,
      const std::string& backend,
      const std::shared_ptr<ForwardObservation>& observation) {
    static std::atomic<int32_t> next_model_id{0};
    const std::string model_name = "worker_forward_completion_" + backend +
                                   "_" +
                                   std::to_string(next_model_id.fetch_add(1));
    const std::weak_ptr<ForwardObservation> weak_observation = observation;
    const auto make_model = [weak_observation,
                             backend](const ModelContext& context) {
      return std::make_unique<CompletionTestModel>(
          context, weak_observation.lock(), backend);
    };
    if (!ModelRegistry::register_causallm_factory(
            model_name, "native", make_model)) {
      return false;
    }
    if (!ModelRegistry::register_causalvlm_factory(
            model_name, "native", make_model)) {
      return false;
    }
    ModelArgs args;
    args.model_type(model_name)
        .n_layers(1)
        .hidden_size(16)
        .n_heads(2)
        .n_kv_heads(1)
        .head_dim(8);
    ModelContext context(parallel_args,
                         args,
                         QuantArgs{},
                         torch::TensorOptions().device(device));
    context.set_model_impl("native");
    worker.context_ = std::move(context);
    return worker.init_model(worker.context_);
  }

  ScopedConfigValue<bool> rolling_load_{
      LoadConfig::get_instance().enable_rolling_load(),
      false};
  ScopedConfigValue<bool> virtual_memory_{
      KVCacheConfig::get_instance().enable_vmm_kvcache(),
      false};
  ScopedConfigValue<bool> eplb_{EPLBConfig::get_instance().enable_eplb(),
                                false};
  ScopedConfigValue<bool> graph_{ExecutionConfig::get_instance().enable_graph(),
                                 false};
  ScopedConfigValue<std::string> model_impl_{
      ModelConfig::get_instance().model_impl(),
      "native"};
  ScopedConfigValue<std::string> kernel_backend_{
      KernelConfig::get_instance().npu_kernel_backend(),
      "TORCH"};
};

TEST_P(WorkerForwardCompletionTest, HonorsCompletionAndRetainsInputOwners) {
  if (std::get<0>(GetParam()) == WorkerKind::LLM) {
    verify_completion<LLMWorkerImpl, ForwardInput>("llm");
  } else {
    verify_completion<VLMWorkerImpl, ForwardInput>("vlm");
  }
}

TEST_P(WorkerForwardCompletionTest, PreparesSamplingAfterForwardAndLogits) {
  if (std::get<0>(GetParam()) == WorkerKind::LLM) {
    verify_sampling_history<LLMWorkerImpl, ForwardInput>("llm");
  } else {
    verify_sampling_history<VLMWorkerImpl, ForwardInput>("vlm");
  }
}

TEST_P(WorkerForwardCompletionTest, AllowsEosAtTheMinimumLogicalPosition) {
  if (std::get<0>(GetParam()) == WorkerKind::LLM) {
    verify_min_tokens<LLMWorkerImpl>("llm");
  } else {
    verify_min_tokens<VLMWorkerImpl>("vlm");
  }
}

TEST_P(WorkerForwardCompletionTest,
       PreservesSpeculativeHiddenSelectionAndTopkState) {
  if (std::get<0>(GetParam()) == WorkerKind::LLM) {
    verify_speculative_outputs<LLMWorkerImpl, ForwardInput>("llm");
  } else {
    verify_speculative_outputs<VLMWorkerImpl, ForwardInput>("vlm");
  }
}

TEST_P(WorkerForwardCompletionTest, WaitsForKVPushBeforeReturning) {
  if (std::get<0>(GetParam()) == WorkerKind::LLM) {
    verify_kv_push<LLMWorkerImpl, ForwardInput>("llm",
                                                /*emit_hidden=*/true,
                                                /*non_driver=*/false);
  } else {
    verify_kv_push<VLMWorkerImpl, ForwardInput>("vlm",
                                                /*emit_hidden=*/true,
                                                /*non_driver=*/false);
  }
}

TEST_P(WorkerForwardCompletionTest, NonDriverWaitsForKVPush) {
  if (std::get<0>(GetParam()) == WorkerKind::LLM) {
    verify_kv_push<LLMWorkerImpl, ForwardInput>("llm",
                                                /*emit_hidden=*/true,
                                                /*non_driver=*/true);
  } else {
    verify_kv_push<VLMWorkerImpl, ForwardInput>("vlm",
                                                /*emit_hidden=*/true,
                                                /*non_driver=*/true);
  }
}

TEST_P(WorkerForwardCompletionTest, WaitsForKVPushWithoutHiddenOutput) {
  if (std::get<0>(GetParam()) == WorkerKind::LLM) {
    verify_kv_push<LLMWorkerImpl, ForwardInput>("llm",
                                                /*emit_hidden=*/false,
                                                /*non_driver=*/false);
  } else {
    verify_kv_push<VLMWorkerImpl, ForwardInput>("vlm",
                                                /*emit_hidden=*/false,
                                                /*non_driver=*/false);
  }
}

INSTANTIATE_TEST_SUITE_P(
    LeafWorkers,
    WorkerForwardCompletionTest,
    ::testing::Combine(::testing::Values(WorkerKind::LLM, WorkerKind::VLM),
                       ::testing::Values(ForwardCompletion::CALLER_MANAGED,
                                         ForwardCompletion::RECORD_EVENT),
                       ::testing::Bool()),
    [](const ::testing::TestParamInfo<CompletionCase>& info) {
      const std::string worker =
          std::get<0>(info.param) == WorkerKind::LLM ? "Llm" : "Vlm";
      const std::string completion =
          std::get<1>(info.param) == ForwardCompletion::RECORD_EVENT
              ? "RecordEvent"
              : "CallerManaged";
      const std::string overlap =
          std::get<2>(info.param) ? "OverlapEnabled" : "OverlapDisabled";
      return worker + completion + overlap;
    });

}  // namespace
}  // namespace xllm
