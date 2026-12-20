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

#include "core/framework/batch/batch.h"

#include <absl/time/clock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/common/scheduler_task_queue.h"
#include "core/disaggregation/pd_connector.h"
#include "core/distributed_runtime/worker_model_codec.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/batch/forward_input_builder.h"
#include "core/framework/batch/shared_kv_mapping_tracker.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/request/request_output.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/composite_block_manager.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/events/kv_cache_event_journal.h"
#include "core/kv_cache/layout/cache_table_layout.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/prefix/block_hasher.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#include "core/transport/shared_memory_transport.h"
#include "core/util/scope_guard.h"
#include "core/util/slice.h"
#include "core/util/tensor_helper.h"
#include "core/util/utils.h"
#include "framework/block/grouped_cache_test_utils.h"
#include "framework/config/service_config.h"
#include "framework/model/model_args.h"
#include "framework/request/stopping_checker.h"
#include "framework/sampling/sampling_params.h"
#include "framework/speculative/rejection_sampler.h"
#include "framework/tokenizer/tokenizer.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "runtime/dit_forward_params.h"
#include "tests/core/framework/sampling/sampling_test_utils.h"
#include "worker.pb.h"

namespace xllm {

template <typename T>
bool equal(const torch::Tensor& t, const std::vector<T>& d) {
  auto flatten_t = t.flatten();
  if (flatten_t.size(0) != d.size()) {
    return false;
  }
  for (int i = 0; i < d.size(); i++) {
    if (flatten_t[i].item<T>() != d[i]) {
      return false;
    }
  }
  return true;
}

RawSampleOutput make_raw_sample_output(int64_t token_id,
                                       std::optional<float> logprob,
                                       std::vector<int64_t> top_tokens = {},
                                       std::vector<float> top_logprobs = {},
                                       std::vector<float> embeddings = {}) {
  RawToken raw_token;
  raw_token.id = token_id;
  raw_token.logprob = logprob;
  raw_token.top_tokens = std::move(top_tokens);
  raw_token.top_logprobs = std::move(top_logprobs);
  raw_token.embeddings = std::move(embeddings);

  RawSampleOutput raw_output;
  raw_output.tokens.push_back(std::move(raw_token));
  return raw_output;
}

namespace {

class TokenIdTokenizer final : public Tokenizer {
 public:
  std::string decode(const Slice<int32_t>& ids, bool) const override {
    return std::to_string(ids[0]);
  }
};

KVTransferMapping make_mapping(BlockType block_type,
                               const std::vector<uint64_t>& remote_ids) {
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(block_type);
  mapping.remote_ids = remote_ids;
  return mapping;
}

const KVTransferMapping& find_mapping(const TransferKVInfo& info,
                                      BlockType block_type) {
  const int32_t group_id = cache_group_id(block_type);
  for (const KVTransferMapping& mapping : info.mappings) {
    if (mapping.group_id == group_id) {
      return mapping;
    }
  }
  ADD_FAILURE() << "Missing mapping for group_id=" << group_id;
  static const KVTransferMapping empty_mapping;
  return empty_mapping;
}

void mount_linear_source_for_test(Sequence& sequence,
                                  Block source,
                                  BlockManagerImpl& manager) {
  std::vector<Block>* held_blocks =
      sequence.kv_state().mutable_blocks(BlockType::LINEAR);
  Block output =
      held_blocks->empty() ? Block() : std::move(held_blocks->back());
  if (!output.is_valid()) {
    std::vector<Block> allocated = manager.allocate(1);
    CHECK_EQ(allocated.size(), 1u);
    output = std::move(allocated.front());
  }
  std::vector<Block> blocks;
  blocks.reserve(1);
  blocks.emplace_back(std::move(source));
  sequence.kv_state().replace_composite_blocks(
      BlockType::LINEAR, std::move(blocks), 0, 0);
  std::vector<Block> output_blocks;
  output_blocks.reserve(1);
  output_blocks.emplace_back(std::move(output));
  sequence.add_blocks(BlockType::LINEAR, std::move(output_blocks));
}

void release_linear_source_for_test(Sequence& sequence) {
  std::vector<Block>* blocks =
      sequence.kv_state().mutable_blocks(BlockType::LINEAR);
  CHECK_GE(blocks->size(), 2u);
  blocks->erase(blocks->begin());
}

Sequence make_basic_sequence(const std::vector<int32_t>& prompt_token_ids,
                             MMData mm_data = {}) {
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker;

  SequenceParams seq_params;
  seq_params.seq_capacity = prompt_token_ids.size() + 8;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;

  IncrementalDecoder decoder(/*prompt=*/"",
                             /*num_prompt_tokens=*/prompt_token_ids.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(/*index=*/0,
                  prompt_token_ids,
                  /*input_embedding=*/torch::Tensor(),
                  std::move(mm_data),
                  decoder,
                  seq_params);
}

Sequence make_overlap_sequence(const std::vector<int32_t>& prompt_token_ids,
                               size_t seq_capacity,
                               RequestSamplingParam* sampling_param,
                               StoppingChecker* stopping_checker,
                               const std::string& request_id = "",
                               size_t sequence_index = 0) {
  SequenceParams seq_params;
  seq_params.seq_capacity = seq_capacity;
  seq_params.stopping_checker = stopping_checker;
  seq_params.sampling_param = sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = true;
  seq_params.request_id = request_id;

  IncrementalDecoder decoder(/*prompt=*/"",
                             /*num_prompt_tokens=*/prompt_token_ids.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(/*index=*/sequence_index,
                  prompt_token_ids,
                  /*input_embedding=*/torch::Tensor(),
                  /*mm_data=*/MMData(),
                  decoder,
                  seq_params);
}

class ScopedPrefillChunkStride final {
 public:
  explicit ScopedPrefillChunkStride(int32_t chunk_stride)
      : previous_(SchedulerConfig::get_instance()
                      .max_tokens_per_chunk_for_prefill()) {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(
        chunk_stride);
  }

  ~ScopedPrefillChunkStride() {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(previous_);
  }

 private:
  int32_t previous_;
};

class ScopedScheduleOverlap final {
 public:
  explicit ScopedScheduleOverlap(bool enabled)
      : previous_(SchedulerConfig::get_instance().enable_schedule_overlap()) {
    SchedulerConfig::get_instance().enable_schedule_overlap(enabled);
  }

  ~ScopedScheduleOverlap() {
    SchedulerConfig::get_instance().enable_schedule_overlap(previous_);
  }

 private:
  bool previous_;
};

class BatchSpeculativeStatsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    original_overlap_ =
        SchedulerConfig::get_instance().enable_schedule_overlap();
    original_chunked_prefill_ =
        SchedulerConfig::get_instance().enable_chunked_prefill();
    SchedulerConfig::get_instance().enable_chunked_prefill(false);
    BlockManager::Options options;
    options.num_blocks(8).block_size(16);
    manager_ = std::make_unique<BlockManagerImpl>(options);
    stopping_checker_.set_max_generated_tokens(8);
    stopping_checker_.set_eos_token(100);
    request_stats_ = std::make_shared<SpeculativeTokenStats>();
  }

  void TearDown() override {
    SchedulerConfig::get_instance().enable_schedule_overlap(original_overlap_);
    SchedulerConfig::get_instance().enable_chunked_prefill(
        original_chunked_prefill_);
  }

  Sequence make_sequence(bool enable_schedule_overlap) {
    SchedulerConfig::get_instance().enable_schedule_overlap(
        enable_schedule_overlap);
    SequenceParams params;
    params.seq_capacity = 16;
    params.stopping_checker = &stopping_checker_;
    params.sampling_param = &sampling_param_;
    params.speculative_token_stats = request_stats_;
    params.enable_schedule_overlap = enable_schedule_overlap;
    IncrementalDecoder decoder("", 1, false, false);
    return Sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    params);
  }

  std::unique_ptr<BlockManagerImpl> manager_;
  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
  std::shared_ptr<SpeculativeTokenStats> request_stats_;

 private:
  bool original_overlap_ = false;
  bool original_chunked_prefill_ = false;
};

class BatchOutputActionTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    original_chunked_prefill_ =
        SchedulerConfig::get_instance().enable_chunked_prefill();
    SchedulerConfig::get_instance().enable_chunked_prefill(false);
    BlockManager::Options options;
    options.num_blocks(8).block_size(4);
    manager_ = std::make_unique<BlockManagerImpl>(options);
  }

  void TearDown() override {
    SchedulerConfig::get_instance().enable_chunked_prefill(
        original_chunked_prefill_);
  }

  std::unique_ptr<Request> make_request(bool enable_schedule_overlap) {
    RequestSamplingParam sampling_param;

    sampling_param.top_logprobs = 2;
    sampling_param.logprobs = true;
    StoppingChecker stopping_checker;
    stopping_checker.set_max_generated_tokens(8);
    RequestState state(
        "prompt",
        std::vector<int32_t>{1, 10, 11},
        std::move(sampling_param),
        SchedulerParam{},
        std::move(stopping_checker),
        /*seq_capacity=*/16,
        /*n=*/2,
        /*best_of=*/2,
        /*logprobs=*/true,
        /*stream=*/false,
        /*echo=*/false,
        /*skip_special_tokens=*/true,
        enable_schedule_overlap,
        [](const RequestOutput&) { return true; },
        OutputsFunc{});
    auto request =
        std::make_unique<Request>("action-request", "", "", std::move(state));
    request->sequences().front()->add_blocks(BlockType::KV,
                                             manager_->allocate(1));
    return request;
  }

  void apply_output(Batch& batch, BatchOutputAction action, int32_t token_id) {
    if (GetParam()) {
      RawForwardOutput output;
      output.outputs.emplace_back(make_raw_sample_output(
          token_id, -0.1f, {token_id, token_id + 1}, {-0.1f, -0.2f}));
      batch.process_sample_output(output, action);
      return;
    }
    SampleOutput output;
    output.next_tokens = torch::tensor({token_id}, torch::kInt32);
    output.logprobs = torch::tensor({-0.1f});
    output.top_tokens =
        torch::tensor({{token_id, token_id + 1}}, torch::kInt64);
    output.top_logprobs = torch::tensor({{-0.1f, -0.2f}});
    batch.process_sample_output(output, action);
  }

  void apply_outputs(Batch& batch,
                     BatchOutputAction action,
                     const std::vector<int32_t>& token_ids) {
    if (GetParam()) {
      RawForwardOutput output;
      output.outputs.reserve(token_ids.size());
      for (int32_t token_id : token_ids) {
        output.outputs.emplace_back(
            make_raw_sample_output(token_id, std::nullopt));
      }
      batch.process_sample_output(output, action);
      return;
    }
    SampleOutput output;
    output.next_tokens = torch::tensor(token_ids, torch::kInt32);
    batch.process_sample_output(output, action);
  }

 private:
  bool original_chunked_prefill_ = false;
  std::unique_ptr<BlockManagerImpl> manager_;
};

class ScopedJsonObjectOutput final {
 public:
  explicit ScopedJsonObjectOutput(bool enabled)
      : previous_(ServiceConfig::get_instance().enable_json_object_output()) {
    ServiceConfig::get_instance().enable_json_object_output(enabled);
  }

  ~ScopedJsonObjectOutput() {
    ServiceConfig::get_instance().enable_json_object_output(previous_);
  }

 private:
  bool previous_;
};

}  // namespace

TEST(BatchHostRestoreTest, CancelledSequenceKeepsCopyBlocksUntilBatchRetires) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(16).enable_prefix_cache(false);
  BlockManagerImpl device_manager(options);
  BlockManagerImpl host_manager(options);
  const size_t initial_free = device_manager.num_free_blocks();
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(17, 1));
  sequence.kv_state().replace_composite_blocks(BlockType::KV,
                                               device_manager.allocate(2),
                                               /*num_shared_blocks=*/0,
                                               /*cache_publish_cursor=*/0);
  sequence.host_kv_state().replace_composite_blocks(BlockType::KV,
                                                    host_manager.allocate(2),
                                                    /*num_shared_blocks=*/1,
                                                    /*cache_publish_cursor=*/1);
  sequence.set_host_cache_match(/*restore_tokens=*/16, /*copy_units=*/1);
  sequence.retain_host_restore_blocks(
      {sequence.host_kv_state().blocks(BlockType::KV)[0],
       sequence.kv_state().blocks(BlockType::KV)[0]});
  {
    Batch batch(&sequence);
    const Slice<Block> device = sequence.kv_state().blocks(BlockType::KV);
    const Slice<Block> host = sequence.host_kv_state().blocks(BlockType::KV);
    EXPECT_EQ(device[0].ref_count(), 2U);
    EXPECT_EQ(host[0].ref_count(), 2U);
    // New partial blocks and unfilled offload destinations keep their normal
    // ownership counts, so the hierarchy's offload eligibility is unchanged.
    EXPECT_EQ(device[1].ref_count(), 1U);
    EXPECT_EQ(host[1].ref_count(), 1U);
    device_manager.deallocate(device);
    host_manager.deallocate(host);
    sequence.reset();
    EXPECT_EQ(device_manager.num_free_blocks(), initial_free - 1);
    EXPECT_EQ(host_manager.num_free_blocks(), initial_free - 1);
  }
  EXPECT_EQ(device_manager.num_free_blocks(), initial_free);
  EXPECT_EQ(host_manager.num_free_blocks(), initial_free);
}

TEST(KVCacheBlockLeaseTest, BatchRetirementDuringOwnerReleaseClearsUsage) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(16).enable_prefix_cache(true);
  ConcurrentBlockManagerImpl manager(
      std::make_unique<BlockManagerImpl>(options));
  const size_t initial_used = manager.num_used_blocks();
  std::vector<Block> blocks = manager.allocate(1);
  std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash;
  hash.fill(1);
  blocks[0].set_hash_value(hash.data());
  manager.cache(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(17, 1));
  sequence.kv_state().replace_composite_blocks(BlockType::KV,
                                               std::move(blocks),
                                               /*num_shared_blocks=*/1,
                                               /*cache_publish_cursor=*/1);
  sequence.retain_host_restore_blocks(
      {sequence.kv_state().blocks(BlockType::KV)[0]});
  auto batch = std::make_unique<Batch>(&sequence);
  // Batch retirement and reset consume their aliases through the same leaf.
  auto retired =
      std::async(std::launch::async,
                 [batch = std::move(batch)]() mutable { batch.reset(); });
  sequence.reset();
  retired.get();
  EXPECT_EQ(manager.num_used_blocks(), initial_used);
}

TEST(BatchStateTest, ExecutionLeaseUsesOwningPoolInsteadOfGlobalVmmFlag) {
  KVCacheConfig& config = KVCacheConfig::get_instance();
  const bool original_vmm = config.enable_vmm_kvcache();
  ScopeGuard restore_config([&] { config.enable_vmm_kvcache(original_vmm); });
  for (const bool enable_vmm : {false, true}) {
    SCOPED_TRACE(enable_vmm);
    config.enable_vmm_kvcache(!enable_vmm);
    BlockManager::Options options;
    options.num_blocks(8).block_size(4).enable_prefix_cache(false);
    BlockManagerImpl kv_manager(options.enable_vmm_kvcache(enable_vmm));
    BlockManagerImpl linear_manager(options.enable_vmm_kvcache(false));
    const size_t initial_kv_free = kv_manager.num_free_blocks();
    const size_t initial_linear_free = linear_manager.num_free_blocks();
    Sequence first = make_basic_sequence({1, 2, 3, 4});
    Sequence second = make_basic_sequence({5, 6, 7, 8});
    {
      BatchState state;
      state.add(&first, 4);
      state.add(&second, 4);
      // Cache allocation may happen after the execution rows are assembled.
      for (auto* sequence : {&first, &second}) {
        sequence->add_blocks(BlockType::KV, kv_manager.allocate(1));
        sequence->add_blocks(BlockType::LINEAR, linear_manager.allocate(1));
      }
      state.prepare_batch_input();
      state.prepare_batch_input();
      for (auto* sequence : {&first, &second}) {
        const auto kv_blocks = sequence->kv_state().blocks(BlockType::KV);
        const auto linear_blocks =
            sequence->kv_state().blocks(BlockType::LINEAR);
        EXPECT_EQ(kv_blocks[0].ref_count(), enable_vmm ? 2U : 1U);
        EXPECT_EQ(linear_blocks[0].ref_count(), 1U);
        kv_manager.deallocate(kv_blocks);
        linear_manager.deallocate(linear_blocks);
        sequence->reset();
      }
      EXPECT_EQ(kv_manager.num_free_blocks(),
                initial_kv_free - (enable_vmm ? 2 : 0));
      EXPECT_EQ(linear_manager.num_free_blocks(), initial_linear_free);
    }
    EXPECT_EQ(kv_manager.num_free_blocks(), initial_kv_free);
  }
}

template <typename Input>
class ForwardCacheLeaseTest : public ::testing::Test {};

using CacheLeaseInputs = ::testing::Types<ForwardInput>;
TYPED_TEST_SUITE(ForwardCacheLeaseTest, CacheLeaseInputs);

TYPED_TEST(ForwardCacheLeaseTest,
           PreparedInputOutlivesBatchAndCancelledSequence) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(4).enable_prefix_cache(false);
  BlockManagerImpl device_manager(options);
  BlockManagerImpl host_manager(options);
  const size_t initial_free = device_manager.num_free_blocks();
  Sequence sequence = make_basic_sequence({1, 2, 3, 4});
  sequence.add_blocks(BlockType::KV, device_manager.allocate(1));
  sequence.host_kv_state().add_blocks(BlockType::KV, host_manager.allocate(1));
  sequence.retain_host_restore_blocks(
      {sequence.kv_state().blocks(BlockType::KV)[0],
       sequence.host_kv_state().blocks(BlockType::KV)[0]});
  TypeParam prepared;
  {
    Batch batch(&sequence);
    prepared = batch.prepare_forward_input(ModelArgs());
    ASSERT_NE(prepared.runtime.cache_lease, nullptr);
    sequence.reset();
  }
  EXPECT_EQ(device_manager.num_free_blocks(), initial_free - 1);
  EXPECT_EQ(host_manager.num_free_blocks(), initial_free - 1);

  auto cloned = prepared.clone();
  auto device_input = prepared.to(torch::Device(torch::kCPU), torch::kFloat32);
  EXPECT_EQ(cloned.runtime.cache_lease, prepared.runtime.cache_lease);
  EXPECT_EQ(device_input.runtime.cache_lease, prepared.runtime.cache_lease);
  proto::PackedForwardInput packed;
  ASSERT_TRUE(prepared.to_packed_proto(&packed));
  TypeParam transported;
  ASSERT_TRUE(transported.from_packed_proto(packed));
  EXPECT_EQ(transported.runtime.cache_lease, nullptr);

  prepared = TypeParam();
  cloned = TypeParam();
  EXPECT_EQ(device_manager.num_free_blocks(), initial_free - 1);
  EXPECT_EQ(host_manager.num_free_blocks(), initial_free - 1);
  device_input = TypeParam();
  EXPECT_EQ(device_manager.num_free_blocks(), initial_free);
  EXPECT_EQ(host_manager.num_free_blocks(), initial_free);
}

TYPED_TEST(ForwardCacheLeaseTest,
           RealResultRetiresLeaseBeforeBatchDestruction) {
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    BlockManager::Options options;
    options.num_blocks(4).block_size(4).enable_prefix_cache(false);
    BlockManagerImpl manager(options);
    const size_t initial_free = manager.num_free_blocks();
    Sequence sequence = make_basic_sequence({1, 2, 3, 4});
    sequence.add_blocks(BlockType::KV, manager.allocate(1));
    sequence.retain_host_restore_blocks(
        {sequence.kv_state().blocks(BlockType::KV)[0]});
    Batch batch(&sequence);
    auto prepared = batch.prepare_forward_input(ModelArgs());
    std::weak_ptr<KVCacheBlockLease> lease = prepared.runtime.cache_lease;
    prepared = TypeParam();
    sequence.reset();
    if (overlap) {
      batch.process_sample_output(RawForwardOutput(),
                                  BatchOutputAction::RESERVE_PENDING);
      EXPECT_FALSE(lease.expired());
      EXPECT_EQ(manager.num_free_blocks(), initial_free - 1);
    }
    batch.process_sample_output(RawForwardOutput(),
                                overlap ? BatchOutputAction::COMMIT_PENDING
                                        : BatchOutputAction::IMMEDIATE);
    EXPECT_TRUE(lease.expired());
    EXPECT_EQ(manager.num_free_blocks(), initial_free);
    EXPECT_EQ(batch.size(), 1u);
  }
}

TYPED_TEST(ForwardCacheLeaseTest, TransferAndForwardCanCompleteInEitherOrder) {
  for (const bool transfer_first : {false, true}) {
    SCOPED_TRACE(transfer_first);
    BlockManager::Options options;
    options.num_blocks(4).block_size(4).enable_prefix_cache(false);
    BlockManagerImpl manager(options);
    const size_t initial_free = manager.num_free_blocks();
    Sequence sequence = make_basic_sequence({1, 2, 3, 4});
    sequence.add_blocks(BlockType::KV, manager.allocate(1));
    auto transfer = sequence.retain_host_restore_blocks(
        {sequence.kv_state().blocks(BlockType::KV)[0]});
    Batch batch(&sequence);
    auto prepared = batch.prepare_forward_input(ModelArgs());
    prepared = TypeParam();
    sequence.reset();
    if (transfer_first) {
      transfer.reset();
      EXPECT_EQ(manager.num_free_blocks(), initial_free - 1);
    }
    batch.process_sample_output(RawForwardOutput(),
                                BatchOutputAction::IMMEDIATE);
    EXPECT_EQ(manager.num_free_blocks(),
              initial_free - (transfer_first ? 0 : 1));
    transfer.reset();
    EXPECT_EQ(manager.num_free_blocks(), initial_free);
  }
}

TEST(BatchTest, DeepseekV4ExportsTablesInCacheOrder) {
  BlockManager::Options options;
  options.num_blocks(42).block_size(128).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const auto blocks = manager.allocate(41);
  ASSERT_EQ(blocks.size(), 41);
  for (const bool include_c4 : {true, false}) {
    SCOPED_TRACE(include_c4);
    Sequence sequence = make_basic_sequence(std::vector<int32_t>(128, 1));
    sequence.add_blocks(BlockType::C128, {blocks[2]});
    sequence.add_blocks(BlockType::SWA, {blocks[9]});
    if (include_c4) {
      sequence.add_blocks(BlockType::C4, {blocks[40]});
    }
    Batch batch(&sequence);
    const auto input = batch.prepare_forward_input(ModelArgs());
    const auto& tables = input.input_params.multi_block_tables;
    ASSERT_EQ(tables.size(), include_c4 ? 3u : 2u);
    EXPECT_EQ(tables.front().item<int32_t>(), blocks[9].id());
    if (include_c4) {
      EXPECT_EQ(tables[1].item<int32_t>(), blocks[40].id());
    }
    EXPECT_EQ(tables.back().item<int32_t>(), blocks[2].id());
  }
}

TEST(BatchTest, BoundCacheTablesKeepEmptyRowsAndSlotsAcrossThreads) {
  constexpr uint32_t kQueryTokens = 32768;
  constexpr int32_t kBlockSize = kQueryTokens / 2;
  ScopedPrefillChunkStride chunk_stride(kQueryTokens);
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(2)
      .sliding_window(kBlockSize)
      .compress_ratios({1, 2})
      .kv_source_layer_ids({0, 1})
      .enable_swa_bounded_replay(true);
  const auto partitions = test::grouped_cache_partitions(
      kBlockSize, kBlockSize, {{1, true}, {2, true}});
  const auto layout = CacheTableLayout(args).bind("", partitions);
  const auto& slots = layout->slots();
  ASSERT_EQ(slots.size(), 4u);

  BlockManager::Options options;
  options.num_blocks(8).block_size(kBlockSize).enable_prefix_cache(false);
  BlockManagerImpl window_pool(options);
  options.block_size(kQueryTokens);
  BlockManagerImpl history_pool(options);
  const auto windows = window_pool.allocate(6);
  const auto history = history_pool.allocate(2);
  ASSERT_EQ(windows.size(), 6u);
  ASSERT_EQ(history.size(), 2u);

  // Two sequences reach the parallel threshold, with one row per thread.
  const auto build = [&](ThreadPool* pool) {
    Sequence first = make_basic_sequence(std::vector<int32_t>(kQueryTokens, 1));
    Sequence second =
        make_basic_sequence(std::vector<int32_t>(kQueryTokens, 2));
    for (auto* sequence : {&first, &second}) {
      auto& state = sequence->kv_state();
      state.bind_cache_tables(layout);
      state.bind_partition(slots[0].partition_id, CacheRetention::WINDOW);
      state.bind_partition(slots[1].partition_id, CacheRetention::HISTORY);
      state.bind_partition(slots[2].partition_id, CacheRetention::HISTORY);
      state.bind_partition(slots[3].partition_id, CacheRetention::WINDOW);
    }
    // The encoder window is absent in the first row. C1 is absent in both.
    second.kv_state().add_blocks(slots[0].partition_id,
                                 {windows[2], windows[3]});
    first.kv_state().add_blocks(slots[2].partition_id, {history[0]});
    second.kv_state().add_blocks(slots[2].partition_id, {history[1]});
    first.kv_state().add_blocks(slots[3].partition_id, {Block(), windows[4]});
    second.kv_state().add_blocks(slots[3].partition_id, {windows[5]});
    Batch batch;
    batch.add(&first, kQueryTokens);
    batch.add(&second, kQueryTokens);
    return batch.prepare_forward_input(args, pool);
  };

  const auto serial = build(nullptr);
  ThreadPool thread_pool(/*num_threads=*/2);
  const auto parallel = build(&thread_pool);
  ASSERT_EQ(parallel.token_ids.numel(), 2 * kQueryTokens);
  const auto& tables = serial.input_params.multi_block_tables;
  ASSERT_EQ(tables.size(), 4u);
  EXPECT_TRUE(
      torch::equal(tables[0],
                   torch::tensor({{-1, -1}, {windows[2].id(), windows[3].id()}},
                                 torch::kInt32)));
  EXPECT_TRUE(torch::equal(tables[1], torch::full({2, 1}, -1, torch::kInt32)));
  EXPECT_TRUE(torch::equal(
      tables[2],
      torch::tensor({history[0].id(), history[1].id()}, torch::kInt32)
          .view({2, 1})));
  EXPECT_TRUE(
      torch::equal(tables[3],
                   torch::tensor({{-1, windows[4].id()}, {windows[5].id(), -1}},
                                 torch::kInt32)));
  const auto& merged = parallel.input_params.multi_block_tables;
  ASSERT_EQ(merged.size(), tables.size());
  for (size_t slot = 0; slot < tables.size(); ++slot) {
    EXPECT_TRUE(torch::equal(merged[slot], tables[slot])) << "slot " << slot;
  }
}

TEST(BatchTest, BoundC128HistoryFollowsAnEmptyWindow) {
  ModelArgs args;
  args.model_type("deepseek_v4").n_layers(1).compress_ratios({128});
  const auto partitions =
      test::grouped_cache_partitions(128, 128, {{128, true}});
  const auto layout = CacheTableLayout(args).bind("", partitions);
  const auto& slots = layout->slots();
  ASSERT_EQ(slots.size(), 2u);
  BlockManager::Options options;
  options.num_blocks(2).block_size(128 * 128).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const auto history = manager.allocate(1);
  ASSERT_EQ(history.size(), 1u);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(128, 1));
  auto& state = sequence.kv_state();
  state.bind_cache_tables(layout);
  state.bind_partition(slots[0].partition_id, CacheRetention::WINDOW);
  state.bind_partition(slots[1].partition_id, CacheRetention::HISTORY);
  state.add_blocks(slots[1].partition_id, history);

  Batch batch(&sequence);
  const auto input = batch.prepare_forward_input(args);
  const auto& tables = input.input_params.multi_block_tables;
  ASSERT_EQ(tables.size(), 2u);
  EXPECT_TRUE(torch::equal(tables[0], torch::full({1, 1}, -1, torch::kInt32)));
  EXPECT_EQ(tables[1].item<int32_t>(), history[0].id());
}

TEST(BatchTest, PDPlanPinsEveryPartitionAfterSequenceReset) {
  for (const bool grouped : {false, true}) {
    SCOPED_TRACE(grouped);
    const std::vector<BlockType> types =
        grouped ? std::vector<BlockType>{BlockType::SWA,
                                         BlockType::C4,
                                         BlockType::C128,
                                         BlockType::EMBEDDING}
                : std::vector<BlockType>{
                      BlockType::KV, BlockType::LINEAR, BlockType::EMBEDDING};
    std::vector<std::unique_ptr<BlockManagerImpl>> managers;
    managers.reserve(types.size());
    Sequence sequence = make_basic_sequence({1, 2, 3, 4});
    TransferKVInfo info;
    info.request_id = "pd-source-lease";
    info.remote_instance_info.dp_size = 1;
    info.mappings.reserve(types.size());
    for (const BlockType type : types) {
      BlockManager::Options options;
      options.num_blocks(4).block_size(4).block_type(type).enable_prefix_cache(
          false);
      auto manager = std::make_unique<BlockManagerImpl>(options);
      sequence.add_blocks(type, manager->allocate(1));
      info.mappings.emplace_back(make_mapping(
          type, {static_cast<uint64_t>(100 + cache_group_id(type))}));
      managers.emplace_back(std::move(manager));
    }
    sequence.kv_state().start_pd_send(std::move(info));
    SchedulerTaskQueue scheduler_tasks;
    auto connector = PDConnector::create(scheduler_tasks,
                                         /*cache=*/nullptr,
                                         /*transport=*/nullptr,
                                         /*transfer_mode=*/"PUSH");
    ForwardInput prepared;
    ForwardInput cloned;
    {
      BatchGroup batches(/*dp_size=*/1);
      auto& batch = batches[0];
      batch.add(&sequence);
      connector->bind_batch(batches, /*kv_split_size=*/1);
      prepared = batch.prepare_forward_input(ModelArgs());
      ASSERT_EQ(prepared.transfer_kv_infos.size(), 1u);
      ASSERT_EQ(prepared.transfer_kv_infos.front().mappings.size(),
                types.size());
      for (const BlockType type : types) {
        const auto& mapping =
            find_mapping(prepared.transfer_kv_infos.front(), type);
        EXPECT_EQ(mapping.local_ids.size(), 1u);
        EXPECT_EQ(mapping.remote_ids.size(), 1u);
      }
      cloned = prepared.clone();
      sequence.reset();
      for (const auto& manager : managers) {
        EXPECT_EQ(manager->num_free_blocks(), 2u);
      }
    }
    // Abandoning the batch queues plan retirement on the scheduler.
    for (const auto& manager : managers) {
      EXPECT_EQ(manager->num_free_blocks(), 2u);
    }
    scheduler_tasks.run_ready();
    // Input copies do not extend the lifetime of a cancelled transfer plan.
    for (const auto& manager : managers) {
      EXPECT_EQ(manager->num_free_blocks(), 3u);
    }
  }
}

TEST(BatchTest, ThreadedPDPlanRetainsSourcesAfterInputClonesAreReleased) {
  constexpr uint32_t kQueryTokens = 32768;
  ScopedPrefillChunkStride chunk_stride(kQueryTokens);
  BlockManager::Options options;
  options.num_blocks(4).block_size(kQueryTokens).enable_prefix_cache(false);
  BlockManagerImpl manager(options);
  const size_t initial_free = manager.num_free_blocks();
  Sequence first = make_basic_sequence(std::vector<int32_t>(kQueryTokens, 1));
  Sequence second = make_basic_sequence(std::vector<int32_t>(kQueryTokens, 2));
  const std::array<Sequence*, 2> sequences = {&first, &second};
  std::array<uint64_t, 2> source_ids;
  for (size_t index = 0; index < sequences.size(); ++index) {
    Sequence* sequence = sequences[index];
    sequence->add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
    source_ids[index] = static_cast<uint64_t>(
        sequence->kv_state().blocks(BlockType::KV)[0].id());
    TransferKVInfo info;
    info.request_id = "threaded-pd-" + std::to_string(index);
    info.remote_instance_info.dp_size = 1;
    info.mappings.emplace_back(make_mapping(BlockType::KV, {100 + index}));
    sequence->kv_state().start_pd_send(std::move(info));
  }
  SchedulerTaskQueue scheduler_tasks;
  auto connector = PDConnector::create(scheduler_tasks,
                                       /*cache=*/nullptr,
                                       /*transport=*/nullptr,
                                       /*transfer_mode=*/"PUSH");
  ThreadPool thread_pool(/*num_threads=*/2);
  BatchGroup batches(/*dp_size=*/1);
  auto& batch = batches[0];
  batch.add(&first, kQueryTokens);
  batch.add(&second, kQueryTokens);
  connector->bind_batch(batches, /*kv_split_size=*/1);
  // Two sequences and 65536 scheduled query tokens select the parallel build.
  ForwardInput prepared =
      batch.prepare_forward_input(ModelArgs(), &thread_pool);
  ASSERT_EQ(prepared.token_ids.numel(), 2 * kQueryTokens);
  ASSERT_EQ(prepared.transfer_kv_infos.size(), sequences.size());
  std::array<bool, 2> seen = {false, false};
  for (const TransferKVInfo& info : prepared.transfer_kv_infos) {
    ASSERT_TRUE(info.request_id == "threaded-pd-0" ||
                info.request_id == "threaded-pd-1");
    const size_t index = info.request_id == "threaded-pd-0" ? 0 : 1;
    EXPECT_FALSE(seen[index]);
    seen[index] = true;
    const auto& mapping = find_mapping(info, BlockType::KV);
    EXPECT_EQ(mapping.local_ids, std::vector<uint64_t>{source_ids[index]});
    EXPECT_EQ(mapping.remote_ids, std::vector<uint64_t>{100 + index});
  }
  EXPECT_TRUE(seen[0]);
  EXPECT_TRUE(seen[1]);
  auto clone = prepared.clone();
  first.reset();
  second.reset();
  prepared = ForwardInput();
  clone = ForwardInput();
  EXPECT_EQ(manager.num_free_blocks(), initial_free - sequences.size());
  batch.process_sample_output(RawForwardOutput(), BatchOutputAction::IMMEDIATE);
  EXPECT_EQ(manager.num_free_blocks(), initial_free - sequences.size());
  scheduler_tasks.run_ready();
  EXPECT_EQ(manager.num_free_blocks(), initial_free);
}

TEST(BatchTest, PDPlanRetiresSourcesAfterForwardCompletion) {
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    BlockManager::Options options;
    options.num_blocks(4).block_size(4).enable_prefix_cache(false);
    BlockManagerImpl manager(options);
    Sequence sequence = make_basic_sequence({1, 2, 3, 4});
    sequence.add_blocks(BlockType::KV, manager.allocate(1));
    TransferKVInfo info;
    info.request_id = "pd-source-completion";
    info.remote_instance_info.dp_size = 1;
    info.mappings.emplace_back(make_mapping(BlockType::KV, {100}));
    sequence.kv_state().start_pd_send(std::move(info));
    SchedulerTaskQueue scheduler_tasks;
    auto connector = PDConnector::create(scheduler_tasks,
                                         /*cache=*/nullptr,
                                         /*transport=*/nullptr,
                                         /*transfer_mode=*/"PUSH");
    BatchGroup batches(/*dp_size=*/1);
    auto& batch = batches[0];
    batch.add(&sequence);
    connector->bind_batch(batches, /*kv_split_size=*/1);
    auto prepared = batch.prepare_forward_input(ModelArgs());
    ASSERT_EQ(prepared.transfer_kv_infos.size(), 1u);
    prepared = ForwardInput();
    sequence.reset();
    if (overlap) {
      batch.process_sample_output(RawForwardOutput(),
                                  BatchOutputAction::RESERVE_PENDING);
      scheduler_tasks.run_ready();
      EXPECT_EQ(manager.num_free_blocks(), 2u);
    }
    batch.process_sample_output(RawForwardOutput(),
                                overlap ? BatchOutputAction::COMMIT_PENDING
                                        : BatchOutputAction::IMMEDIATE);
    EXPECT_EQ(manager.num_free_blocks(), 2u);
    scheduler_tasks.run_ready();
    EXPECT_EQ(manager.num_free_blocks(), 3u);
  }
}

TEST(BatchTest, PrefixEventsFollowForwardCompletion) {
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    auto journal = std::make_shared<KVCacheEventJournal>();
    const auto initial = journal->read("", 0);
    KVCacheManager::Options options;
    options.num_blocks(16)
        .block_size(4)
        .enable_prefix_cache(true)
        .event_journal(journal);
    KVCacheManager pool(options, /*dp_size=*/1);
    Sequence producer = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 9});
    Sequence consumer = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 10});
    pool.begin_prefix_batch();
    ASSERT_TRUE(pool.allocate(&producer, /*num_tokens=*/9));
    pool.prepare_prefix_consumer(&producer);
    pool.publish_prefix(&producer, /*num_tokens=*/8);
    pool.prepare_prefix_consumer(&consumer);
    pool.allocate_shared(&consumer);
    ASSERT_EQ(consumer.kv_cache_tokens_num(), 8u);
    ASSERT_TRUE(pool.allocate(&consumer, /*num_tokens=*/9));
    BatchGroup batches(/*dp_size=*/1);
    batches[0].add(&producer);
    batches[0].add(&consumer);
    pool.bind_prefix_batch(batches);
    const auto input = batches[0].prepare_forward_input(ModelArgs());
    EXPECT_EQ(input.token_ids.numel(), 10);
    EXPECT_TRUE(journal->read("", 0)["events"].empty());
    if (overlap) {
      batches[0].process_sample_output(RawForwardOutput(),
                                       BatchOutputAction::RESERVE_PENDING);
      EXPECT_TRUE(journal->read("", 0)["events"].empty());
    }
    batches[0].process_sample_output(RawForwardOutput(),
                                     overlap ? BatchOutputAction::COMMIT_PENDING
                                             : BatchOutputAction::IMMEDIATE);
    const auto events =
        journal->read(initial["epoch"], initial["cursor"])["events"];
    ASSERT_EQ(events.size(), 2u);
    EXPECT_EQ(events[0]["token_ids"], nlohmann::json({1, 2, 3, 4}));
    EXPECT_EQ(events[1]["token_ids"], nlohmann::json({5, 6, 7, 8}));
    pool.deallocate_without_cache(&producer);
    pool.deallocate_without_cache(&consumer);
  }
}

TYPED_TEST(ForwardCacheLeaseTest, AbandonedPreparedPrefixConsumerRecomputes) {
  KVCacheManager::Options options;
  options.num_blocks(16).block_size(4).enable_prefix_cache(true);
  KVCacheManager pool(options, /*dp_size=*/1);
  Sequence producer = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 9});
  Sequence consumer = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 10});
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&producer);
  ASSERT_TRUE(pool.allocate(&producer, 9));
  pool.publish_prefix(&producer, 8);
  pool.prepare_prefix_consumer(&consumer);
  pool.allocate_shared(&consumer);
  ASSERT_EQ(consumer.kv_cache_tokens_num(), 8u);
  ASSERT_TRUE(pool.allocate(&consumer, 9));
  {
    BatchGroup abandoned(/*dp_size=*/1);
    abandoned[0].add(&producer);
    abandoned[0].add(&consumer);
    pool.bind_prefix_batch(abandoned);
    auto input = abandoned[0].prepare_forward_input(ModelArgs());
    EXPECT_EQ(input.token_ids.numel(), 10);
    EXPECT_EQ(consumer.kv_cache_tokens_num(), 9u);
  }
  pool.deallocate_without_cache(&producer);
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(consumer.kv_state().has_any_blocks());
  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(pool.allocate(&consumer, 9));
  BatchGroup retried(/*dp_size=*/1);
  retried[0].add(&consumer);
  pool.bind_prefix_batch(retried);
  auto input = retried[0].prepare_forward_input(ModelArgs());
  EXPECT_EQ(input.token_ids.numel(), 9);
}

#if defined(USE_NPU)
TYPED_TEST(ForwardCacheLeaseTest,
           PrefixConsumersReadProducerValuesInStreamOrder) {
  KVCacheManager::Options options;
  options.num_blocks(16).block_size(4).enable_prefix_cache(true);
  KVCacheManager pool(options, /*dp_size=*/1);
  Sequence producer = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 9});
  Sequence sibling = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 10});
  pool.begin_prefix_batch();
  ASSERT_TRUE(pool.allocate(&producer, 9));
  pool.prepare_prefix_consumer(&producer);
  pool.publish_prefix(&producer, 8);
  pool.prepare_prefix_consumer(&sibling);
  pool.allocate_shared(&sibling);
  ASSERT_EQ(sibling.kv_cache_tokens_num(), 8u);
  ASSERT_TRUE(pool.allocate(&sibling, 9));
  BatchGroup first(/*dp_size=*/1);
  first[0].add(&producer);
  first[0].add(&sibling);
  pool.bind_prefix_batch(first);
  auto input = first[0].prepare_forward_input(ModelArgs());
  ASSERT_EQ(input.token_ids.numel(), 10);
  Device device(torch::Device(torch::kPrivateUse1, /*index=*/0));
  auto compute = device.get_stream_from_pool();
  auto stream_guard = compute->set_stream_guard();
  const auto tensor_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap());
  torch::Tensor storage = torch::zeros({64}, tensor_options);
  storage.index_copy_(
      /*dim=*/0,
      input.input_params.attention.device.new_cache_slots.to(device.unwrap(),
                                                             torch::kInt64),
      input.token_ids.to(device.unwrap(), torch::kFloat32));
  first[0].process_sample_output(RawForwardOutput(),
                                 BatchOutputAction::RESERVE_PENDING);
  pool.deallocate_without_cache(&producer);

  Sequence consumer = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 11});
  pool.begin_prefix_batch();
  pool.prepare_prefix_consumer(&consumer);
  pool.allocate_shared(&consumer);
  ASSERT_EQ(consumer.kv_cache_tokens_num(), 8u);
  ASSERT_TRUE(pool.allocate(&consumer, 9));
  BatchGroup second(/*dp_size=*/1);
  second[0].add(&consumer);
  pool.bind_prefix_batch(second);
  auto next = second[0].prepare_forward_input(ModelArgs());
  ASSERT_EQ(next.token_ids.numel(), 1);
  storage.index_copy_(
      /*dim=*/0,
      next.input_params.attention.device.new_cache_slots.to(device.unwrap(),
                                                            torch::kInt64),
      next.token_ids.to(device.unwrap(), torch::kFloat32));
  std::vector<int64_t> slots;
  slots.reserve(9);
  for (size_t index = 0; index < 9; ++index) {
    slots.emplace_back(
        consumer.kv_state().blocks(BlockType::KV)[index / 4].id() * 4 +
        index % 4);
  }
  torch::Tensor restored = storage.index_select(
      /*dim=*/0, torch::tensor(slots, torch::kInt64).to(device.unwrap()));
  // No host wait separates producer writes, the sibling, and the next step.
  auto done = compute->record_event();
  ASSERT_NE(done, nullptr);
  ASSERT_TRUE(done->synchronize());
  EXPECT_TRUE(torch::equal(
      restored.to(torch::kCPU),
      torch::tensor({1, 2, 3, 4, 5, 6, 7, 8, 11}, torch::kFloat32)));
  first[0].process_sample_output(RawForwardOutput(),
                                 BatchOutputAction::COMMIT_PENDING);
  second[0].process_sample_output(RawForwardOutput(),
                                  BatchOutputAction::IMMEDIATE);
  Sequence independent = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 12});
  pool.allocate_shared(&independent);
  EXPECT_EQ(independent.kv_cache_tokens_num(), 8u);
}
#endif

TEST(BatchTest, RecordsPrefillStageBeforeAdvancingKvCount) {
  ModelConfig& model_config = ModelConfig::get_instance();
  const std::string model_impl = model_config.model_impl();
  ScopeGuard restore_model_impl([&] { model_config.model_impl(model_impl); });
  model_config.model_impl("cpp");
  BlockManager::Options options;
  options.num_blocks(4).block_size(4);
  BlockManagerImpl manager(options);

  Sequence full_prefill = make_basic_sequence({1, 2, 3, 4});
  full_prefill.add_blocks(BlockType::KV, manager.allocate(1));

  Sequence final_chunk = make_basic_sequence({5, 6, 7, 8, 9, 10, 11, 12});
  final_chunk.add_blocks(BlockType::KV, manager.allocate(2));
  final_chunk.kv_state().incr_kv_cache_tokens_num(/*size=*/4);

  ASSERT_TRUE(full_prefill.is_prefill_stage());
  ASSERT_TRUE(final_chunk.is_prefill_stage());

  Batch batch({&full_prefill, &final_chunk});
  ForwardInput forward_input = batch.prepare_forward_input(
      ModelArgs(), nullptr, {.build_execution_batch = true});

  const auto& is_prefilling = forward_input.input_params.meta.is_prefilling_;
  EXPECT_FALSE(full_prefill.is_prefill_stage());
  EXPECT_FALSE(final_chunk.is_prefill_stage());
  ASSERT_TRUE(is_prefilling);
  EXPECT_EQ(*is_prefilling, (std::vector<uint8_t>{1, 1}));
}

namespace {

TEST(BatchTest, ConsumesRestoreRequirementWhenBuildingInput) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3, 4});
  sequence.add_blocks(BlockType::KV, manager.allocate(2));
  Batch batch({&sequence});
  batch.set_batch_id();
  batch.bind_kv_transfers().lock()->require_host_restore();
  const ForwardInput input = batch.prepare_forward_input(ModelArgs());
  EXPECT_EQ(input.input_params.meta.batch_id, batch.batch_id());
  EXPECT_TRUE(input.input_params.meta.requires_host_restore);
  sequence.append_token(Token(/*id=*/5));
  EXPECT_FALSE(batch.prepare_forward_input(ModelArgs())
                   .input_params.meta.requires_host_restore);
}

}  // namespace

TEST(BatchTest, ProcessSampleOutputStoresMtpBootstrapEmbedding) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);

  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch(&sequence);
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  SampleOutput output;
  output.next_tokens = torch::tensor({42}, torch::kInt);
  output.embeddings = torch::tensor({{3.0f, 4.0f}});

  batch.process_sample_output(output, BatchOutputAction::IMMEDIATE);

  torch::Tensor stored = sequence.get_mtp_bootstrap_embedding();
  ASSERT_TRUE(stored.defined());
  EXPECT_TRUE(torch::equal(stored, output.embeddings[0]));

  output.embeddings.fill_(9.0f);
  EXPECT_TRUE(torch::equal(sequence.get_mtp_bootstrap_embedding(),
                           torch::tensor({3.0f, 4.0f})));
}

TEST(BatchTest, ProcessRawOutputStoresMtpBootstrapEmbedding) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);

  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch(&sequence);
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(
      42, std::nullopt, {}, {}, /*embeddings=*/{3.0f, 4.0f}));

  batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE);

  torch::Tensor stored = sequence.get_mtp_bootstrap_embedding();
  ASSERT_TRUE(stored.defined());
  EXPECT_TRUE(torch::equal(stored, torch::tensor({3.0f, 4.0f})));
}

TEST(BatchTest, ProcessRawOutputAccumulatesRequestSpeculativeStats) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(8);
  std::shared_ptr<SpeculativeTokenStats> request_stats =
      std::make_shared<SpeculativeTokenStats>();

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.speculative_token_stats = request_stats;

  IncrementalDecoder decoder("", 1, false, false);
  Sequence first(/*index=*/0,
                 /*prompt_token_ids=*/{10},
                 torch::Tensor(),
                 MMData(),
                 decoder,
                 seq_params);
  Sequence second(/*index=*/1,
                  /*prompt_token_ids=*/{10},
                  torch::Tensor(),
                  MMData(),
                  decoder,
                  seq_params);
  first.add_blocks(BlockType::KV, manager.allocate(1));
  second.add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&first, &second});
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(101, std::nullopt));
  raw_output.outputs.back().speculative_token_stats = {2, 5, 1};
  raw_output.outputs.push_back(make_raw_sample_output(202, std::nullopt));
  raw_output.outputs.back().speculative_token_stats = {1, 3, 1};
  batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE);

  EXPECT_EQ(request_stats->num_accepted_draft_tokens_, 3);
  EXPECT_EQ(request_stats->proposed_tokens, 8);
  EXPECT_EQ(request_stats->verified_rounds, 2);
}

TEST_F(BatchSpeculativeStatsTest, OverlapCountsOnlyRealValidationOutput) {
  Sequence sequence = make_sequence(/*enable_schedule_overlap=*/true);
  sequence.add_blocks(BlockType::KV, manager_->allocate(1));
  Batch batch(&sequence);
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput fake_output;
  fake_output.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);
  EXPECT_EQ(request_stats_->num_accepted_draft_tokens_, 0);
  EXPECT_EQ(request_stats_->proposed_tokens, 0);
  EXPECT_EQ(request_stats_->verified_rounds, 0);

  // Target prefill generates the first token without proposing any drafts.
  RawForwardOutput prefill_output;
  prefill_output.outputs.emplace_back(
      make_raw_sample_output(101, std::nullopt));
  batch.process_sample_output(prefill_output,
                              BatchOutputAction::COMMIT_PENDING);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 101);
  EXPECT_EQ(request_stats_->num_accepted_draft_tokens_, 0);
  EXPECT_EQ(request_stats_->proposed_tokens, 0);
  EXPECT_EQ(request_stats_->verified_rounds, 0);

  (void)batch.prepare_forward_input(ModelArgs(), nullptr);
  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens() + 1], -1);
  EXPECT_EQ(request_stats_->num_accepted_draft_tokens_, 0);
  EXPECT_EQ(request_stats_->proposed_tokens, 0);
  EXPECT_EQ(request_stats_->verified_rounds, 0);

  RawSampleOutput sample_output;
  sample_output.tokens = {
      RawToken{.id = 201}, RawToken{.id = 202}, RawToken{.id = 203}};
  sample_output.speculative_token_stats = {2, 3, 1};
  RawForwardOutput real_output;
  real_output.outputs.emplace_back(std::move(sample_output));
  batch.process_sample_output(real_output, BatchOutputAction::COMMIT_PENDING);

  EXPECT_EQ(sequence.num_generated_tokens(), 4);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens() + 1], 201);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens() + 2], 202);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens() + 3], 203);
  EXPECT_EQ(request_stats_->num_accepted_draft_tokens_, 2);
  EXPECT_EQ(request_stats_->proposed_tokens, 3);
  EXPECT_EQ(request_stats_->verified_rounds, 1);
}

TEST_F(BatchSpeculativeStatsTest, TruncationPreservesExecutedValidationStats) {
  for (bool stop_at_eos : {false, true}) {
    SCOPED_TRACE(stop_at_eos ? "EOS" : "maximum length");
    request_stats_ = std::make_shared<SpeculativeTokenStats>();
    stopping_checker_.set_max_generated_tokens(stop_at_eos ? 8 : 2);
    Sequence sequence = make_sequence(/*enable_schedule_overlap=*/false);
    sequence.add_blocks(BlockType::KV, manager_->allocate(1));
    Batch batch(&sequence);
    (void)batch.prepare_forward_input(ModelArgs(), nullptr);

    RawForwardOutput prefill_output;
    prefill_output.outputs.emplace_back(
        make_raw_sample_output(101, std::nullopt));
    batch.process_sample_output(prefill_output, BatchOutputAction::IMMEDIATE);
    ASSERT_EQ(sequence.num_generated_tokens(), 1);
    EXPECT_EQ(request_stats_->num_accepted_draft_tokens_, 0);
    EXPECT_EQ(request_stats_->proposed_tokens, 0);
    EXPECT_EQ(request_stats_->verified_rounds, 0);

    (void)batch.prepare_forward_input(ModelArgs(), nullptr);
    RawSampleOutput sample_output;
    sample_output.tokens = {RawToken{.id = stop_at_eos ? 100 : 201},
                            RawToken{.id = 202},
                            RawToken{.id = 203},
                            RawToken{.id = 204}};
    sample_output.speculative_token_stats = {3, 3, 1};
    RawForwardOutput real_output;
    real_output.outputs.emplace_back(std::move(sample_output));
    batch.process_sample_output(real_output, BatchOutputAction::IMMEDIATE);

    EXPECT_TRUE(sequence.finished());
    EXPECT_EQ(sequence.finish_reason(),
              stop_at_eos ? FinishReason::STOP : FinishReason::LENGTH);
    EXPECT_EQ(sequence.num_generated_tokens(), 2);
    // The verifier executed the whole block, although only one token survived.
    EXPECT_EQ(request_stats_->num_accepted_draft_tokens_, 3);
    EXPECT_EQ(request_stats_->proposed_tokens, 3);
    EXPECT_EQ(request_stats_->verified_rounds, 1);
  }
}

TEST_F(BatchSpeculativeStatsTest, ZeroDraftValidationStillCountsOneRound) {
  Sequence sequence = make_sequence(/*enable_schedule_overlap=*/false);
  sequence.add_blocks(BlockType::KV, manager_->allocate(1));
  Batch batch(&sequence);
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput prefill_output;
  prefill_output.outputs.emplace_back(
      make_raw_sample_output(101, std::nullopt));
  batch.process_sample_output(prefill_output, BatchOutputAction::IMMEDIATE);
  EXPECT_EQ(request_stats_->verified_rounds, 0);

  (void)batch.prepare_forward_input(ModelArgs(), nullptr);
  RawForwardOutput verify_output;
  verify_output.outputs.emplace_back(make_raw_sample_output(201, std::nullopt));
  verify_output.outputs.back().speculative_token_stats = {0, 0, 1};
  batch.process_sample_output(verify_output, BatchOutputAction::IMMEDIATE);

  EXPECT_EQ(request_stats_->num_accepted_draft_tokens_, 0);
  EXPECT_EQ(request_stats_->proposed_tokens, 0);
  EXPECT_EQ(request_stats_->verified_rounds, 1);
}

TEST(SequenceTest, JsonObjectCommitAdvancesGrammarOnce) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.request_id = "req-valid-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  const size_t original_num_tokens = sequence.num_tokens();

  sequence.append_token(Token(/*id=*/0));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens + 1);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 0);
  const JsonObjectGrammarState* state = sequence.json_object_state();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->snapshot().token_ids, std::vector<int32_t>({0}));
}

TEST(SequenceTest, JsonObjectOverlapCommitAdvancesGrammarOnce) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.enable_schedule_overlap = true;
  seq_params.request_id = "req-valid-overlap-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());

  sequence.append_token(Token(/*id=*/-1));
  const size_t placeholder_num_tokens = sequence.num_tokens();
  const JsonObjectGrammarState* placeholder_state =
      sequence.json_object_state();
  ASSERT_NE(placeholder_state, nullptr);
  EXPECT_TRUE(placeholder_state->snapshot().token_ids.empty());

  sequence.update_last_step_token(Token(/*id=*/0), /*token_offset=*/0);

  EXPECT_EQ(sequence.num_tokens(), placeholder_num_tokens);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 0);
  const JsonObjectGrammarState* committed_state = sequence.json_object_state();
  ASSERT_NE(committed_state, nullptr);
  EXPECT_EQ(committed_state->snapshot().token_ids, std::vector<int32_t>({0}));
}

TEST(SequenceTest, JsonObjectCommitMismatchFailsBeforeTokenMutation) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.request_id = "req-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  const size_t original_num_tokens = sequence.num_tokens();

  EXPECT_NO_FATAL_FAILURE(sequence.append_token(Token(/*id=*/1)));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens);
  ASSERT_TRUE(sequence.error_status().has_value());
  EXPECT_TRUE(sequence.finished());
  const JsonObjectGrammarState* state = sequence.json_object_state();
  ASSERT_NE(state, nullptr);
  EXPECT_TRUE(state->snapshot().token_ids.empty());
}

TEST(SequenceTest, JsonObjectOverlapMismatchKeepsPlaceholderToken) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.enable_schedule_overlap = true;
  seq_params.request_id = "req-overlap-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(Token(/*id=*/-1));
  const size_t original_num_tokens = sequence.num_tokens();

  EXPECT_NO_FATAL_FAILURE(
      sequence.update_last_step_token(Token(/*id=*/1), /*token_offset=*/0));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], -1);
  ASSERT_TRUE(sequence.error_status().has_value());
  EXPECT_TRUE(sequence.finished());
  const JsonObjectGrammarState* state = sequence.json_object_state();
  ASSERT_NE(state, nullptr);
  EXPECT_TRUE(state->snapshot().token_ids.empty());
}

TEST(BatchTest, JsonObjectCommitMismatchSkipsRemainingSampleSlotsAndEmbedding) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "x", ""},
          std::unordered_set<int32_t>{2});
  std::vector<SampleSlot> sample_slots;
  SampleSlot first_slot;
  first_slot.request_id = "sample-req";
  first_slot.sample_id = 0;
  first_slot.token_position = 2;
  sample_slots.emplace_back(first_slot);
  SampleSlot second_slot;
  second_slot.request_id = "sample-req";
  second_slot.sample_id = 1;
  second_slot.token_position = 4;
  sample_slots.emplace_back(second_slot);

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.request_id = "req-sample-slots";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 4, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11, 12, 13},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  Batch batch(&sequence);
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);
  const size_t original_num_tokens = sequence.num_tokens();

  RawForwardOutput raw_output;
  raw_output.outputs = {
      make_raw_sample_output(
          /*token_id=*/1, -0.1f, {}, {}, /*embeddings=*/{3.0f, 4.0f}),
      make_raw_sample_output(/*token_id=*/0, -0.2f)};
  EXPECT_NO_FATAL_FAILURE(
      batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens);
  EXPECT_FALSE(sequence.get_mtp_bootstrap_embedding().defined());
  ASSERT_TRUE(sequence.error_status().has_value());
  EXPECT_TRUE(sequence.finished());
}

TEST(BatchTest, JsonObjectErrorDiscardsFailedMmEmbeddingWithoutRowShift) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  sampling_param.is_embeddings = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  SequenceParams failed_params;
  failed_params.seq_capacity = 8;
  failed_params.stopping_checker = &stopping_checker;
  failed_params.sampling_param = &sampling_param;
  failed_params.request_id = "req-mm-failed";
  SequenceParams healthy_params = failed_params;
  healthy_params.request_id = "req-mm-healthy";

  MMItemVec failed_items = {MMDataItem(MMType::IMAGE)};
  MMItemVec healthy_items = {MMDataItem(MMType::IMAGE)};
  IncrementalDecoder failed_decoder("", 1, false, false);
  Sequence failed(/*index=*/0,
                  /*prompt_token_ids=*/{10},
                  torch::Tensor(),
                  MMData(MMType::IMAGE, failed_items),
                  std::move(failed_decoder),
                  failed_params);
  IncrementalDecoder healthy_decoder("", 1, false, false);
  Sequence healthy(/*index=*/0,
                   /*prompt_token_ids=*/{20},
                   torch::Tensor(),
                   MMData(MMType::IMAGE, healthy_items),
                   std::move(healthy_decoder),
                   healthy_params);
  failed.add_blocks(BlockType::KV, manager.allocate(1));
  healthy.add_blocks(BlockType::KV, manager.allocate(1));
  Batch batch({&failed, &healthy});
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput raw_output;
  raw_output.outputs = {make_raw_sample_output(/*token_id=*/0, std::nullopt),
                        make_raw_sample_output(/*token_id=*/0, std::nullopt)};
  raw_output.outputs[0].mm_embeddings = {torch::tensor({1.0f, 2.0f})};
  raw_output.outputs[1].mm_embeddings = {torch::tensor({3.0f, 4.0f})};
  raw_output.json_object_errors = {
      {failed.sample_sequence_id(), "missing prior sampled output row"}};
  batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE);

  ASSERT_TRUE(failed.error_status().has_value());
  EXPECT_TRUE(healthy.finished());
  Tokenizer tokenizer;
  SequenceOutput output = healthy.generate_output(tokenizer);
  ASSERT_TRUE(output.mm_embeddings.has_value());
  ASSERT_EQ(output.mm_embeddings->size(), 1u);
  EXPECT_TRUE(torch::equal(output.mm_embeddings->at(0).embedding,
                           raw_output.outputs[1].mm_embeddings[0]));
}

TEST(BatchTest, DecodeForwardInputConsumesMtpBootstrap) {
  KVCacheManager::Options options;
  options.num_blocks(8).block_size(4).enable_disagg_pd(true);
  options.max_seqs_per_batch(1024);
  options.num_speculative_tokens(1);
  options.num_embedding_blocks(8);
  KVCacheManager manager(options, /*dp_size=*/1);

  Sequence sequence = make_basic_sequence({1, 2, 3});
  ASSERT_TRUE(manager.allocate(&sequence));
  ASSERT_GE(sequence.get_embedding_block_id(), 0);
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(Token(42));

  torch::Tensor embedding = torch::tensor({3.0f, 4.0f});
  sequence.update_mtp_bootstrap_embedding(embedding);

  Batch batch(&sequence);
  ForwardInput forward_input =
      batch.prepare_forward_input(ModelArgs(), nullptr);

  const auto& embed_params = forward_input.input_params.embedding;
  EXPECT_EQ(embed_params.mtp_bootstrap_row_idxes, std::vector<int32_t>{0});
  ASSERT_TRUE(embed_params.mtp_bootstrap_embeddings.defined());
  EXPECT_TRUE(torch::equal(embed_params.mtp_bootstrap_embeddings,
                           embedding.unsqueeze(0)));
  EXPECT_FALSE(sequence.get_mtp_bootstrap_embedding().defined());
}

TEST(BatchTest, MtpBootstrapPlaceholderUsesSequenceOverlapOption) {
  ScopedScheduleOverlap global_overlap(/*enabled=*/false);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  Sequence sequence = make_overlap_sequence(
      {1, 2, 3}, /*seq_capacity=*/16, &sampling_param, &stopping_checker);
  sequence.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(Token(/*id=*/-1));
  sequence.update_mtp_bootstrap_embedding(torch::tensor({3.0f, 4.0f}));

  Batch batch(&sequence);
  const ForwardInput input = batch.prepare_forward_input(ModelArgs());

  EXPECT_TRUE(input.input_params.embedding.mtp_bootstrap_row_idxes.empty());
  EXPECT_FALSE(input.input_params.embedding.mtp_bootstrap_embeddings.defined());
}

TEST(BatchTest, DecodeForwardInputMapsSparseMtpBootstrapRows) {
  KVCacheManager::Options options;
  options.num_blocks(8).block_size(4).enable_disagg_pd(true);
  options.max_seqs_per_batch(1024);
  options.num_speculative_tokens(1);
  options.num_embedding_blocks(8);
  KVCacheManager manager(options, /*dp_size=*/1);

  Sequence first = make_basic_sequence({1, 2, 3});
  ASSERT_TRUE(manager.allocate(&first));
  first.kv_state().set_kv_cache_tokens_num(first.num_prompt_tokens());
  first.append_token(Token(41));

  Sequence second = make_basic_sequence({4, 5, 6});
  ASSERT_TRUE(manager.allocate(&second));
  second.kv_state().set_kv_cache_tokens_num(second.num_prompt_tokens());
  second.append_token(Token(42));

  torch::Tensor embedding = torch::tensor({3.0f, 4.0f});
  second.update_mtp_bootstrap_embedding(embedding);

  Batch batch({&first, &second});
  ForwardInput forward_input =
      batch.prepare_forward_input(ModelArgs(), nullptr);

  const auto& embed_params = forward_input.input_params.embedding;
  EXPECT_EQ(embed_params.mtp_bootstrap_row_idxes, std::vector<int32_t>{1});
  ASSERT_TRUE(embed_params.mtp_bootstrap_embeddings.defined());
  EXPECT_TRUE(torch::equal(embed_params.mtp_bootstrap_embeddings,
                           embedding.unsqueeze(0)));
}

TEST(BatchTest, MixedPrefillSchedulesOnlyVisibleVisionItems) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  const torch::Tensor visible_pixels = torch::tensor({{1.0f, 2.0f}});
  MMDataItem visible_image(MMType::IMAGE,
                           MMDict{{"pixel_values", visible_pixels}});
  visible_image.mutable_state().mutable_token_pos() = {/*offset=*/1,
                                                       /*length=*/2};
  MMDataItem later_image(
      MMType::IMAGE, MMDict{{"pixel_values", torch::tensor({{3.0f, 4.0f}})}});
  later_image.mutable_state().mutable_token_pos() = {/*offset=*/4,
                                                     /*length=*/1};
  Sequence sequence = make_basic_sequence(
      {10, 11, 12, 13, 14},
      MMData(MMType::IMAGE, MMItemVec{visible_image, later_image}));
  sequence.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/2));
  Sequence text = make_basic_sequence({7, 8});
  text.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
  Batch batch;
  batch.add(&text, /*allowed_max_token=*/2);
  batch.add(&sequence, /*allowed_max_token=*/3);

  ForwardInput input = batch.prepare_forward_input(
      ModelArgs(), /*thread_pool=*/nullptr, {.use_vlm_transport = true});

  ASSERT_TRUE(input.uses_vlm_transport());
  ASSERT_TRUE(input.input_params.has_multimodal_input());
  EXPECT_FALSE(input.uses_mrope());
  EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_prefill());
  EXPECT_EQ(input.input_params.meta.num_sequences, 2);
  EXPECT_TRUE(equal(input.token_ids, std::vector<int32_t>{7, 8, 10, 11, 12}));
  EXPECT_TRUE(equal(input.positions, std::vector<int32_t>{0, 1, 0, 1, 2}));
  const MMBatchData& vision = input.input_params.multimodal->mm_data;
  ASSERT_TRUE(vision.valid());
  ASSERT_EQ(vision.mm_data_vec().size(), 1u);
  const MMData& scheduled_data = vision.mm_data_vec().front();
  ASSERT_TRUE(scheduled_data.hold<MMItemVec>());
  const MMItemVec& scheduled_items = scheduled_data.items<MMItemVec>();
  ASSERT_EQ(scheduled_items.size(), 1u);
  const MMItemState& scheduled_state = scheduled_items.front().state();
  EXPECT_EQ(scheduled_state.seq_index(), 1);
  EXPECT_EQ(scheduled_state.schedule_data().start_pos, 0);
  EXPECT_EQ(scheduled_state.schedule_data().end_pos, 2);
  const auto pixels = vision.get<torch::Tensor>("pixel_values");
  ASSERT_TRUE(pixels.has_value());
  EXPECT_TRUE(torch::equal(*pixels, visible_pixels));
}

TEST(BatchTest, NativeVlmDecodeKeepsDomainWithoutVisionPayload) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  MMDataItem image(MMType::IMAGE,
                   MMDict{{"pixel_values", torch::tensor({{1.0f, 2.0f}})}});
  image.mutable_state().mutable_token_pos() = {/*offset=*/1, /*length=*/2};
  Sequence sequence = make_basic_sequence(
      {10, 11, 12}, MMData(MMType::IMAGE, MMItemVec{image}));
  sequence.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(Token(13));
  Batch batch({&sequence});

  ForwardInput input = batch.prepare_forward_input(
      ModelArgs(), /*thread_pool=*/nullptr, {.use_vlm_transport = true});

  ASSERT_TRUE(input.uses_vlm_transport());
  EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_decode());
  EXPECT_EQ(input.input_params.meta.num_sequences, 1);
  EXPECT_TRUE(equal(input.token_ids, std::vector<int32_t>{13}));
  EXPECT_TRUE(equal(input.positions, std::vector<int32_t>{3}));
  EXPECT_FALSE(input.input_params.has_multimodal_input());
  EXPECT_TRUE(input.input_params.multimodal->mm_data.mm_data_vec().empty());
  EXPECT_TRUE(sequence.mm_data().valid());
}

TEST(BatchTest, NativeVlmChunkRetainsAllMropePositionAxes) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({10, 11, 12, 13, 14});
  sequence.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/2));
  sequence.kv_state().set_kv_cache_tokens_num(/*size=*/1);
  const torch::Tensor cached_positions = torch::tensor(
      {{0, 1, 2, 3, 4}, {10, 11, 12, 13, 14}, {20, 21, 22, 23, 24}},
      torch::kInt);
  sequence.set_mrope_positions(cached_positions);
  ModelArgs args;
  args.rope_scaling_rope_type("mrope");
  ForwardInput input(/*is_multimodal=*/true);
  {
    Batch batch;
    batch.add(&sequence, /*allowed_max_token=*/2);
    input = batch.prepare_forward_input(
        args, /*thread_pool=*/nullptr, {.use_vlm_transport = true});
  }
  sequence.set_mrope_positions(torch::Tensor());

  const torch::Tensor expected_positions =
      torch::tensor({{1, 2}, {11, 12}, {21, 22}}, torch::kInt);
  ASSERT_TRUE(input.uses_vlm_transport());
  EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_chunked_prefill());
  EXPECT_TRUE(equal(input.token_ids, std::vector<int32_t>{11, 12}));
  EXPECT_FALSE(input.input_params.has_multimodal_input());
  EXPECT_TRUE(input.uses_mrope());
  EXPECT_TRUE(torch::equal(input.positions, expected_positions));
  EXPECT_TRUE(torch::equal(input.positions_host, expected_positions));
}

TEST(BatchTest, Basic) {
  // use init device to trigger the loading of torch backend for different
  // devices
  //  since the allocation of pinnned memory on cpu is still backend-dependent.
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 20;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.frequency_penalty = 0.1;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(20);
  const size_t capacity = 100;
  SequenceParams seq_params;
  seq_params.seq_capacity = capacity;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder fake_decoder1("", 1, false, false);
  // prepare sequences
  // sequence in prefill phase
  Sequence seq1(/*index=*/0,
                /*token_ids=*/{1, 3, 5, 7, 5, 4, 3, 2, 1},
                input_embedding,
                mm_data,
                std::move(fake_decoder1),
                seq_params);

  seq1.add_blocks(BlockType::KV, manager.allocate(3));  // [1, 2, 3]

  IncrementalDecoder fake_decoder2("", 2, false, false);
  // seq in decode phase
  Sequence seq2(/*index=*/0,
                /*token_ids=*/{2, 4, 6, 8, 6, 4, 2},
                input_embedding,
                mm_data,
                std::move(fake_decoder2),
                seq_params);
  seq2.add_blocks(BlockType::KV, manager.allocate(4));  // [4, 5, 6, 7]
  seq2.kv_state().incr_kv_cache_tokens_num(/*size=*/7);
  seq2.append_token(Token(/*id=*/100));

  IncrementalDecoder fake_decoder3("", 3, false, false);
  // seq in decode phase
  Sequence seq3(
      /*index=*/0,
      /*token_ids=*/{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19},
      input_embedding,
      mm_data,
      std::move(fake_decoder3),
      seq_params);
  seq3.add_blocks(BlockType::KV, manager.allocate(5));  // [8, 9, 10, 11, 12]
  seq3.kv_state().incr_kv_cache_tokens_num(/*size=*/15);
  seq3.append_token(Token(/*id=*/200));

  IncrementalDecoder fake_decoder4("", 4, false, false);
  Sequence seq4(/*index=*/0,
                /*token_ids=*/{1, 3, 5, 7, 5, 4, 3, 2, 1},
                input_embedding,
                mm_data,
                std::move(fake_decoder4),
                seq_params);
  seq4.kv_state().add_blocks(BlockType::KV,
                             manager.allocate(3));  // [13, 14, 15]
  seq4.kv_state().incr_kv_cache_tokens_num(/*size=*/4);

  // define outputs
  Batch batch({&seq1, &seq2, &seq3});
  // allowed chunk size 4
  batch.add(&seq4, 4);
  ForwardInput forward_input =
      batch.prepare_forward_input(ModelArgs(), nullptr);

  // check num tokens in kv cache
  EXPECT_EQ(seq1.kv_state().kv_cache_tokens_num(), 9);
  EXPECT_EQ(seq2.kv_state().kv_cache_tokens_num(), 8);
  EXPECT_EQ(seq3.kv_state().kv_cache_tokens_num(), 16);
  EXPECT_EQ(seq4.kv_state().kv_cache_tokens_num(), 8);

  // clang-format off
  // check the flatten token ids
  const std::vector<int32_t> expcted_tokens = {
      /*seq1*/ 1, 3, 5, 7, 5, 4, 3, 2, 1, 
      /*seq2*/ 100, 
      /*seq3*/ 200,
      /*seq4*/ 5, 4, 3, 2};
  EXPECT_TRUE(equal(forward_input.token_ids, expcted_tokens));

  // check the flatten positions
  const std::vector<int32_t> expected_pos = {
    /*seq1*/ 0, 1, 2, 3, 4, 5, 6, 7, 8,
    /*seq2*/ 7, 
    /*seq3*/ 15,
    /*seq4*/ 4, 5, 6, 7};
  EXPECT_TRUE(equal(forward_input.positions, expected_pos));

  // check the input parameters
  const auto& input_params = forward_input.input_params;
  EXPECT_TRUE(input_params.meta.batch_forward_type.is_mixed());
  EXPECT_EQ(input_params.meta.num_sequences, 4);
  EXPECT_EQ(input_params.meta.kv_max_seq_len, 16);
  EXPECT_EQ(input_params.embedding.embedding_ids, std::vector<int32_t>({-1, -1, -1}));
  EXPECT_EQ(input_params.embedding.linear_state_ids,
            std::vector<int32_t>({-1, -1, -1, -1}));

  const std::vector<int32_t> q_cu_seq_lens = {0, 9, 10, 11, 15};
  EXPECT_TRUE(equal(input_params.attention.device.q_cu_seq_lens, q_cu_seq_lens));

//  seq4's kv_seq_len = q_len + num_cached_tokens (q_len<=max_allowed_tokens)
  const std::vector<int32_t> kv_seq_lens = {9, 8, 16, 8};
  EXPECT_TRUE(equal(input_params.attention.device.kv_seq_lens, kv_seq_lens));

  const std::vector<int32_t> new_cache_slots = {
    /*seq1*/ 4, 5, 6, 7, 8, 9, 10, 11, 12, 
    /*seq2*/ 23, 
    /*seq3*/ 47,
    /*seq4*/ 56,57,58,59
    };
  EXPECT_TRUE(equal(input_params.attention.device.new_cache_slots, new_cache_slots));

  const std::vector<int32_t> block_tables = {
    /*seq1*/ 1, 2, 3,  0,  0,
    /*seq2*/ 4, 5, 6,  7,  0,
    /*seq3*/ 8, 9, 10, 11, 12,
    /*seq4*/ 13, 14, 15, 0, 0};
  EXPECT_TRUE(equal(input_params.attention.device.block_tables, block_tables));

  // const std::vector<int32_t> last_token_idxes = {8, 9, 10};
  // EXPECT_TRUE(equal(input_params.last_token_idxes, last_token_idxes));

  const auto& sampling_params = forward_input.sampling_params;
  const std::vector<int64_t> unique_ids = {
    /*seq1*/   2,  4,  7,  5,  3,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
    /*seq2*/ 100,  8,  6,  4,  2,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 
    /*seq3*/ 200,  19, 17, 1,  2,  15, 3,  4,  5,  6,  7,  8,  9, 10, 11, 13
    };
  // seq4 has no sampling parameters
  EXPECT_TRUE(equal(sampling_params.unique_token_ids(), unique_ids));

  const std::vector<int32_t> expected_logits_indices = {8,9,10};
  // seq4 has no sampling parameters
  EXPECT_EQ(sampling_params.logits_indices().size(0), batch.size()-1);
  EXPECT_TRUE(equal(sampling_params.logits_indices(), expected_logits_indices));

  // clang-format on
}

TEST(BatchTest, SampleRequestInjectsAllMatchedSlots) {
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  const size_t capacity = 32;
  std::vector<SampleSlot> sample_slots;

  SampleSlot first_slot;
  first_slot.request_id = "sample-req";
  first_slot.sample_id = 0;
  first_slot.token_position = 2;
  sample_slots.push_back(first_slot);

  SampleSlot second_slot;
  second_slot.request_id = "sample-req";
  second_slot.sample_id = 1;
  second_slot.token_position = 5;
  sample_slots.push_back(second_slot);

  SequenceParams seq_params;
  seq_params.seq_capacity = capacity;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11, 12, 13, 14},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(2));

  Batch batch({&seq});
  ForwardInput forward_input =
      batch.prepare_forward_input(ModelArgs(), nullptr);

  const auto& sampling_params_out = forward_input.sampling_params;
  const std::vector<int32_t> expected_logits_indices = {1, 4};
  EXPECT_TRUE(
      equal(sampling_params_out.logits_indices(), expected_logits_indices));
  EXPECT_EQ(sampling_params_out.logits_indices().size(0), 2);
}

TEST(BatchTest, JsonObjectSampleSequenceIdsFollowSamplingRows) {
  ScopedJsonObjectOutput disabled_globally(/*enabled=*/false);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "\"", "a", ":", "1", ""},
          std::unordered_set<int32_t>{6});

  SequenceParams first_params;
  first_params.seq_capacity = 16;
  first_params.stopping_checker = &stopping_checker;
  first_params.sampling_param = &sampling_param;
  first_params.request_id = "req-shared";
  first_params.json_object_grammar = grammar;
  first_params.enable_schedule_overlap = true;

  SequenceParams second_params = first_params;
  second_params.request_id = "req-shared";
  second_params.json_object_grammar.reset();

  IncrementalDecoder first_decoder("", 2, false, false);
  Sequence first(/*index=*/0,
                 /*token_ids=*/{10, 11},
                 torch::Tensor(),
                 MMData(),
                 std::move(first_decoder),
                 first_params);
  first.add_blocks(BlockType::KV, manager.allocate(1));

  IncrementalDecoder second_decoder("", 2, false, false);
  Sequence second(/*index=*/1,
                  /*token_ids=*/{20, 21},
                  torch::Tensor(),
                  MMData(),
                  std::move(second_decoder),
                  second_params);
  second.add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&second, &first});
  ForwardInput forward_input =
      batch.prepare_forward_input(ModelArgs(), nullptr);

  EXPECT_EQ(forward_input.sample_sequence_ids,
            std::vector<std::string>({"req-shared#1", "req-shared#0"}));
  EXPECT_EQ(forward_input.sample_prior_output_rows,
            std::vector<int32_t>({-1, -1}));
  ASSERT_EQ(forward_input.json_object_states.size(), 2u);
  ASSERT_TRUE(forward_input.sampling_params.filter_bitmask().defined());
  EXPECT_EQ(forward_input.sampling_params.filter_bitmask().size(0), 2);
  EXPECT_EQ(forward_input.sampling_params.filter_bitmask().size(1), 1);
  EXPECT_EQ(forward_input.sampling_params.filter_bitmask()
                .index({0, 0})
                .item<int32_t>(),
            -1);
  EXPECT_NE(forward_input.sampling_params.filter_bitmask()
                .index({1, 0})
                .item<int32_t>(),
            -1);

  RawForwardOutput fake_output;
  fake_output.outputs = {make_raw_sample_output(-1, std::nullopt),
                         make_raw_sample_output(-2, std::nullopt)};
  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);
  ForwardInput next_input = batch.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_EQ(next_input.sample_prior_output_rows, std::vector<int32_t>({0, 1}));
}

TEST(BatchTest, ReorderedMtpAcceptedRowsCommitToOwningSequences) {
  ScopedJsonObjectOutput disabled_globally(/*enabled=*/false);
  BlockManager::Options options;
  options.num_blocks(8).block_size(16);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(16);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{",
                                   "\"a\"",
                                   ":",
                                   "1",
                                   "}",
                                   "stop",
                                   "plain-6",
                                   "plain-7",
                                   "plain-8",
                                   "]",
                                   "plain-10",
                                   "plain-11",
                                   "plain-12",
                                   "plain-13",
                                   "plain-14",
                                   "plain-15"},
          std::unordered_set<int32_t>{5});

  SequenceParams constrained_params;
  constrained_params.seq_capacity = 16;
  constrained_params.stopping_checker = &stopping_checker;
  constrained_params.sampling_param = &sampling_param;
  constrained_params.request_id = "req-json-chain";
  constrained_params.json_object_grammar = grammar;
  constrained_params.json_reasoning_enabled = false;
  constrained_params.enable_schedule_overlap = true;

  SequenceParams plain_params = constrained_params;
  plain_params.request_id = "req-plain-chain";
  plain_params.json_object_grammar.reset();

  IncrementalDecoder constrained_decoder("", 2, false, false);
  Sequence constrained(/*index=*/0,
                       /*prompt_token_ids=*/{100, 101},
                       torch::Tensor(),
                       MMData(),
                       std::move(constrained_decoder),
                       constrained_params);
  constrained.add_blocks(BlockType::KV, manager.allocate(1));

  IncrementalDecoder plain_decoder("", 2, false, false);
  Sequence plain(/*index=*/1,
                 /*prompt_token_ids=*/{200, 201},
                 torch::Tensor(),
                 MMData(),
                 std::move(plain_decoder),
                 plain_params);
  plain.add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&plain, &constrained});
  ForwardInput first_input = batch.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_EQ(
      first_input.sample_sequence_ids,
      std::vector<std::string>({"req-plain-chain#1", "req-json-chain#0"}));
  EXPECT_TRUE(equal(first_input.sampling_params.logits_indices(),
                    std::vector<int32_t>({1, 3})));
  ASSERT_EQ(first_input.json_object_states.size(), 2u);
  EXPECT_FALSE(first_input.json_object_states[0].initialized());
  EXPECT_TRUE(first_input.json_object_states[1].initialized());

  RawForwardOutput fake_output;
  fake_output.outputs = {make_raw_sample_output(-1, std::nullopt),
                         make_raw_sample_output(-2, std::nullopt)};
  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);
  ForwardInput commit_input = batch.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_EQ(
      commit_input.sample_sequence_ids,
      std::vector<std::string>({"req-plain-chain#1", "req-json-chain#0"}));
  EXPECT_EQ(commit_input.sample_prior_output_rows,
            std::vector<int32_t>({0, 1}));

  const torch::Tensor draft_token_ids =
      torch::tensor({{10, 11, 12, 13, 14}, {0, 1, 9, 3, 4}}, torch::kInt64);
  const torch::Tensor target_token_ids =
      torch::tensor({{10, 11, 12, 13, 14}, {0, 1, 2, 3, 4}}, torch::kInt64);
  const torch::Tensor bonus_token_ids =
      torch::tensor({{15}, {5}}, torch::kInt64);
  torch::Tensor target_logits = torch::zeros({2, 6, 16}, torch::kFloat32);
  for (int64_t row = 0; row < target_token_ids.size(0); ++row) {
    for (int64_t step = 0; step < target_token_ids.size(1); ++step) {
      target_logits.index_put_(
          {row, step, target_token_ids.index({row, step}).item<int64_t>()},
          20.0F);
    }
    target_logits.index_put_(
        {row, 5, bonus_token_ids.index({row, 0}).item<int64_t>()}, 20.0F);
  }
  const SamplingParameters rejection_params = testutil::make_rejection_params();
  const SampleOutput accepted_output =
      rejection_sample(rejection_params,
                       draft_token_ids,
                       {},
                       testutil::flatten_rows(target_logits));
  EXPECT_TRUE(torch::equal(
      accepted_output.next_tokens,
      torch::tensor({{10, 11, 12, 13, 14, 15}, {0, 1, 2, -1, -1, -1}},
                    torch::kInt64)));

  JsonObjectGrammarState expected_constrained_state = grammar->initial_state();
  ASSERT_TRUE(expected_constrained_state.accept_token(0));
  ASSERT_TRUE(expected_constrained_state.accept_token(1));
  JsonObjectGrammarState probe = expected_constrained_state;
  EXPECT_FALSE(probe.accept_token(9));
  ASSERT_TRUE(expected_constrained_state.accept_token(2));

  ForwardOutput forward_output;
  forward_output.sample_output.next_tokens = accepted_output.next_tokens;
  proto::LLMForwardResponse proto_output;
  ASSERT_TRUE(encode_llm_output(forward_output, /*stats=*/{}, &proto_output));
  RawForwardOutput raw_output;
  ASSERT_TRUE(decode_llm_output(proto_output, raw_output));
  ASSERT_EQ(raw_output.outputs.size(), 2u);
  EXPECT_EQ(raw_output.outputs[0].tokens.size(), 6u);
  EXPECT_EQ(raw_output.outputs[0].tokens.back().id, 15);
  EXPECT_EQ(raw_output.outputs[1].tokens.size(), 3u);
  EXPECT_EQ(raw_output.outputs[1].tokens.back().id, 2);

  EXPECT_NO_FATAL_FAILURE(batch.process_sample_output(
      raw_output, BatchOutputAction::COMMIT_PENDING));
  ASSERT_FALSE(plain.error_status().has_value());
  ASSERT_FALSE(constrained.error_status().has_value());
  ASSERT_EQ(plain.num_generated_tokens(), 6u);
  ASSERT_EQ(constrained.num_generated_tokens(), 3u);
  for (size_t token_idx = 0; token_idx < 6; ++token_idx) {
    EXPECT_EQ(plain.tokens()[plain.num_prompt_tokens() + token_idx],
              10 + token_idx);
  }
  EXPECT_EQ(constrained.tokens()[constrained.num_prompt_tokens()], 0);
  EXPECT_EQ(constrained.tokens()[constrained.num_prompt_tokens() + 1], 1);
  EXPECT_EQ(constrained.tokens()[constrained.num_prompt_tokens() + 2], 2);
  ASSERT_NE(constrained.json_object_state(), nullptr);
  EXPECT_EQ(constrained.json_object_state()->fingerprint(),
            expected_constrained_state.fingerprint());
}

TEST(BatchTest, JsonObjectMetadataIsSkippedWhenDisabled) {
  ScopedJsonObjectOutput enabled_globally(/*enabled=*/true);
  BlockManager::Options options;
  options.num_blocks(4).block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "\"", "a", ":", "1", ""},
          std::unordered_set<int32_t>{6});

  SequenceParams sequence_params;
  sequence_params.seq_capacity = 16;
  sequence_params.stopping_checker = &stopping_checker;
  sequence_params.sampling_param = &sampling_param;
  sequence_params.request_id = "req-disabled";
  sequence_params.json_object_grammar = grammar;
  sequence_params.enable_schedule_overlap = true;

  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    sequence_params);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&sequence});
  ForwardInput forward_input = batch.prepare_forward_input(
      ModelArgs(), nullptr, {.enable_json_object_output = false});

  EXPECT_TRUE(forward_input.json_object_states.empty());
  EXPECT_TRUE(forward_input.json_object_state_snapshots.empty());
  EXPECT_EQ(forward_input.sample_sequence_ids,
            std::vector<std::string>{sequence.sample_sequence_id()});
  EXPECT_EQ(forward_input.sample_prior_output_rows, std::vector<int32_t>{-1});
  EXPECT_FALSE(forward_input.sampling_params.filter_bitmask().defined());
}

TEST(BatchTest, ChunkedPDTransferUsesStepWindow) {
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;
  seq_params.request_id = "req-1";

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3, 4, 5, 6, 7, 8},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(2));

  TransferKVInfo info;
  info.request_id = "req-1";
  info.mappings.emplace_back(make_mapping(BlockType::KV, {100, 101, 102, 103}));
  info.dp_rank = 0;
  info.remote_instance_info.dp_size = 1;
  seq.kv_state().start_pd_send(std::move(info));

  SchedulerTaskQueue scheduler_tasks;
  auto connector = PDConnector::create(scheduler_tasks,
                                       /*cache=*/nullptr,
                                       /*transport=*/nullptr,
                                       /*transfer_mode=*/"PUSH");
  BatchGroup batches(1);
  auto& batch = batches[0];
  batch.add(&seq, 8);
  connector->bind_batch(batches, 1);
  ForwardInput input = batch.prepare_forward_input(ModelArgs());

  ASSERT_EQ(input.transfer_kv_infos.size(), 1u);
  const KVTransferMapping& mapping =
      find_mapping(input.transfer_kv_infos[0], BlockType::KV);
  EXPECT_EQ(mapping.local_ids, (std::vector<uint64_t>{1, 2}));
  EXPECT_EQ(mapping.remote_ids, (std::vector<uint64_t>{100, 101}));
  batch.process_sample_output(RawForwardOutput{}, BatchOutputAction::IMMEDIATE);
  scheduler_tasks.run_ready();
  seq.kv_state().pd_transfer()->wait_for_push();
  const auto next = seq.kv_state().prepare_pd_push(/*seq_len=*/8,
                                                   /*kv_split_size=*/1);
  EXPECT_TRUE(next.info.mappings.front().remote_ids.empty());
}

TEST(BatchTest, PrefixCacheTransferIgnoresKvCacheCursor) {
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(8).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;
  seq_params.request_id = "req-prefix";

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(3));
  seq.kv_state().set_kv_cache_tokens_num(8);

  TransferKVInfo info;
  info.request_id = "req-prefix";
  info.mappings.emplace_back(make_mapping(BlockType::KV, {100, 101, 102}));
  info.dp_rank = 0;
  info.remote_instance_info.dp_size = 1;
  seq.kv_state().start_pd_send(std::move(info));

  SchedulerTaskQueue scheduler_tasks;
  auto connector = PDConnector::create(scheduler_tasks,
                                       /*cache=*/nullptr,
                                       /*transport=*/nullptr,
                                       /*transfer_mode=*/"PUSH");
  BatchGroup batches(1);
  auto& batch = batches[0];
  batch.add(&seq, 2);
  connector->bind_batch(batches, 1);
  ForwardInput input = batch.prepare_forward_input(ModelArgs());

  ASSERT_EQ(input.transfer_kv_infos.size(), 1u);
  const KVTransferMapping& mapping =
      find_mapping(input.transfer_kv_infos[0], BlockType::KV);
  EXPECT_EQ(mapping.local_ids, (std::vector<uint64_t>{1, 2, 3}));
  EXPECT_EQ(mapping.remote_ids, (std::vector<uint64_t>{100, 101, 102}));
  batch.process_sample_output(RawForwardOutput{}, BatchOutputAction::IMMEDIATE);
  scheduler_tasks.run_ready();
  seq.kv_state().pd_transfer()->wait_for_push();
  const auto next = seq.kv_state().prepare_pd_push(/*seq_len=*/10,
                                                   /*kv_split_size=*/1);
  EXPECT_EQ(next.info.mappings.front().remote_ids, std::vector<uint64_t>{102});
}

TEST(BatchTest, ForwardInputPackedRoundTripPreservesTransportFields) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;
  seq_params.is_graph_warmup = true;
  seq_params.request_id = "req-packed";

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3, 4},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(1));

  TransferKVInfo info;
  info.request_id = "req-packed";
  info.mappings.emplace_back(make_mapping(BlockType::KV, {100, 101}));
  info.dp_rank = 1;
  info.remote_instance_info.dp_size = 2;
  seq.kv_state().start_pd_send(std::move(info));

  SchedulerTaskQueue scheduler_tasks;
  auto connector = PDConnector::create(scheduler_tasks,
                                       /*cache=*/nullptr,
                                       /*transport=*/nullptr,
                                       /*transfer_mode=*/"PUSH");
  BatchGroup batches(1);
  auto& batch = batches[0];
  batch.add(&seq, 4);
  connector->bind_batch(batches, 1);
  ForwardInput input = batch.prepare_forward_input(ModelArgs());
  input.input_params.parallel.dp_global_sequence_nums = {1, 0};
  input.input_params.embedding.mtp_bootstrap_row_idxes = {0};
  input.input_params.embedding.mtp_bootstrap_embeddings =
      torch::tensor({{3.0f, 4.0f}});
  input.sample_sequence_ids = {"req-packed#0"};
  input.sample_prior_output_rows = {3};
  input.sampling_params.filter_bitmask() =
      torch::tensor({{static_cast<int32_t>(-1)}},
                    torch::TensorOptions().dtype(torch::kInt32));
  bool is_creator = false;
  auto shm_name =
      SharedMemoryTransport::create_unique_name("batch_test_forward_input",
                                                /*dp_group=*/0,
                                                ForwardType::RAW_INPUT,
                                                /*rank=*/0);
  SharedMemoryTransport writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_INPUT);
  bool is_reader_creator = false;
  SharedMemoryTransport reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_INPUT);

  ASSERT_TRUE(writer_manager.input_write(input));

  ForwardInput round_trip;
  reader_manager.input_read(round_trip, torch::Device(torch::kCPU));

  EXPECT_EQ(round_trip.input_params.meta.batch_id, batch.batch_id());
  EXPECT_TRUE(round_trip.input_params.meta.is_graph_warmup);
  EXPECT_TRUE(equal(round_trip.token_ids, std::vector<int32_t>({1, 2, 3, 4})));
  ASSERT_EQ(round_trip.transfer_kv_infos.size(), 1u);
  const KVTransferMapping& mapping =
      find_mapping(round_trip.transfer_kv_infos[0], BlockType::KV);
  EXPECT_EQ(mapping.local_ids, (std::vector<uint64_t>{1}));
  EXPECT_EQ(mapping.remote_ids, (std::vector<uint64_t>{100}));
  EXPECT_EQ(round_trip.input_params.embedding.mtp_bootstrap_row_idxes,
            std::vector<int32_t>{0});
  EXPECT_EQ(round_trip.input_params.parallel.dp_global_sequence_nums,
            (std::vector<int32_t>{1, 0}));
  EXPECT_EQ(round_trip.sample_sequence_ids,
            std::vector<std::string>{"req-packed#0"});
  EXPECT_EQ(round_trip.sample_prior_output_rows, std::vector<int32_t>{3});
  ASSERT_TRUE(round_trip.sampling_params.filter_bitmask().defined());
  EXPECT_TRUE(
      torch::equal(round_trip.sampling_params.filter_bitmask().to(torch::kCPU),
                   input.sampling_params.filter_bitmask()));
  ASSERT_TRUE(
      round_trip.input_params.embedding.mtp_bootstrap_embeddings.defined());
  EXPECT_TRUE(torch::equal(
      round_trip.input_params.embedding.mtp_bootstrap_embeddings.to(
          torch::kCPU),
      torch::tensor({{3.0f, 4.0f}})));
}

TEST(BatchTest, NativeDiTShmRoundTripOwnsTensorSourcesAcrossSegmentOverwrite) {
  DiTForwardInput input;
  input.model_params.batch_size = 2;
  input.model_params.prompts = {"first prompt", "second prompt"};
  input.model_params.prompts_2 = {"first detail", "second detail"};
  input.model_params.negative_prompts = {"first exclusion", "second exclusion"};
  input.model_params.negative_prompts_2 = {"first negative detail",
                                           "second negative detail"};
  input.model_params.generation_params.width = 640;
  input.model_params.generation_params.height = 480;
  input.model_params.generation_params.seed = 1234567;
  input.model_params.generation_params.seed_is_set = true;
  input.model_params.generation_params.audio_sampling_rate = 48000;
  input.model_params.tensor_sources.add("latent", torch::tensor({1.5f, 2.5f}));
  input.model_params.tensor_sources.add("prompt_embed",
                                        torch::tensor({3.5f, 4.5f}));
  input.model_params.media_sources.add(
      "prompt_audio", "audio", torch::tensor({0.25f, 0.5f}));

  DiTForwardInput round_trip;
  {
    const std::string shm_name =
        SharedMemoryTransport::create_unique_name("batch_test_native_dit",
                                                  /*dp_group=*/0,
                                                  ForwardType::RAW_INPUT,
                                                  /*rank=*/0);
    bool is_creator = false;
    SharedMemoryTransport writer_manager(shm_name,
                                         /*size=*/1 << 20,
                                         is_creator,
                                         ForwardType::RAW_INPUT);
    bool is_reader_creator = false;
    SharedMemoryTransport reader_manager(shm_name,
                                         /*size=*/1 << 20,
                                         is_reader_creator,
                                         ForwardType::RAW_INPUT);
    ASSERT_TRUE(writer_manager.input_write(input));
    reader_manager.input_read(round_trip);

    DiTForwardInput overwrite_input = input;
    overwrite_input.model_params.batch_size = 9;
    for (NamedTensor& source :
         overwrite_input.model_params.tensor_sources.entries()) {
      source.tensor = torch::zeros_like(source.tensor);
    }
    for (MediaNamedTensor& source :
         overwrite_input.model_params.media_sources.entries()) {
      source.tensor = torch::zeros_like(source.tensor);
    }
    ASSERT_TRUE(writer_manager.input_write(overwrite_input));

    DiTForwardInput overwritten_round_trip;
    reader_manager.input_read(overwritten_round_trip);
    EXPECT_EQ(overwritten_round_trip.model_params.batch_size, 9);
    ASSERT_EQ(overwritten_round_trip.model_params.media_sources.size(), 1u);
    EXPECT_TRUE(torch::equal(
        overwritten_round_trip.model_params.media_sources.entries()[0].tensor,
        torch::zeros({2}, torch::dtype(torch::kFloat32))));
  }

  EXPECT_EQ(round_trip.model_params.batch_size, input.model_params.batch_size);
  EXPECT_EQ(round_trip.model_params.prompts, input.model_params.prompts);
  EXPECT_EQ(round_trip.model_params.prompts_2, input.model_params.prompts_2);
  EXPECT_EQ(round_trip.model_params.negative_prompts,
            input.model_params.negative_prompts);
  EXPECT_EQ(round_trip.model_params.negative_prompts_2,
            input.model_params.negative_prompts_2);
  EXPECT_EQ(round_trip.model_params.generation_params,
            input.model_params.generation_params);

  ASSERT_EQ(round_trip.model_params.media_sources.size(),
            input.model_params.media_sources.size());
  for (size_t index = 0; index < input.model_params.media_sources.size();
       ++index) {
    const MediaNamedTensor& actual_source =
        round_trip.model_params.media_sources.at(index);
    const MediaNamedTensor& expected_source =
        input.model_params.media_sources.at(index);
    EXPECT_EQ(actual_source.name, expected_source.name);
    EXPECT_EQ(actual_source.modality, expected_source.modality);
    EXPECT_EQ(actual_source.tensor.scalar_type(), torch::kFloat32);
    EXPECT_TRUE(actual_source.tensor.device().is_cpu());
    EXPECT_TRUE(torch::equal(actual_source.tensor, expected_source.tensor));
  }

  ASSERT_EQ(round_trip.model_params.tensor_sources.size(),
            input.model_params.tensor_sources.size());
  for (size_t index = 0; index < input.model_params.tensor_sources.size();
       ++index) {
    const NamedTensor& actual_source =
        round_trip.model_params.tensor_sources.entries()[index];
    const NamedTensor& expected_source =
        input.model_params.tensor_sources.entries()[index];
    EXPECT_EQ(actual_source.name, expected_source.name);
    EXPECT_EQ(actual_source.tensor.scalar_type(), torch::kFloat32);
    EXPECT_TRUE(actual_source.tensor.device().is_cpu());
    EXPECT_TRUE(torch::equal(actual_source.tensor, expected_source.tensor));
  }

  const DiTModelParams prepared_input =
      round_trip.model_params.to(torch::Device(torch::kCPU));
  EXPECT_EQ(prepared_input.tensor_sources.entries()[0].tensor.scalar_type(),
            torch::kBFloat16);
  EXPECT_EQ(prepared_input.media_sources.entries()[0].tensor.scalar_type(),
            torch::kFloat32);
}

TEST(BatchTest, ForwardOutputProtoRoundTripPreservesJsonObjectErrors) {
  const torch::Tensor next_tokens =
      torch::tensor({{10, 11, -1}, {20, 21, 22}}, torch::kInt64);
  const std::vector<SpeculativeTokenStats> speculative_token_stats = {{2, 5},
                                                                      {5, 5}};
  const std::vector<JsonObjectOutputError> errors = {
      {"req-error#0", "missing prior sampled output row"}};
  ForwardOutput forward_output;
  forward_output.sample_output.next_tokens = next_tokens;
  forward_output.json_object_errors = errors;
  proto::LLMForwardResponse proto_output;
  ASSERT_TRUE(encode_llm_output(
      forward_output, speculative_token_stats, &proto_output));

  RawForwardOutput round_trip;
  ASSERT_TRUE(decode_llm_output(proto_output, round_trip));

  ASSERT_EQ(round_trip.outputs.size(), 2u);
  EXPECT_EQ(
      round_trip.outputs[0].speculative_token_stats.num_accepted_draft_tokens_,
      2);
  EXPECT_EQ(round_trip.outputs[0].speculative_token_stats.proposed_tokens, 5);
  EXPECT_EQ(
      round_trip.outputs[1].speculative_token_stats.num_accepted_draft_tokens_,
      5);
  EXPECT_EQ(round_trip.outputs[1].speculative_token_stats.proposed_tokens, 5);

  ASSERT_EQ(round_trip.json_object_errors.size(), 1u);
  EXPECT_EQ(round_trip.json_object_errors[0].sample_sequence_id, "req-error#0");
  EXPECT_EQ(round_trip.json_object_errors[0].message,
            "missing prior sampled output row");
}

TEST(BatchTest, ForwardOutputShmRoundTripPreservesJsonObjectErrors) {
  bool is_creator = false;
  const std::string shm_name =
      SharedMemoryTransport::create_unique_name("batch_test_forward_output",
                                                /*dp_group=*/0,
                                                ForwardType::RAW_OUTPUT,
                                                /*rank=*/0);
  SharedMemoryTransport writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_OUTPUT);
  bool is_reader_creator = false;
  SharedMemoryTransport reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_OUTPUT);
  const torch::Tensor next_tokens =
      torch::tensor({{30, 31, -1}, {40, 41, 42}}, torch::kInt64);
  const std::vector<SpeculativeTokenStats> speculative_token_stats = {{1, 3},
                                                                      {4, 4}};
  const std::vector<JsonObjectOutputError> errors = {
      {"req-error#0", "prior token violates json_object grammar"}};

  ForwardOutput forward_output;
  forward_output.sample_output.next_tokens = next_tokens;
  forward_output.json_object_errors = errors;
  ASSERT_TRUE(
      writer_manager.llm_output_write(forward_output, speculative_token_stats));

  RawForwardOutput round_trip;
  ASSERT_TRUE(reader_manager.llm_output_read(round_trip));

  ASSERT_EQ(round_trip.outputs.size(), 2u);
  EXPECT_EQ(
      round_trip.outputs[0].speculative_token_stats.num_accepted_draft_tokens_,
      1);
  EXPECT_EQ(round_trip.outputs[0].speculative_token_stats.proposed_tokens, 3);
  EXPECT_EQ(
      round_trip.outputs[1].speculative_token_stats.num_accepted_draft_tokens_,
      4);
  EXPECT_EQ(round_trip.outputs[1].speculative_token_stats.proposed_tokens, 4);

  ASSERT_EQ(round_trip.json_object_errors.size(), 1u);
  EXPECT_EQ(round_trip.json_object_errors[0].sample_sequence_id, "req-error#0");
  EXPECT_EQ(round_trip.json_object_errors[0].message,
            "prior token violates json_object grammar");
}

TEST(BatchTest, KVCacheEmptySupportsLinearOnlyAndFullOnlyLayouts) {
  auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  auto conv_cache = torch::zeros({2, 4, 3}, options);
  auto ssm_cache = torch::zeros({2, 1, 4, 4}, options);
  KVCache linear_only_cache(
      LinearAttentionKVCacheTensors{conv_cache, ssm_cache});
  EXPECT_FALSE(linear_only_cache.empty());

  auto key_cache = torch::zeros({2, 4, 1, 8}, options);
  auto value_cache = torch::zeros({2, 4, 1, 8}, options);
  KVCache full_only_cache(KVCacheTensors{key_cache, value_cache});
  EXPECT_FALSE(full_only_cache.empty());

  KVCache empty_cache;
  EXPECT_TRUE(empty_cache.empty());
}

TEST(BatchTest, SampleRequestKeepsThreadedForwardBuilderOffsetsStable) {
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  const size_t capacity = 32;

  std::vector<SampleSlot> sample_slots_seq1;
  SampleSlot seq1_slot0;
  seq1_slot0.request_id = "sample-req-1";
  seq1_slot0.sample_id = 0;
  seq1_slot0.token_position = 2;
  sample_slots_seq1.push_back(seq1_slot0);
  SampleSlot seq1_slot1;
  seq1_slot1.request_id = "sample-req-1";
  seq1_slot1.sample_id = 1;
  seq1_slot1.token_position = 4;
  sample_slots_seq1.push_back(seq1_slot1);

  SequenceParams seq1_params;
  seq1_params.seq_capacity = capacity;
  seq1_params.stopping_checker = &stopping_checker;
  seq1_params.sampling_param = &sampling_param;
  seq1_params.sample_slots = &sample_slots_seq1;
  seq1_params.skip_special_tokens = true;
  seq1_params.echo = false;
  seq1_params.logprobs = true;
  seq1_params.enable_schedule_overlap = false;

  std::vector<SampleSlot> sample_slots_seq2;
  SampleSlot seq2_slot0;
  seq2_slot0.request_id = "sample-req-2";
  seq2_slot0.sample_id = 0;
  seq2_slot0.token_position = 1;
  sample_slots_seq2.push_back(seq2_slot0);
  SampleSlot seq2_slot1;
  seq2_slot1.request_id = "sample-req-2";
  seq2_slot1.sample_id = 1;
  seq2_slot1.token_position = 3;
  sample_slots_seq2.push_back(seq2_slot1);

  SequenceParams seq2_params = seq1_params;
  seq2_params.sample_slots = &sample_slots_seq2;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder1("", 1, false, false);
  Sequence seq1(/*index=*/0,
                /*token_ids=*/{1, 21, 22, 23},
                input_embedding,
                mm_data,
                std::move(decoder1),
                seq1_params);
  seq1.add_blocks(BlockType::KV, manager.allocate(1));

  IncrementalDecoder decoder2("", 2, false, false);
  Sequence seq2(/*index=*/1,
                /*token_ids=*/{1, 31, 32},
                input_embedding,
                mm_data,
                std::move(decoder2),
                seq2_params);
  seq2.add_blocks(BlockType::KV, manager.allocate(1));

  std::vector<Sequence*> sequences = {&seq1, &seq2};
  std::vector<uint32_t> allowed_max_tokens = {
      std::numeric_limits<uint32_t>::max(),
      std::numeric_limits<uint32_t>::max()};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  ThreadPool thread_pool(2);
  ModelArgs args;
  const BatchInputData batch_input_data{sequences,
                                        allowed_max_tokens,
                                        input_embeddings_vec,
                                        mm_data_vec,
                                        1,
                                        BatchForwardType::PREFILL};
  ForwardInputBuilder builder(batch_input_data, &args, {}, &thread_pool);

  ForwardInput forward_input = builder.build_forward_input();

  const std::vector<int32_t> expected_logits_indices = {1, 3, 4, 6};
  EXPECT_TRUE(equal(forward_input.sampling_params.logits_indices(),
                    expected_logits_indices));
  ASSERT_EQ(forward_input.input_params.embedding.embedding_ids.size(),
            sequences.size());
  ASSERT_EQ(forward_input.input_params.embedding.linear_state_ids.size(),
            sequences.size());
  EXPECT_EQ(forward_input.input_params.embedding.embedding_ids,
            std::vector<int32_t>({-1, -1}));
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({-1, -1}));
}

TEST(BatchTest, ThreadedMropeIgnoresEmptyTailPartitions) {
  constexpr size_t kSequenceCount = 17;
  constexpr size_t kThreadCount = 16;
  constexpr size_t kTokensPerSequence = 3856;

  BlockManager::Options options;
  options.num_blocks(static_cast<uint32_t>(kSequenceCount + 1))
      .block_size(static_cast<uint32_t>(kTokensPerSequence + 8));
  BlockManagerImpl manager(options);

  std::vector<std::unique_ptr<Sequence>> sequence_storage;
  sequence_storage.reserve(kSequenceCount);
  std::vector<Sequence*> sequences;
  sequences.reserve(kSequenceCount);
  for (size_t sequence_idx = 0; sequence_idx < kSequenceCount; ++sequence_idx) {
    auto sequence = std::unique_ptr<Sequence>(
        new Sequence(make_basic_sequence(std::vector<int32_t>(
            kTokensPerSequence, static_cast<int32_t>(sequence_idx)))));
    sequence->set_mrope_positions(torch::zeros(
        {3, static_cast<int64_t>(kTokensPerSequence)}, torch::kInt));
    sequence->add_blocks(/*type=*/BlockType::KV,
                         manager.allocate(/*num_blocks=*/1));
    sequences.emplace_back(sequence.get());
    sequence_storage.push_back(std::move(sequence));
  }

  const std::vector<uint32_t> allowed_max_tokens(kSequenceCount,
                                                 kTokensPerSequence);
  const std::vector<torch::Tensor> input_embeddings;
  const std::vector<MMData> mm_data;
  ModelArgs args;
  args.rope_scaling_rope_type("mrope");
  ThreadPool thread_pool(kThreadCount);
  const BatchInputData batch_input_data{sequences,
                                        allowed_max_tokens,
                                        input_embeddings,
                                        mm_data,
                                        1,
                                        BatchForwardType::PREFILL};
  ForwardInputBuilder builder(batch_input_data, &args, {}, &thread_pool);

  ForwardInput forward_input;
  ASSERT_NO_THROW({ forward_input = builder.build_forward_input(); });
  EXPECT_EQ(forward_input.input_params.meta.num_sequences,
            static_cast<int32_t>(kSequenceCount));
  ASSERT_EQ(forward_input.positions.dim(), 2);
  EXPECT_EQ(forward_input.positions.size(0), 3);
  EXPECT_EQ(forward_input.positions.size(1),
            static_cast<int64_t>(kSequenceCount * kTokensPerSequence));
}

TEST(BatchTest, DecodeEmbeddingAndLinearStateIdsAreIndependentSlots) {
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(20);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(1));
  seq.kv_state().incr_kv_cache_tokens_num(/*size=*/3);
  seq.append_token(Token(/*id=*/4));

  // EMBEDDING and LINEAR are now fully decoupled slots: the embedding-row id
  // (embedding_ids) and the recurrent-state id (linear_state_ids) come from
  // separate blocks and no longer share a value.
  auto embedding_block = manager.allocate(1);
  ASSERT_EQ(embedding_block.size(), 1u);
  const int32_t expected_embedding_id = embedding_block[0].id();
  seq.add_blocks(BlockType::EMBEDDING, embedding_block);

  auto linear_block = manager.allocate(1);
  ASSERT_EQ(linear_block.size(), 1u);
  const int32_t expected_linear_id = linear_block[0].id();
  seq.add_blocks(BlockType::LINEAR, linear_block);
  ASSERT_NE(expected_embedding_id, expected_linear_id);

  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> allowed_max_tokens = {1};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  ModelArgs args;
  args.layer_types({"linear_attention"});
  const BatchInputData batch_input_data{sequences,
                                        allowed_max_tokens,
                                        input_embeddings_vec,
                                        mm_data_vec,
                                        1,
                                        BatchForwardType::DECODE};
  ForwardInputBuilder builder(batch_input_data, &args);

  ForwardInput forward_input = builder.build_forward_input();

  ASSERT_EQ(forward_input.input_params.embedding.embedding_ids.size(), 1u);
  ASSERT_EQ(forward_input.input_params.embedding.linear_state_ids.size(), 1u);
  EXPECT_EQ(forward_input.input_params.embedding.embedding_ids[0],
            expected_embedding_id);
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_ids[0],
            expected_linear_id);
}

TEST(BatchTest, SharedArenaPublishesLinearGroupSlotsForReadAndWriteStates) {
  BlockManager::Options options;
  options.num_blocks(16)
      .block_size(4)
      .enable_linear_state(true)
      .linear_state_num_slots(16)
      .enable_shared_kv_cache(true)
      .shared_linear_state_slots(2)
      .enable_prefix_cache(false);
  CompositeBlockManager manager(build_composite_partitions(options), options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(20);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(
      /*type=*/BlockType::KV,
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/1));
  seq.kv_state().incr_kv_cache_tokens_num(/*size=*/3);
  seq.append_token(Token(/*id=*/4));
  // Slot 1 holds the KV block. The read state takes slots {2, 3} and the
  // write state takes slots {4, 5}.
  std::vector<Block> linear =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/2);
  ASSERT_EQ(linear.size(), 2u);
  seq.add_blocks(BlockType::LINEAR, linear);

  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> allowed_max_tokens = {1};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  ModelArgs args;
  args.layer_types({"linear_attention", "full_attention"});
  const BatchInputData batch_input_data{sequences,
                                        allowed_max_tokens,
                                        input_embeddings_vec,
                                        mm_data_vec,
                                        1,
                                        BatchForwardType::DECODE};
  ForwardInputBuilder builder(batch_input_data, &args);
  ForwardInput forward_input = builder.build_forward_input();

  const auto& embedding = forward_input.input_params.embedding;
  EXPECT_EQ(embedding.linear_state_ids, std::vector<int32_t>({4}));
  EXPECT_EQ(embedding.linear_state_read_ids, std::vector<int32_t>({2}));
  EXPECT_EQ(embedding.linear_state_slot_rows,
            std::vector<int32_t>({4, 4, 5, 2, 2, 3}));
}

TEST(BatchTest, ThreadedSharedSlabBuilderKeepsFullLeaseRowsAligned) {
  constexpr uint32_t kQueryTokens = 32768;
  ScopedPrefillChunkStride chunk_stride(kQueryTokens);
  StaticKVLayoutSpec spec;
  spec.num_slots = 64;
  spec.num_slabs = 16;
  spec.full_row_bytes = 16;
  spec.conv_row_bytes = 8;
  spec.ssm_row_bytes = 32;
  spec.checkpoint_stride = 2;
  spec.full_layer_ids = {0, 3};
  spec.linear_layer_ids = {1, 2};
  BlockManager::Options options;
  options.num_blocks(64)
      .block_size(kQueryTokens)
      .enable_linear_state(true)
      .linear_state_chunk_stride(kQueryTokens)
      .linear_state_num_slots(64)
      .enable_shared_kv_cache(true)
      .shared_layout(std::make_shared<StaticKVLayout>(spec))
      .enable_prefix_cache(false);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  // Releasing a warmup allocation advances only this logical ID's lease.
  auto warmup =
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(warmup.size(), 1u);
  warmup.clear();
  Sequence first = make_basic_sequence(std::vector<int32_t>(kQueryTokens, 1));
  Sequence second =
      make_basic_sequence(std::vector<int32_t>(2 * kQueryTokens, 2));
  first.add_blocks(
      /*type=*/BlockType::KV,
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/1));
  second.add_blocks(
      /*type=*/BlockType::KV,
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/2));
  first.add_blocks(
      /*type=*/BlockType::LINEAR,
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/2));
  second.add_blocks(
      /*type=*/BlockType::LINEAR,
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1));
  const int32_t read_id = first.kv_state().blocks(BlockType::LINEAR)[0].id();
  const int32_t write_id = first.kv_state().blocks(BlockType::LINEAR)[1].id();
  ASSERT_NE(read_id, write_id);
  second.kv_state().set_kv_cache_tokens_num(kQueryTokens);
  Batch batch({&first, &second});
  ThreadPool thread_pool(/*num_threads=*/2);
  ModelArgs args;
  args.layer_types({"full_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"});
  SharedKVMappingTracker mapping_tracker;
  const ForwardInput input =
      batch.prepare_forward_input(args, &thread_pool, {}, &mapping_tracker);
  const auto& embedding = input.input_params.embedding;
  ASSERT_EQ(embedding.full_block_slot_rows.size(), 9u);
  EXPECT_EQ(embedding.full_block_lease_epochs,
            (std::vector<uint64_t>{2, 1, 1}));
  EXPECT_EQ(embedding.full_block_slot_rows[0],
            first.kv_state().blocks(BlockType::KV)[0].id());
  EXPECT_EQ(embedding.full_block_slot_rows[3],
            second.kv_state().blocks(BlockType::KV)[0].id());
  EXPECT_EQ(embedding.full_block_slot_rows[6],
            second.kv_state().blocks(BlockType::KV)[1].id());
  EXPECT_EQ(embedding.linear_state_read_ids[0], read_id);
  EXPECT_EQ(embedding.linear_state_ids[0], write_id);
  ASSERT_EQ(embedding.linear_state_slot_rows.size(), 15u);
  const std::unordered_set<int32_t> published_linear_ids = {
      embedding.linear_state_slot_rows[0],
      embedding.linear_state_slot_rows[5],
      embedding.linear_state_slot_rows[10]};
  EXPECT_EQ(published_linear_ids,
            (std::unordered_set<int32_t>{
                read_id,
                write_id,
                second.kv_state().blocks(BlockType::LINEAR)[0].id()}));

  mapping_tracker.acknowledge();
  mapping_tracker.begin();
  first.kv_state().set_kv_cache_tokens_num(0);
  second.kv_state().set_kv_cache_tokens_num(kQueryTokens);
  const ForwardInput unchanged =
      batch.prepare_forward_input(args, &thread_pool, {}, &mapping_tracker);
  EXPECT_TRUE(unchanged.input_params.embedding.full_block_slot_rows.empty());
  EXPECT_TRUE(unchanged.input_params.embedding.full_block_lease_epochs.empty());
  EXPECT_TRUE(unchanged.input_params.embedding.linear_state_slot_rows.empty());
  mapping_tracker.acknowledge();

  // Replacing only the write state preserves the published read mapping and
  // republishes its recycled logical ID even when the context is unchanged.
  first.kv_state().mutable_blocks(BlockType::LINEAR)->pop_back();
  auto replacement =
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1);
  ASSERT_EQ(replacement.size(), 1u);
  ASSERT_EQ(replacement[0].id(), write_id);
  first.add_blocks(BlockType::LINEAR, replacement);
  mapping_tracker.begin();
  first.kv_state().set_kv_cache_tokens_num(0);
  second.kv_state().set_kv_cache_tokens_num(kQueryTokens);
  const ForwardInput reused_write =
      batch.prepare_forward_input(args, &thread_pool, {}, &mapping_tracker);
  const auto& reused_embedding = reused_write.input_params.embedding;
  EXPECT_TRUE(reused_embedding.full_block_slot_rows.empty());
  EXPECT_TRUE(reused_embedding.full_block_lease_epochs.empty());
  EXPECT_EQ(reused_embedding.linear_state_read_ids[0], read_id);
  EXPECT_EQ(reused_embedding.linear_state_ids[0], write_id);
  ASSERT_EQ(reused_embedding.linear_state_slot_rows.size(), 5u);
  EXPECT_EQ(reused_embedding.linear_state_slot_rows[0], write_id);
}

TEST(BatchTest, SequenceOwnsReadAndWriteSlotsWithoutBatchAliases) {
  ScopedPrefillChunkStride chunk_stride(4);
  BlockManager::Options options;
  options.num_blocks(6).block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 9});
  sequence.add_blocks(BlockType::KV, manager.allocate(3));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  std::vector<Block> source = manager.allocate(1);
  ASSERT_EQ(source.size(), 1u);
  const int32_t source_id = source.front().id();
  mount_linear_source_for_test(sequence, std::move(source.front()), manager);
  const int32_t output_id = sequence.get_linear_state_slot_id();
  std::optional<Batch> batch;
  batch.emplace();
  batch->add(&sequence, 4);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  ForwardInput input = batch->prepare_forward_input(args);
  ASSERT_EQ(input.input_params.embedding.linear_state_read_ids.size(), 1u);
  EXPECT_FALSE(
      (input.input_params.attention.host.kv_cache_tokens_nums.front() == 0 &&
       input.input_params.embedding.linear_state_read_ids.front() ==
           input.input_params.embedding.linear_state_ids.front()));
  EXPECT_NE(input.input_params.embedding.linear_state_read_ids.front(),
            input.input_params.embedding.linear_state_ids.front());
  EXPECT_EQ(input.input_params.embedding.linear_state_read_ids.front(),
            source_id);
  EXPECT_EQ(input.input_params.embedding.linear_state_ids.front(), output_id);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR)[0].id(), source_id);
  EXPECT_TRUE(manager.allocate(1).empty());
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().ref_count(),
            1u);
  release_linear_source_for_test(sequence);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            1u);
  sequence.kv_state().mutable_blocks(BlockType::LINEAR)->clear();
  std::optional<Batch> moved_batch(std::move(*batch));
  batch.reset();
  moved_batch.reset();
  std::vector<Block> reclaimed = manager.allocate(2);
  ASSERT_EQ(reclaimed.size(), 2u);
  std::vector<int32_t> reclaimed_ids = {reclaimed[0].id(), reclaimed[1].id()};
  std::sort(reclaimed_ids.begin(), reclaimed_ids.end());
  std::vector<int32_t> expected_ids = {source_id, output_id};
  std::sort(expected_ids.begin(), expected_ids.end());
  EXPECT_EQ(reclaimed_ids, expected_ids);
}

TEST(BatchTest, MixedBatchPreservesPrefillReadIds) {
  ScopedPrefillChunkStride chunk_stride(/*chunk_stride=*/4);

  BlockManager::Options options;
  options.num_blocks(/*num_blocks=*/10).block_size(/*block_size=*/4);
  BlockManagerImpl manager(options);

  Sequence prefill = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8});
  prefill.add_blocks(BlockType::KV, manager.allocate(2));
  prefill.add_blocks(BlockType::LINEAR, manager.allocate(1));
  prefill.kv_state().incr_kv_cache_tokens_num(/*size=*/4);
  std::vector<Block> prefill_restore_sources = manager.allocate(1);
  ASSERT_EQ(prefill_restore_sources.size(), 1u);
  const int32_t prefill_source_id = prefill_restore_sources[0].id();
  mount_linear_source_for_test(
      prefill, std::move(prefill_restore_sources[0]), manager);

  Sequence decode = make_basic_sequence({9, 10, 11, 12, 13, 14, 15, 16});
  decode.add_blocks(BlockType::KV, manager.allocate(3));
  decode.add_blocks(BlockType::LINEAR, manager.allocate(1));
  decode.kv_state().incr_kv_cache_tokens_num(/*size=*/8);
  decode.append_token(Token(/*id=*/17));

  Batch batch;
  batch.add(&prefill, /*allowed_max_token=*/4);
  batch.add(&decode, /*allowed_max_token=*/1);
  ModelArgs args;
  args.model_type("glm5_next");
  args.layer_types({"linear_attention"});
  auto forward_input = batch.prepare_forward_input(args, nullptr);

  ASSERT_EQ(forward_input.input_params.embedding.linear_state_read_ids.size(),
            2u);
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_read_ids[0],
            prefill_source_id);
  EXPECT_NE(forward_input.input_params.embedding.linear_state_read_ids[0],
            forward_input.input_params.embedding.linear_state_ids[0]);
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_read_ids[1],
            forward_input.input_params.embedding.linear_state_ids[1]);
}

TEST(BatchTest, ColdPrefillResetsButShortPromptDecodeDoesNotReset) {
  ScopedPrefillChunkStride chunk_stride(4);
  BlockManager::Options options;
  options.num_blocks(3).block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.add_blocks(BlockType::LINEAR, manager.allocate(1));
  const int32_t output_id = sequence.get_linear_state_slot_id();
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  Batch prefill;
  prefill.add(&sequence, 3);
  ForwardInput prefill_input = prefill.prepare_forward_input(args, nullptr);
  ASSERT_EQ(prefill_input.input_params.embedding.linear_state_read_ids.size(),
            1u);
  EXPECT_TRUE(
      (prefill_input.input_params.attention.host.kv_cache_tokens_nums.front() ==
           0 &&
       prefill_input.input_params.embedding.linear_state_read_ids.front() ==
           prefill_input.input_params.embedding.linear_state_ids.front()));

  EXPECT_EQ(prefill_input.input_params.embedding.linear_state_read_ids.front(),
            prefill_input.input_params.embedding.linear_state_ids.front());
  sequence.append_token(Token(/*id=*/4));
  Batch decode;
  decode.add(&sequence, 1);
  ForwardInput decode_input = decode.prepare_forward_input(args, nullptr);
  ASSERT_EQ(decode_input.input_params.embedding.linear_state_read_ids.size(),
            1u);
  EXPECT_FALSE(
      (decode_input.input_params.attention.host.kv_cache_tokens_nums.front() ==
           0 &&
       decode_input.input_params.embedding.linear_state_read_ids.front() ==
           decode_input.input_params.embedding.linear_state_ids.front()));

  EXPECT_EQ(decode_input.input_params.embedding.linear_state_read_ids.front(),
            decode_input.input_params.embedding.linear_state_ids.front());
  EXPECT_EQ(decode_input.input_params.embedding.linear_state_ids.front(),
            output_id);
}

TEST(BatchTest, ThreadedPrefillPreservesChunkSlicesAndFinalSamplingOffset) {
  constexpr uint32_t kQueryTokens = 32768;
  constexpr uint32_t kSequenceTokens = 32773;
  constexpr uint32_t kBlockSize = 128;
  constexpr uint32_t kBlocksPerSequence = 257;

  std::vector<int32_t> expected_tokens(2 * kQueryTokens);
  std::iota(expected_tokens.begin(),
            expected_tokens.begin() + kQueryTokens,
            /*value=*/103);
  std::iota(expected_tokens.begin() + kQueryTokens,
            expected_tokens.end(),
            /*value=*/100005);
  std::vector<int32_t> expected_positions(2 * kQueryTokens);
  std::iota(expected_positions.begin(),
            expected_positions.begin() + kQueryTokens,
            /*value=*/3);
  std::iota(expected_positions.begin() + kQueryTokens,
            expected_positions.end(),
            /*value=*/5);
  // Block 0 is padding; the sequences own blocks 1..257 and 258..514.
  std::vector<int32_t> expected_slots(2 * kQueryTokens);
  std::iota(expected_slots.begin(),
            expected_slots.begin() + kQueryTokens,
            /*value=*/131);
  std::iota(expected_slots.begin() + kQueryTokens,
            expected_slots.end(),
            /*value=*/33029);
  std::vector<int32_t> expected_block_ids(2 * kBlocksPerSequence);
  std::iota(expected_block_ids.begin(), expected_block_ids.end(), /*value=*/1);

  auto verify = [&](ThreadPool* thread_pool) {
    SCOPED_TRACE(thread_pool ? "threaded" : "serial");
    BlockManager::Options options;
    options.num_blocks(/*num_blocks=*/515)
        .block_size(kBlockSize)
        .enable_prefix_cache(/*enable_prefix_cache=*/false);
    BlockManagerImpl manager(options);

    RequestSamplingParam sampling_param;
    StoppingChecker stopping_checker;
    stopping_checker.set_max_generated_tokens(/*tokens=*/1);
    SequenceParams seq_params;
    seq_params.seq_capacity = kSequenceTokens + 1;
    seq_params.stopping_checker = &stopping_checker;
    seq_params.sampling_param = &sampling_param;
    seq_params.request_id = "chunked";

    std::vector<int32_t> first_tokens(kSequenceTokens);
    std::iota(first_tokens.begin(), first_tokens.end(), /*value=*/100);
    IncrementalDecoder first_decoder(/*prompt=*/"",
                                     kSequenceTokens,
                                     /*echo=*/false,
                                     /*skip_special_tokens=*/false);
    Sequence first_sequence(/*index=*/0,
                            first_tokens,
                            /*input_embedding=*/torch::Tensor(),
                            /*mm_data=*/MMData(),
                            std::move(first_decoder),
                            seq_params);
    first_sequence.add_blocks(BlockType::KV,
                              manager.allocate(kBlocksPerSequence));
    first_sequence.kv_state().incr_kv_cache_tokens_num(/*size=*/3);

    seq_params.request_id = "finished";
    std::vector<int32_t> second_tokens(kSequenceTokens);
    std::iota(second_tokens.begin(), second_tokens.end(), /*value=*/100000);
    IncrementalDecoder second_decoder(/*prompt=*/"",
                                      kSequenceTokens,
                                      /*echo=*/false,
                                      /*skip_special_tokens=*/false);
    Sequence second_sequence(/*index=*/1,
                             second_tokens,
                             /*input_embedding=*/torch::Tensor(),
                             /*mm_data=*/MMData(),
                             std::move(second_decoder),
                             seq_params);
    second_sequence.add_blocks(BlockType::KV,
                               manager.allocate(kBlocksPerSequence));
    second_sequence.kv_state().incr_kv_cache_tokens_num(/*size=*/5);

    // 2 * 32768 scheduled tokens meet the multithread threshold. The first
    // sequence has two remaining prompt tokens; only the second may sample.
    Batch batch;
    batch.add(&first_sequence, kQueryTokens);
    batch.add(&second_sequence, kQueryTokens);
    ForwardInput forward_input = batch.prepare_forward_input(
        ModelArgs(),
        thread_pool,
        {.build_execution_batch = true, .build_eplb_decode_token_mask = true});
    EXPECT_TRUE(torch::equal(forward_input.token_ids,
                             make_cpu_tensor(expected_tokens)));
    EXPECT_TRUE(torch::equal(forward_input.positions,
                             make_cpu_tensor(expected_positions)));

    const auto& input_params = forward_input.input_params;
    EXPECT_TRUE(input_params.meta.batch_forward_type.is_chunked_prefill());
    EXPECT_EQ(input_params.meta.num_sequences, 2);
    EXPECT_EQ(input_params.meta.kv_max_seq_len, 32773);
    EXPECT_TRUE(torch::equal(input_params.expert.eplb_decode_token_mask,
                             torch::zeros({65536}, torch::kBool)));
    const auto& is_prefilling = input_params.meta.is_prefilling_;
    ASSERT_TRUE(is_prefilling);
    EXPECT_EQ(*is_prefilling, (std::vector<uint8_t>{1, 1}));
    EXPECT_EQ(first_sequence.kv_state().kv_cache_tokens_num(), 32771u);
    EXPECT_EQ(second_sequence.kv_state().kv_cache_tokens_num(), 32773u);
    EXPECT_TRUE(torch::equal(input_params.attention.device.new_cache_slots,
                             make_cpu_tensor(expected_slots)));
    ASSERT_EQ(input_params.attention.device.block_tables.dim(), 2);
    EXPECT_EQ(input_params.attention.device.block_tables.size(0), 2);
    EXPECT_EQ(input_params.attention.device.block_tables.size(1), 257);
    EXPECT_TRUE(
        torch::equal(input_params.attention.device.block_tables.flatten(),
                     make_cpu_tensor(expected_block_ids)));

    const std::vector<int32_t> expected_q_cu_seq_lens = {0, 32768, 65536};
    const std::vector<int32_t> expected_kv_seq_lens = {32771, 32773};
    EXPECT_EQ(input_params.attention.host.kv_seq_lens, expected_kv_seq_lens);
    EXPECT_TRUE(torch::equal(input_params.attention.device.q_cu_seq_lens,
                             make_cpu_tensor(expected_q_cu_seq_lens)));
    EXPECT_TRUE(torch::equal(input_params.attention.device.kv_seq_lens,
                             make_cpu_tensor(expected_kv_seq_lens)));
    EXPECT_EQ(input_params.attention.host.q_cu_seq_lens,
              expected_q_cu_seq_lens);
    EXPECT_EQ(input_params.attention.host.kv_cache_tokens_nums,
              std::vector<int32_t>({3, 5}));
    EXPECT_TRUE(torch::equal(input_params.attention.device.kv_cache_tokens_nums,
                             make_cpu_tensor(std::vector<int32_t>({3, 5}))));
    EXPECT_EQ(input_params.embedding.embedding_ids, std::vector<int32_t>({-1}));
    EXPECT_EQ(input_params.embedding.request_ids,
              std::vector<std::string>({"finished"}));
    EXPECT_EQ(input_params.embedding.linear_state_ids,
              std::vector<int32_t>({-1, -1}));
    EXPECT_EQ(input_params.embedding.extra_token_ids,
              std::vector<int32_t>({32871, -1}));
    EXPECT_TRUE(torch::equal(forward_input.sampling_params.logits_indices(),
                             make_cpu_tensor(std::vector<int32_t>({65535}))));
  };

  verify(/*thread_pool=*/nullptr);
  ThreadPool thread_pool(/*num_threads=*/2);
  verify(&thread_pool);
}

TEST(BatchTest, DecodeKeepsSingleTailWithoutRestore) {
  ScopedPrefillChunkStride chunk_stride(4);
  BlockManager::Options options;
  options.num_blocks(5).block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8});
  sequence.add_blocks(BlockType::KV, manager.allocate(3));
  sequence.add_blocks(BlockType::LINEAR, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(8);
  sequence.append_token(Token(/*id=*/9));
  Batch batch;
  batch.add(&sequence, 1);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  ForwardInput input = batch.prepare_forward_input(args, nullptr);
  ASSERT_EQ(input.input_params.embedding.linear_state_read_ids.size(), 1u);
  EXPECT_FALSE(
      (input.input_params.attention.host.kv_cache_tokens_nums.front() == 0 &&
       input.input_params.embedding.linear_state_read_ids.front() ==
           input.input_params.embedding.linear_state_ids.front()));

  EXPECT_EQ(input.input_params.embedding.linear_state_read_ids.front(),
            input.input_params.embedding.linear_state_ids.front());
  EXPECT_EQ(input.input_params.embedding.linear_state_ids.front(),
            sequence.get_linear_state_slot_id());
}

TEST(BatchTest, DecodeDestinationIsOwnedOnlyBySequence) {
  ScopedPrefillChunkStride chunk_stride(4);
  BlockManager::Options options;
  options.num_blocks(3).block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.add_blocks(BlockType::LINEAR, manager.allocate(1));
  const int32_t output_id = sequence.get_linear_state_slot_id();
  sequence.kv_state().set_kv_cache_tokens_num(3);
  sequence.append_token(Token(/*id=*/4));
  std::optional<Batch> batch;
  batch.emplace();
  batch->add(&sequence, 1);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  ForwardInput input = batch->prepare_forward_input(args, nullptr);
  ASSERT_EQ(input.input_params.embedding.linear_state_read_ids.size(), 1u);
  EXPECT_EQ(input.input_params.embedding.linear_state_ids.front(), output_id);
  EXPECT_TRUE(manager.allocate(1).empty());
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            1u);
  sequence.kv_state().mutable_blocks(BlockType::LINEAR)->clear();
  batch.reset();
  std::vector<Block> reclaimed = manager.allocate(1);
  ASSERT_EQ(reclaimed.size(), 1u);
  EXPECT_EQ(reclaimed.front().id(), output_id);
  EXPECT_EQ(reclaimed.front().ref_count(), 1u);
}

TEST(BatchTest, OverlapRawAcceptanceKeepsSingleLinearSlot) {
  ScopedPrefillChunkStride chunk_stride(2048);
  ScopedScheduleOverlap overlap(true);
  BlockManager::Options options;
  options.num_blocks(2048)
      .block_size(2)
      .enable_linear_state(true)
      .linear_state_chunk_stride(2048)
      .linear_state_num_slots(2)
      .num_speculative_tokens(3)
      .enable_prefix_cache(false);
  CompositeBlockManager manager(build_composite_partitions(options), options);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(32);
  Sequence sequence = make_overlap_sequence(
      std::vector<int32_t>(2046, 7), 4096, &sampling, &stopping);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 2046));
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  RawForwardOutput fake;
  fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
  RawForwardOutput first_token;
  first_token.outputs.emplace_back(make_raw_sample_output(8, std::nullopt));
  Batch prefill;
  prefill.add(&sequence, 2046);
  prefill.prepare_forward_input(args, nullptr);
  prefill.process_sample_output(fake, BatchOutputAction::RESERVE_PENDING);
  prefill.process_sample_output(first_token, BatchOutputAction::COMMIT_PENDING);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  Batch first;
  first.add(&sequence, 1);
  first.prepare_forward_input(args, nullptr);
  const int32_t first_output_id = sequence.get_linear_state_slot_id();
  first.process_sample_output(fake, BatchOutputAction::RESERVE_PENDING);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  Batch second;
  second.add(&sequence, 1);
  ForwardInput second_input = second.prepare_forward_input(args, nullptr);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(second_input.input_params.embedding.linear_state_read_ids.front(),
            first_output_id);
  second.process_sample_output(fake, BatchOutputAction::RESERVE_PENDING);
  RawForwardOutput accepted;
  RawSampleOutput accepted_row;
  accepted_row.tokens.reserve(4);
  for (int32_t token_id = 9; token_id < 13; ++token_id) {
    RawSampleOutput token = make_raw_sample_output(token_id, std::nullopt);
    accepted_row.tokens.emplace_back(std::move(token.tokens.front()));
  }
  accepted.outputs.emplace_back(std::move(accepted_row));
  first.process_sample_output(accepted, BatchOutputAction::COMMIT_PENDING);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 2051u);
  const int32_t source_id = sequence.get_linear_state_slot_id();
  EXPECT_EQ(source_id, first_output_id);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  Batch third;
  third.add(&sequence, 1);
  ForwardInput third_input = third.prepare_forward_input(args, nullptr);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(third_input.input_params.embedding.linear_state_read_ids.front(),
            source_id);
  EXPECT_EQ(third_input.input_params.embedding.linear_state_ids.front(),
            source_id);
  third.process_sample_output(fake, BatchOutputAction::RESERVE_PENDING);
  accepted.outputs.front().tokens.resize(2);
  second.process_sample_output(accepted, BatchOutputAction::COMMIT_PENDING);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(sequence.get_linear_state_slot_id(), source_id);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            source_id);
  manager.deallocate_for_sequence(&sequence);
}

TEST(BatchTest, IntermediatePrefillAdvancesCacheProgress) {
  for (const bool overlap : {false, true}) {
    for (const bool tensor_output : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "overlap=" << overlap << ", tensor=" << tensor_output);
      BlockManager::Options options;
      options.num_blocks(4).block_size(16);
      BlockManagerImpl manager(options);
      RequestSamplingParam sampling;
      StoppingChecker stopping;
      Sequence sequence =
          overlap ? make_overlap_sequence(
                        std::vector<int32_t>(12, 7), 32, &sampling, &stopping)
                  : make_basic_sequence(std::vector<int32_t>(12, 7));
      sequence.add_blocks(BlockType::KV, manager.allocate(1));
      RawForwardOutput raw_output;
      SampleOutput sample_output;
      sample_output.next_tokens = torch::empty({0}, torch::kInt64);
      const auto complete = [&](Batch& batch, bool replace_fake_token) {
        const BatchOutputAction action =
            replace_fake_token ? BatchOutputAction::COMMIT_PENDING
                               : (overlap ? BatchOutputAction::RESERVE_PENDING
                                          : BatchOutputAction::IMMEDIATE);
        if (tensor_output) {
          batch.process_sample_output(sample_output, action);
        } else {
          batch.process_sample_output(raw_output, action);
        }
      };
      Batch first;
      first.add(&sequence, 4);
      first.prepare_forward_input(ModelArgs(), nullptr);
      EXPECT_EQ(sequence.kv_cache_tokens_num(), 4u);
      complete(first, false);
      Batch second;
      second.add(&sequence, 4);
      second.prepare_forward_input(ModelArgs(), nullptr);
      EXPECT_EQ(sequence.kv_cache_tokens_num(), 8u);
      complete(second, false);
      if (overlap) {
        complete(first, true);
        complete(second, true);
      }
      EXPECT_EQ(sequence.kv_cache_tokens_num(), 8u);
    }
  }
}

TEST(BatchTest, OverlapDecodeReusesPrefillTailBeforeAndAfterResults) {
  ScopedPrefillChunkStride chunk_stride(2048);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(32);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  RawForwardOutput fake;
  fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
  RawForwardOutput real;
  real.outputs.emplace_back(make_raw_sample_output(8, std::nullopt));
  RawForwardOutput empty;
  for (const bool prefix_cache : {false, true}) {
    for (const size_t intermediate_chunks : {0u, 2u}) {
      SCOPED_TRACE(::testing::Message()
                   << "prefix_cache=" << prefix_cache
                   << ", intermediate_chunks=" << intermediate_chunks);
      BlockManager::Options options;
      options.num_blocks(4096)
          .block_size(2)
          .enable_linear_state(true)
          .linear_state_chunk_stride(2048)
          .linear_state_num_slots(8)
          .num_speculative_tokens(3)
          .enable_prefix_cache(prefix_cache);
      CompositeBlockManager manager(build_composite_partitions(options),
                                    options);
      const size_t prompt_tokens = intermediate_chunks * 2048 + 2046;
      Sequence sequence = make_overlap_sequence(
          std::vector<int32_t>(prompt_tokens, 7), 8192, &sampling, &stopping);
      std::vector<Batch> prefills;
      prefills.reserve(intermediate_chunks + 1);
      for (size_t chunk_index = 0; chunk_index <= intermediate_chunks;
           ++chunk_index) {
        const uint32_t query_tokens =
            chunk_index < intermediate_chunks ? 2048 : 2046;
        ASSERT_TRUE(manager.allocate_sequence(
            &sequence, sequence.kv_cache_tokens_num() + query_tokens));
        Batch& prefill = prefills.emplace_back();
        prefill.add(&sequence, query_tokens);
        prefill.prepare_forward_input(args, nullptr);
        prefill.process_sample_output(
            chunk_index < intermediate_chunks ? empty : fake,
            BatchOutputAction::RESERVE_PENDING);
        if (chunk_index > 0) {
          prefills[chunk_index - 1].process_sample_output(
              empty, BatchOutputAction::COMMIT_PENDING);
        }
      }
      EXPECT_EQ(sequence.kv_cache_tokens_num(), prompt_tokens);
      const int32_t source_id = sequence.get_linear_state_slot_id();

      ASSERT_TRUE(
          manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
      ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
      EXPECT_EQ(sequence.get_linear_state_slot_id(), source_id);
      Batch first_decode;
      first_decode.add(&sequence, 1);
      first_decode.prepare_forward_input(args, nullptr);
      first_decode.process_sample_output(fake,
                                         BatchOutputAction::RESERVE_PENDING);
      EXPECT_EQ(sequence.kv_cache_tokens_num(), prompt_tokens + 1);
      prefills.back().process_sample_output(real,
                                            BatchOutputAction::COMMIT_PENDING);
      EXPECT_EQ(sequence.kv_cache_tokens_num(), prompt_tokens + 1);

      ASSERT_TRUE(
          manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
      ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
      EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
                source_id);
      EXPECT_EQ(sequence.get_linear_state_slot_id(), source_id);
      manager.deallocate_for_sequence(&sequence);
    }
  }
}

TEST(BatchTest, CancelledOverlapOutputDoesNotUpdateReleasedSequence) {
  ScopedPrefillChunkStride chunk_stride(4);
  for (const bool linear_state : {false, true}) {
    for (const bool tensor_output : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "linear_state=" << linear_state
                                        << ", tensor_output=" << tensor_output);
      KVCacheManager::Options options;
      options.num_blocks(16)
          .block_size(2)
          .enable_prefix_cache(false)
          .enable_linear_state(linear_state)
          .linear_state_chunk_stride(4)
          .linear_state_num_slots(5);
      KVCacheManager pool(options, 1);
      RequestSamplingParam sampling;
      StoppingChecker stopping;
      stopping.set_max_generated_tokens(16);
      auto stats = std::make_shared<SpeculativeTokenStats>();
      SequenceParams params;
      params.seq_capacity = 32;
      params.stopping_checker = &stopping;
      params.sampling_param = &sampling;
      params.speculative_token_stats = stats;
      params.enable_schedule_overlap = true;
      IncrementalDecoder decoder("", 4, false, false);
      Sequence cancelled(
          0, {1, 2, 3, 4}, torch::Tensor(), MMData(), decoder, params);
      Sequence running(
          1, {1, 2, 3, 4}, torch::Tensor(), MMData(), decoder, params);
      ASSERT_TRUE(pool.allocate(&cancelled, 4));
      ASSERT_TRUE(pool.allocate(&running, 4));
      std::vector<Batch> batches(1);
      Batch& batch = batches.front();
      batch.add(&cancelled, 4);
      batch.add(&running, 4);
      ModelArgs args;
      if (linear_state) {
        args.model_type("qwen3_5").layer_types({"linear_attention"});
      }
      batch.prepare_forward_input(args, nullptr);
      RawForwardOutput fake;
      fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
      fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
      batch.process_sample_output(fake, BatchOutputAction::RESERVE_PENDING);
      const std::vector<int32_t> cancelled_tokens(cancelled.tokens());
      const size_t free_blocks_before_release = pool.num_free_blocks().front();
      cancelled.set_cancel();
      pool.deallocate_without_cache(&cancelled);
      EXPECT_GT(pool.num_free_blocks().front(), free_blocks_before_release);
      EXPECT_FALSE(cancelled.has_any_blocks());
      EXPECT_EQ(cancelled.get_linear_state_slot_id(), -1);
      if (tensor_output) {
        SampleOutput output;
        output.next_tokens = torch::tensor({{101}, {202}}, torch::kInt64);
        output.embeddings = torch::tensor({{{1.0f, 2.0f}}, {{3.0f, 4.0f}}});
        batch.process_sample_output(output, BatchOutputAction::COMMIT_PENDING);
      } else {
        RawForwardOutput output;
        output.outputs.emplace_back(make_raw_sample_output(101, std::nullopt));
        output.outputs.emplace_back(make_raw_sample_output(202, std::nullopt));
        output.outputs[0].tokens[0].embeddings = {1.0f, 2.0f};
        output.outputs[1].tokens[0].embeddings = {3.0f, 4.0f};
        output.outputs[0].speculative_token_stats = {5, 7};
        output.outputs[1].speculative_token_stats = {2, 3};
        batch.process_sample_output(output, BatchOutputAction::COMMIT_PENDING);
      }
      EXPECT_EQ(std::vector<int32_t>(cancelled.tokens()), cancelled_tokens);
      EXPECT_EQ(cancelled.kv_cache_tokens_num(), 0u);
      EXPECT_FALSE(cancelled.get_mtp_bootstrap_embedding().defined());
      EXPECT_EQ(running.tokens().back(), 202);
      EXPECT_TRUE(torch::equal(running.get_mtp_bootstrap_embedding(),
                               torch::tensor({3.0f, 4.0f})));
      if (!tensor_output) {
        EXPECT_EQ(stats->num_accepted_draft_tokens_, 2);
        EXPECT_EQ(stats->proposed_tokens, 3);
      }
      pool.deallocate_without_cache(&running);
    }
  }
}

TEST(BatchTest, OverlapTensorAcceptanceUpdatesCacheProgress) {
  BlockManager::Options options;
  options.num_blocks(4).block_size(16);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(32);
  Sequence sequence =
      make_overlap_sequence({1, 2, 3}, 32, &sampling, &stopping);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(3);
  sequence.append_token(Token(/*id=*/-1));
  sequence.update_last_step_token(Token(8));
  SampleOutput fake;
  fake.next_tokens = torch::tensor({-1}, torch::kInt64);
  Batch first;
  first.add(&sequence, 1);
  first.prepare_forward_input(ModelArgs(), nullptr);
  first.process_sample_output(fake, BatchOutputAction::RESERVE_PENDING);
  Batch second;
  second.add(&sequence, 1);
  second.prepare_forward_input(ModelArgs(), nullptr);
  second.process_sample_output(fake, BatchOutputAction::RESERVE_PENDING);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 5u);
  SampleOutput accepted;
  accepted.next_tokens = torch::tensor({{9, 10, 11, -1}}, torch::kInt64);
  first.process_sample_output(accepted, BatchOutputAction::COMMIT_PENDING);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 7u);
}

TEST(BatchTest, ThreadedInputBuildKeepsLinearOwnershipInSequences) {
  ScopedPrefillChunkStride chunk_stride(/*chunk_stride=*/32768);

  constexpr size_t kQueryTokensPerSequence = 32768;
  constexpr size_t kCachedTokensPerSequence = 32768;
  const size_t sequence_tokens =
      kQueryTokensPerSequence + kCachedTokensPerSequence;
  BlockManager::Options options;
  options.num_blocks(/*num_blocks=*/9)
      .block_size(static_cast<uint32_t>(kCachedTokensPerSequence));
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  SequenceParams seq_params;
  seq_params.seq_capacity = sequence_tokens + 1;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;

  std::vector<int32_t> first_tokens(sequence_tokens, 1);
  std::vector<int32_t> second_tokens(sequence_tokens, 2);
  IncrementalDecoder first_decoder("", sequence_tokens, false, false);
  Sequence first_sequence(/*index=*/0,
                          first_tokens,
                          /*input_embedding=*/torch::Tensor(),
                          /*mm_data=*/MMData(),
                          std::move(first_decoder),
                          seq_params);
  IncrementalDecoder second_decoder("", sequence_tokens, false, false);
  Sequence second_sequence(/*index=*/1,
                           second_tokens,
                           /*input_embedding=*/torch::Tensor(),
                           /*mm_data=*/MMData(),
                           std::move(second_decoder),
                           seq_params);
  first_sequence.add_blocks(BlockType::KV, manager.allocate(2));
  second_sequence.add_blocks(BlockType::KV, manager.allocate(2));
  first_sequence.kv_state().incr_kv_cache_tokens_num(
      /*size=*/kCachedTokensPerSequence);
  second_sequence.kv_state().incr_kv_cache_tokens_num(
      /*size=*/kCachedTokensPerSequence);

  std::vector<Block> first_restore_source = manager.allocate(1);
  std::vector<Block> second_restore_source = manager.allocate(1);
  ASSERT_EQ(first_restore_source.size(), 1u);
  ASSERT_EQ(second_restore_source.size(), 1u);
  mount_linear_source_for_test(
      first_sequence, std::move(first_restore_source[0]), manager);
  mount_linear_source_for_test(
      second_sequence, std::move(second_restore_source[0]), manager);

  std::optional<Batch> batch;
  batch.emplace();
  batch->add(&first_sequence);
  batch->add(&second_sequence);
  ThreadPool thread_pool(/*num_threads=*/2);
  ModelArgs args;
  args.layer_types({"linear_attention"});
  ForwardInput forward_input = batch->prepare_forward_input(args, &thread_pool);

  ASSERT_EQ(forward_input.input_params.embedding.linear_state_read_ids.size(),
            2u);
  EXPECT_NE(forward_input.input_params.embedding.linear_state_read_ids[0],
            forward_input.input_params.embedding.linear_state_ids[0]);
  EXPECT_NE(forward_input.input_params.embedding.linear_state_read_ids[1],
            forward_input.input_params.embedding.linear_state_ids[1]);
  EXPECT_TRUE(manager.allocate(1).empty());
  EXPECT_EQ(
      first_sequence.kv_state().blocks(BlockType::LINEAR).front().ref_count(),
      1u);
  EXPECT_EQ(
      second_sequence.kv_state().blocks(BlockType::LINEAR).front().ref_count(),
      1u);
  release_linear_source_for_test(first_sequence);
  release_linear_source_for_test(second_sequence);
  first_sequence.kv_state().erase_blocks(BlockType::LINEAR);
  second_sequence.kv_state().erase_blocks(BlockType::LINEAR);
  batch.reset();
  std::vector<Block> reclaimed = manager.allocate(4);
  ASSERT_EQ(reclaimed.size(), 4u);
  for (const Block& block : reclaimed) {
    EXPECT_EQ(block.ref_count(), 1u);
  }
}

TEST(BatchTest, SharedMemoryRoundTripPreservesLinearStateIds) {
  ForwardInput forward_input;
  auto int_options = torch::TensorOptions()
                         .dtype(torch::kInt)
                         .device(torch::kCPU)
                         .pinned_memory(true);
  forward_input.token_ids =
      torch::tensor(std::vector<int32_t>({1, 2}), int_options);
  forward_input.token_ids_host = forward_input.token_ids;
  forward_input.positions =
      torch::tensor(std::vector<int32_t>({0, 0}), int_options);
  forward_input.positions_host = forward_input.positions;
  forward_input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  forward_input.input_params.meta.num_sequences = 2;
  forward_input.input_params.meta.kv_max_seq_len = 1;
  forward_input.input_params.meta.q_max_seq_len = 1;
  forward_input.input_params.attention.host.kv_seq_lens = {1, 1};
  forward_input.input_params.attention.host.q_cu_seq_lens = {0, 1, 2};
  forward_input.input_params.attention.host.kv_cache_tokens_nums = {0, 0};
  forward_input.input_params.attention.host.new_cache_slots = {0, 0};
  forward_input.input_params.attention.device.kv_seq_lens =
      torch::tensor(std::vector<int32_t>({1, 1}), int_options);
  forward_input.input_params.attention.device.q_cu_seq_lens =
      torch::tensor(std::vector<int32_t>{0, 1, 2}, int_options);
  forward_input.input_params.attention.device.kv_cache_tokens_nums =
      torch::tensor(std::vector<int32_t>({0, 0}), int_options);
  forward_input.input_params.attention.device.new_cache_slots =
      torch::tensor(std::vector<int32_t>({0, 0}), int_options);
  forward_input.input_params.attention.device.block_tables =
      create_2d_tensor(std::vector<std::vector<int32_t>>{{0}, {0}});
  forward_input.input_params.attention.host.block_tables =
      forward_input.input_params.attention.device.block_tables;
  forward_input.input_params.embedding.linear_state_ids = {4, 6};
  forward_input.input_params.embedding.linear_state_slot_rows = {
      4, 4, 9, 6, 6, 11};
  forward_input.input_params.embedding.full_block_slot_rows = {
      4, 120, 122, 6, 180, 182};
  forward_input.input_params.embedding.embedding_ids = {2, 7};
  forward_input.input_params.embedding.request_ids = {"mtp-a", "mtp-b"};

  TransferKVInfo transfer_info;
  transfer_info.request_id = "dsv4-round-trip";
  transfer_info.rank_local_mapping = true;
  KVTransferMapping transfer_mapping;
  transfer_mapping.group_id = cache_group_id(BlockType::C128);
  transfer_mapping.local_ids = {11, 12};
  transfer_mapping.remote_ids = {101, 102};
  transfer_info.mappings.emplace_back(std::move(transfer_mapping));
  forward_input.transfer_kv_infos.emplace_back(std::move(transfer_info));

  bool is_creator = false;
  auto shm_name =
      SharedMemoryTransport::create_unique_name("batch_test_linear_state",
                                                /*dp_group=*/0,
                                                ForwardType::RAW_INPUT,
                                                /*rank=*/0);
  SharedMemoryTransport writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_INPUT);
  bool is_reader_creator = false;
  SharedMemoryTransport reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(writer_manager.input_write(forward_input));

  ForwardInput from_shm;
  reader_manager.input_read(from_shm, torch::Device(torch::kCPU));
  EXPECT_EQ(from_shm.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({4, 6}));
  EXPECT_EQ(from_shm.input_params.embedding.linear_state_slot_rows,
            std::vector<int32_t>({4, 4, 9, 6, 6, 11}));
  EXPECT_EQ(from_shm.input_params.embedding.full_block_slot_rows,
            std::vector<int32_t>({4, 120, 122, 6, 180, 182}));
  EXPECT_EQ(from_shm.input_params.embedding.embedding_ids,
            std::vector<int32_t>({2, 7}));
  EXPECT_EQ(from_shm.input_params.embedding.request_ids,
            (std::vector<std::string>{"mtp-a", "mtp-b"}));
  ASSERT_EQ(from_shm.transfer_kv_infos.size(), 1u);
  EXPECT_EQ(from_shm.transfer_kv_infos[0].request_id, "dsv4-round-trip");
  EXPECT_TRUE(from_shm.transfer_kv_infos[0].rank_local_mapping);
  ASSERT_EQ(from_shm.transfer_kv_infos[0].mappings.size(), 1u);
  const KVTransferMapping& from_shm_mapping =
      from_shm.transfer_kv_infos[0].mappings[0];
  EXPECT_EQ(from_shm_mapping.group_id, cache_group_id(BlockType::C128));
  EXPECT_EQ(from_shm_mapping.local_ids, (std::vector<uint64_t>{11, 12}));
  EXPECT_EQ(from_shm_mapping.remote_ids, (std::vector<uint64_t>{101, 102}));

  forward_input.input_params.embedding.linear_state_ids.clear();
  ASSERT_TRUE(writer_manager.input_write(forward_input));

  ForwardInput legacy_from_shm;
  reader_manager.input_read(legacy_from_shm, torch::Device(torch::kCPU));
  EXPECT_EQ(legacy_from_shm.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({-1, -1}));
}

TEST(BatchTest, SharedMemoryRoundTripPreservesEmptyRankTensors) {
  ForwardInput forward_input;
  auto int_options = torch::TensorOptions()
                         .dtype(torch::kInt)
                         .device(torch::kCPU)
                         .pinned_memory(true);
  forward_input.token_ids = torch::empty({0}, int_options);
  forward_input.token_ids_host = forward_input.token_ids;
  forward_input.positions = torch::empty({0}, int_options);
  forward_input.positions_host = forward_input.positions;
  forward_input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  forward_input.input_params.meta.num_sequences = 0;
  forward_input.input_params.attention.device.q_cu_seq_lens =
      torch::zeros(/*size=*/{1}, int_options);
  forward_input.input_params.attention.device.kv_seq_lens =
      torch::empty({0}, int_options);

  bool is_creator = false;
  auto shm_name =
      SharedMemoryTransport::create_unique_name("batch_test_empty_rank",
                                                /*dp_group=*/0,
                                                ForwardType::RAW_INPUT,
                                                /*rank=*/0);
  SharedMemoryTransport writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_INPUT);
  bool is_reader_creator = false;
  SharedMemoryTransport reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(writer_manager.input_write(forward_input));

  ForwardInput from_shm;
  reader_manager.input_read(from_shm, torch::Device(torch::kCPU));

  EXPECT_TRUE(from_shm.token_ids.defined());
  EXPECT_EQ(from_shm.token_ids.numel(), 0);
  EXPECT_EQ(from_shm.token_ids.dim(), 1);
  EXPECT_TRUE(from_shm.positions.defined());
  EXPECT_EQ(from_shm.positions.numel(), 0);
  EXPECT_EQ(from_shm.positions.dim(), 1);
  EXPECT_EQ(from_shm.input_params.attention.host.q_cu_seq_lens,
            (std::vector<int32_t>{0}));
  EXPECT_TRUE(from_shm.input_params.attention.device.kv_seq_lens.defined());
  EXPECT_EQ(from_shm.input_params.attention.device.kv_seq_lens.numel(), 0);
}

TEST(BatchTest, SampleRequestProcessesAllMatchedRawOutputs) {
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  sampling_param.top_logprobs = 2;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  std::vector<SampleSlot> sample_slots;
  SampleSlot slot0;
  slot0.request_id = "sample-req";
  slot0.sample_id = 0;
  slot0.token_position = 2;
  sample_slots.push_back(slot0);
  SampleSlot slot1 = slot0;
  slot1.sample_id = 1;
  slot1.token_position = 5;
  sample_slots.push_back(slot1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11, 12, 13, 14},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(2));

  Batch batch({&seq});
  batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(
      make_raw_sample_output(101, -0.10f, {101, 111}, {-0.10f, -1.0f}));
  raw_output.outputs.push_back(
      make_raw_sample_output(202, -0.20f, {202, 212}, {-0.20f, -2.0f}));
  batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE);

  const size_t prompt_tokens = seq.num_prompt_tokens();
  EXPECT_EQ(seq.num_generated_tokens(), 2);
  EXPECT_EQ(seq.tokens()[prompt_tokens], 101);
  EXPECT_EQ(seq.tokens()[prompt_tokens + 1], 202);

  TokenIdTokenizer tokenizer;
  std::optional<std::vector<LogProb>> logprobs;
  seq.generate_output_tokens_logprobs(
      prompt_tokens, seq.num_tokens(), tokenizer, logprobs);
  ASSERT_TRUE(logprobs.has_value());
  ASSERT_EQ(logprobs->size(), 2u);
  EXPECT_FLOAT_EQ((*logprobs)[0].logprob, -0.10f);
  EXPECT_FLOAT_EQ((*logprobs)[1].logprob, -0.20f);
  ASSERT_TRUE((*logprobs)[0].top_logprobs.has_value());
  ASSERT_TRUE((*logprobs)[1].top_logprobs.has_value());
  ASSERT_EQ((*logprobs)[0].top_logprobs->size(), 2u);
  ASSERT_EQ((*logprobs)[1].top_logprobs->size(), 2u);
  EXPECT_EQ((*(*logprobs)[0].top_logprobs)[0].token_id, 101);
  EXPECT_EQ((*(*logprobs)[1].top_logprobs)[0].token_id, 202);
}

TEST(BatchTest, SampleRequestDistributesRawOutputsAcrossSequences) {
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  std::vector<SampleSlot> sample_slots_seq1;
  SampleSlot seq1_slot;
  seq1_slot.request_id = "sample-req-1";
  seq1_slot.sample_id = 0;
  seq1_slot.token_position = 2;
  sample_slots_seq1.push_back(seq1_slot);
  seq_params.sample_slots = &sample_slots_seq1;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder1("", 1, false, false);
  Sequence seq1(/*index=*/0,
                /*token_ids=*/{1, 21, 22, 23},
                input_embedding,
                mm_data,
                std::move(decoder1),
                seq_params);
  seq1.add_blocks(BlockType::KV, manager.allocate(1));

  std::vector<SampleSlot> sample_slots_seq2;
  SampleSlot seq2_slot0;
  seq2_slot0.request_id = "sample-req-2";
  seq2_slot0.sample_id = 0;
  seq2_slot0.token_position = 1;
  sample_slots_seq2.push_back(seq2_slot0);
  SampleSlot seq2_slot1 = seq2_slot0;
  seq2_slot1.sample_id = 1;
  seq2_slot1.token_position = 3;
  sample_slots_seq2.push_back(seq2_slot1);
  seq_params.sample_slots = &sample_slots_seq2;

  IncrementalDecoder decoder2("", 2, false, false);
  Sequence seq2(/*index=*/1,
                /*token_ids=*/{1, 31, 32},
                input_embedding,
                mm_data,
                std::move(decoder2),
                seq_params);
  seq2.add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&seq1, &seq2});
  batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(111, -0.11f));
  raw_output.outputs.push_back(make_raw_sample_output(221, -0.21f));
  raw_output.outputs.push_back(make_raw_sample_output(222, -0.22f));
  batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE);

  const size_t seq1_prompt_tokens = seq1.num_prompt_tokens();
  EXPECT_EQ(seq1.num_generated_tokens(), 1);
  EXPECT_EQ(seq1.tokens()[seq1_prompt_tokens], 111);

  const size_t seq2_prompt_tokens = seq2.num_prompt_tokens();
  EXPECT_EQ(seq2.num_generated_tokens(), 2);
  EXPECT_EQ(seq2.tokens()[seq2_prompt_tokens], 221);
  EXPECT_EQ(seq2.tokens()[seq2_prompt_tokens + 1], 222);
}

TEST(BatchTest, SampleRequestFallsBackToEmptyPlaceholderOnPartialRawOutputs) {
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  std::vector<SampleSlot> sample_slots;
  SampleSlot slot0;
  slot0.request_id = "sample-req";
  slot0.sample_id = 0;
  slot0.token_position = 2;
  sample_slots.push_back(slot0);
  SampleSlot slot1 = slot0;
  slot1.sample_id = 1;
  slot1.token_position = 4;
  sample_slots.push_back(slot1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11, 12, 13},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(2));

  Batch batch({&seq});
  batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(301, -0.30f));
  batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE);

  const size_t prompt_tokens = seq.num_prompt_tokens();
  EXPECT_EQ(seq.num_generated_tokens(), 2);
  EXPECT_EQ(seq.tokens()[prompt_tokens], 301);
  EXPECT_EQ(seq.tokens()[prompt_tokens + 1], seq.tokens()[0]);

  TokenIdTokenizer tokenizer;
  std::optional<std::vector<LogProb>> logprobs;
  seq.generate_output_tokens_logprobs(
      prompt_tokens, seq.num_tokens(), tokenizer, logprobs);
  ASSERT_TRUE(logprobs.has_value());
  ASSERT_EQ(logprobs->size(), 1u);
  EXPECT_EQ(logprobs->front().token_id, 301);
  EXPECT_FLOAT_EQ(logprobs->front().logprob, -0.30f);
}

TEST_P(BatchOutputActionTest, CommitSkipsCancelledPendingTarget) {
  const ScopedScheduleOverlap overlap(/*enabled=*/false);
  auto request = make_request(/*enable_schedule_overlap=*/true);
  Batch batch;
  batch.add(request->sequences().front().get());
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  apply_output(batch, BatchOutputAction::RESERVE_PENDING, /*token_id=*/-1);
  ASSERT_EQ(request->sequences().size(), 1u);
  request->set_cancel();
  apply_output(batch, BatchOutputAction::COMMIT_PENDING, /*token_id=*/101);

  ASSERT_EQ(request->sequences().size(), 1u);
  EXPECT_EQ(request->sequences().front()->num_generated_tokens(), 1u);
  EXPECT_EQ(request->sequences().front()->tokens().back(), -1);
}

TEST_P(BatchOutputActionTest, ChunkedPrefillKeepsFinalAndDecodeOutputTargets) {
  const ScopedScheduleOverlap overlap(/*enabled=*/true);
  SchedulerConfig::get_instance().enable_chunked_prefill(true);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  Sequence sequence = make_overlap_sequence({1, 10, 11, 12, 13},
                                            /*seq_capacity=*/16,
                                            &sampling_param,
                                            &stopping_checker);
  sequence.add_blocks(BlockType::KV, manager.allocate(2));

  Batch first_chunk;
  first_chunk.add(&sequence, /*allowed_max_token=*/2);
  const auto first_input =
      first_chunk.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_FALSE(first_input.sampling_params.logits_indices().defined());
  apply_outputs(first_chunk,
                BatchOutputAction::RESERVE_PENDING,
                /*token_ids=*/{});

  Batch second_chunk;
  second_chunk.add(&sequence, /*allowed_max_token=*/2);
  const auto second_input =
      second_chunk.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_FALSE(second_input.sampling_params.logits_indices().defined());
  apply_outputs(second_chunk,
                BatchOutputAction::RESERVE_PENDING,
                /*token_ids=*/{});
  apply_outputs(first_chunk,
                BatchOutputAction::COMMIT_PENDING,
                /*token_ids=*/{});
  EXPECT_EQ(sequence.num_generated_tokens(), 0u);

  Batch final_chunk;
  final_chunk.add(&sequence, /*allowed_max_token=*/1);
  const auto final_input =
      final_chunk.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_EQ(final_input.sampling_params.logits_indices().numel(), 1);
  apply_outputs(final_chunk,
                BatchOutputAction::RESERVE_PENDING,
                /*token_ids=*/{-1});
  apply_outputs(second_chunk,
                BatchOutputAction::COMMIT_PENDING,
                /*token_ids=*/{});
  ASSERT_EQ(sequence.num_generated_tokens(), 1u);
  EXPECT_EQ(sequence.tokens()[5], -1);

  Batch decode;
  decode.add(&sequence, /*allowed_max_token=*/1);
  (void)decode.prepare_forward_input(ModelArgs(), nullptr);
  apply_outputs(decode,
                BatchOutputAction::RESERVE_PENDING,
                /*token_ids=*/{-1});
  ASSERT_EQ(sequence.num_generated_tokens(), 2u);

  apply_outputs(final_chunk,
                BatchOutputAction::COMMIT_PENDING,
                /*token_ids=*/{101});
  EXPECT_EQ(sequence.tokens()[5], 101);
  EXPECT_EQ(sequence.tokens()[6], -1);
  apply_outputs(decode,
                BatchOutputAction::COMMIT_PENDING,
                /*token_ids=*/{102});
  EXPECT_EQ(sequence.num_generated_tokens(), 2u);
  EXPECT_EQ(sequence.tokens()[5], 101);
  EXPECT_EQ(sequence.tokens()[6], 102);
}

TEST_P(BatchOutputActionTest, MixedChunkedPrefillKeepsEachStepsOutputRowOrder) {
  const ScopedScheduleOverlap overlap(/*enabled=*/true);
  SchedulerConfig::get_instance().enable_chunked_prefill(true);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  Sequence first = make_overlap_sequence({1, 10, 11, 12, 13},
                                         /*seq_capacity=*/16,
                                         &sampling_param,
                                         &stopping_checker);
  Sequence second = make_overlap_sequence({1, 20, 21},
                                          /*seq_capacity=*/16,
                                          &sampling_param,
                                          &stopping_checker);
  first.add_blocks(BlockType::KV, manager.allocate(2));
  second.add_blocks(BlockType::KV, manager.allocate(2));

  Batch prior;
  prior.add(&first, /*allowed_max_token=*/2);
  prior.add(&second, /*allowed_max_token=*/3);
  const auto prior_input = prior.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_EQ(prior_input.sampling_params.logits_indices().numel(), 1);
  apply_outputs(prior,
                BatchOutputAction::RESERVE_PENDING,
                /*token_ids=*/{-1});
  EXPECT_EQ(first.num_generated_tokens(), 0u);
  ASSERT_EQ(second.num_generated_tokens(), 1u);

  Batch current;
  current.add(&first, /*allowed_max_token=*/3);
  current.add(&second, /*allowed_max_token=*/1);
  const auto current_input =
      current.prepare_forward_input(ModelArgs(), nullptr);
  EXPECT_EQ(current_input.sampling_params.logits_indices().numel(), 2);
  apply_outputs(current,
                BatchOutputAction::RESERVE_PENDING,
                /*token_ids=*/{-1, -1});

  apply_outputs(prior,
                BatchOutputAction::COMMIT_PENDING,
                /*token_ids=*/{201});
  ASSERT_EQ(first.num_generated_tokens(), 1u);
  EXPECT_EQ(first.tokens()[5], -1);
  ASSERT_EQ(second.num_generated_tokens(), 2u);
  EXPECT_EQ(second.tokens()[3], 201);
  EXPECT_EQ(second.tokens()[4], -1);

  apply_outputs(current,
                BatchOutputAction::COMMIT_PENDING,
                /*token_ids=*/{101, 202});
  EXPECT_EQ(first.num_generated_tokens(), 1u);
  EXPECT_EQ(first.tokens()[5], 101);
  EXPECT_EQ(second.num_generated_tokens(), 2u);
  EXPECT_EQ(second.tokens()[3], 201);
  EXPECT_EQ(second.tokens()[4], 202);
}

INSTANTIATE_TEST_SUITE_P(RawAndTensorOutputs,
                         BatchOutputActionTest,
                         ::testing::Bool());

TEST(BatchGroupTest, ApplyOutputsPreservesEmptyDpRank) {
  const ScopedScheduleOverlap overlap(/*enabled=*/false);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  Sequence first = make_basic_sequence({1, 10, 11});
  Sequence second = make_basic_sequence({1, 20, 21});
  first.add_blocks(BlockType::KV, manager.allocate(1));
  second.add_blocks(BlockType::KV, manager.allocate(1));
  first.kv_state().incr_kv_cache_tokens_num(first.num_prompt_tokens() - 1);
  second.kv_state().incr_kv_cache_tokens_num(second.num_prompt_tokens() - 1);

  BatchGroup batch(/*dp_size=*/3);
  batch[0] = Batch({&first});
  batch[2] = Batch({&second});
  for (Batch& rank_batch : batch) {
    rank_batch.prepare_forward_input(ModelArgs(), nullptr);
  }

  std::vector<RawForwardOutput> outputs(batch.size());
  outputs[0].outputs.emplace_back(make_raw_sample_output(101, -0.1f));
  outputs[2].outputs.emplace_back(make_raw_sample_output(202, -0.2f));
  batch.apply_outputs(outputs, BatchOutputAction::IMMEDIATE);

  EXPECT_EQ(first.num_generated_tokens(), 1);
  EXPECT_EQ(first.tokens()[first.num_prompt_tokens()], 101);
  EXPECT_EQ(batch[1].size(), 0);
  EXPECT_EQ(second.num_generated_tokens(), 1);
  EXPECT_EQ(second.tokens()[second.num_prompt_tokens()], 202);
}

TEST(BatchGroupTest, CommitPendingKeepsReservedOutputTargets) {
  const ScopedScheduleOverlap overlap(/*enabled=*/true);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  Sequence sequence = make_overlap_sequence({1, 10, 11},
                                            /*seq_capacity=*/32,
                                            &sampling_param,
                                            &stopping_checker);
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().incr_kv_cache_tokens_num(sequence.num_prompt_tokens() -
                                               1);

  BatchGroup batch(/*dp_size=*/2);
  batch[1] = Batch({&sequence});
  batch[1].prepare_forward_input(ModelArgs(), nullptr);

  std::vector<RawForwardOutput> pending_outputs(batch.size());
  pending_outputs[1].outputs.emplace_back(
      make_raw_sample_output(-1, std::nullopt));
  batch.apply_outputs(pending_outputs, BatchOutputAction::RESERVE_PENDING);
  EXPECT_EQ(sequence.num_generated_tokens(), 1);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], -1);
  EXPECT_FALSE(sequence.finished());

  std::vector<RawForwardOutput> completed_outputs(batch.size());
  completed_outputs[1].outputs.emplace_back(make_raw_sample_output(101, -0.1f));
  batch.apply_outputs(completed_outputs, BatchOutputAction::COMMIT_PENDING);

  EXPECT_EQ(batch[0].size(), 0);
  EXPECT_EQ(sequence.num_generated_tokens(), 1);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 101);
  EXPECT_TRUE(sequence.finished());
}

TEST(BatchGroupTest, ApplyOutputsRejectsMissingDpRank) {
  BatchGroup batch(/*dp_size=*/2);
  const std::vector<RawForwardOutput> outputs(/*count=*/1);

  EXPECT_DEATH(batch.apply_outputs(outputs, BatchOutputAction::IMMEDIATE),
               "Each DP rank must have exactly one output");
}

TEST(BatchGroupTest, ConsecutivePendingBatchesKeepIndependentOutputTargets) {
  const ScopedScheduleOverlap overlap(/*enabled=*/true);
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  Sequence sequence = make_overlap_sequence({1, 10, 11},
                                            /*seq_capacity=*/32,
                                            &sampling_param,
                                            &stopping_checker);
  sequence.add_blocks(BlockType::KV, manager.allocate(2));
  sequence.kv_state().incr_kv_cache_tokens_num(sequence.num_prompt_tokens() -
                                               1);

  BatchGroup first(/*dp_size=*/1);
  first[0] = Batch({&sequence});
  first[0].prepare_forward_input(ModelArgs(), nullptr);
  std::vector<RawForwardOutput> pending_outputs(first.size());
  pending_outputs[0].outputs.emplace_back(
      make_raw_sample_output(-1, std::nullopt));
  first.apply_outputs(pending_outputs, BatchOutputAction::RESERVE_PENDING);

  BatchGroup second(/*dp_size=*/1);
  second[0] = Batch({&sequence});
  second[0].prepare_forward_input(ModelArgs(), nullptr);
  second.apply_outputs(pending_outputs, BatchOutputAction::RESERVE_PENDING);
  ASSERT_EQ(sequence.num_generated_tokens(), 2);

  std::vector<RawForwardOutput> first_outputs(first.size());
  first_outputs[0].outputs.emplace_back(make_raw_sample_output(101, -0.1f));
  first.apply_outputs(first_outputs, BatchOutputAction::COMMIT_PENDING);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 101);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens() + 1], -1);

  std::vector<RawForwardOutput> second_outputs(second.size());
  second_outputs[0].outputs.emplace_back(make_raw_sample_output(202, -0.2f));
  second.apply_outputs(second_outputs, BatchOutputAction::COMMIT_PENDING);
  EXPECT_EQ(sequence.num_generated_tokens(), 2);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 101);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens() + 1], 202);
}

TEST(BatchTest, KeepTargetsForOverlapReplacement) {
  const bool old_enable_schedule_overlap =
      SchedulerConfig::get_instance().enable_schedule_overlap();
  SchedulerConfig::get_instance().enable_schedule_overlap(true);

  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = true;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(1));
  seq.kv_state().incr_kv_cache_tokens_num(seq.num_prompt_tokens() - 1);

  Batch batch({&seq});
  batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput fake_output;
  fake_output.outputs.push_back(make_raw_sample_output(-1, std::nullopt));
  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], -1);
  EXPECT_FALSE(seq.finished());

  RawForwardOutput real_output;
  real_output.outputs.push_back(make_raw_sample_output(101, -0.1f));
  batch.process_sample_output(real_output, BatchOutputAction::COMMIT_PENDING);

  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], 101);
  EXPECT_TRUE(seq.finished());

  SchedulerConfig::get_instance().enable_schedule_overlap(
      old_enable_schedule_overlap);
}

TEST(BatchTest, JsonObjectErrorFailsOnlyOwningRequestWithoutTokenCommit) {
  const bool old_enable_schedule_overlap =
      SchedulerConfig::get_instance().enable_schedule_overlap();
  SchedulerConfig::get_instance().enable_schedule_overlap(true);

  BlockManager::Options options;
  options.num_blocks(16).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);

  Sequence failed = make_overlap_sequence({1, 10, 11},
                                          /*seq_capacity=*/32,
                                          &sampling_param,
                                          &stopping_checker,
                                          "req-error",
                                          /*sequence_index=*/0);
  Sequence failed_peer = make_overlap_sequence({1, 20, 21},
                                               /*seq_capacity=*/32,
                                               &sampling_param,
                                               &stopping_checker,
                                               "req-error",
                                               /*sequence_index=*/1);
  Sequence healthy = make_overlap_sequence({1, 30, 31},
                                           /*seq_capacity=*/32,
                                           &sampling_param,
                                           &stopping_checker,
                                           "req-healthy",
                                           /*sequence_index=*/0);
  for (Sequence* sequence :
       std::vector<Sequence*>{&failed, &failed_peer, &healthy}) {
    sequence->add_blocks(BlockType::KV, manager.allocate(1));
    sequence->kv_state().incr_kv_cache_tokens_num(
        sequence->num_prompt_tokens() - 1);
  }

  Batch batch({&failed, &failed_peer, &healthy});
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput fake_output;
  fake_output.outputs = {make_raw_sample_output(-1, std::nullopt),
                         make_raw_sample_output(-2, std::nullopt),
                         make_raw_sample_output(-3, std::nullopt)};
  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);

  RawForwardOutput real_output;
  real_output.outputs = {make_raw_sample_output(101, std::nullopt),
                         make_raw_sample_output(102, std::nullopt),
                         make_raw_sample_output(103, std::nullopt)};
  real_output.json_object_errors = {
      {failed.sample_sequence_id(), "missing prior sampled output row"}};
  batch.process_sample_output(real_output, BatchOutputAction::COMMIT_PENDING);

  EXPECT_EQ(failed.num_generated_tokens(), 1u);
  EXPECT_EQ(failed.tokens()[failed.num_prompt_tokens()], -1);
  ASSERT_TRUE(failed.error_status().has_value());
  EXPECT_NE(failed.error_status()->message().find("json_object"),
            std::string::npos);
  EXPECT_TRUE(failed.finished());

  EXPECT_EQ(failed_peer.num_generated_tokens(), 1u);
  EXPECT_EQ(failed_peer.tokens()[failed_peer.num_prompt_tokens()], -2);
  ASSERT_TRUE(failed_peer.error_status().has_value());
  EXPECT_FALSE(failed_peer.error_status()->ok());
  EXPECT_TRUE(failed_peer.finished());

  EXPECT_EQ(healthy.num_generated_tokens(), 1u);
  EXPECT_EQ(healthy.tokens()[healthy.num_prompt_tokens()], 103);
  EXPECT_FALSE(healthy.error_status().has_value());
  EXPECT_FALSE(healthy.finished());

  SchedulerConfig::get_instance().enable_schedule_overlap(
      old_enable_schedule_overlap);
}

TEST(BatchTest, JsonObjectErrorForUnknownSequenceDies) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.add_blocks(BlockType::KV, manager.allocate(1));
  Batch batch(&sequence);
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput raw_output;
  raw_output.json_object_errors = {
      {"unknown-request#0", "missing prior sampled output row"}};
  EXPECT_DEATH(
      batch.process_sample_output(raw_output, BatchOutputAction::IMMEDIATE),
      "unknown sampled sequence id");
}

TEST(BatchTest, JsonObjectErrorFailsUnscheduledSiblingSequence) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  RequestState request_state(
      "prompt",
      std::vector<int32_t>{1, 2, 3},
      sampling_param,
      SchedulerParam{},
      stopping_checker,
      /*seq_capacity=*/32,
      /*n=*/2,
      /*best_of=*/2,
      /*logprobs=*/false,
      /*stream=*/false,
      /*echo=*/false,
      /*skip_special_tokens=*/true,
      /*enable_schedule_overlap=*/true,
      [](const RequestOutput&) { return true; },
      OutputsFunc{});
  Request request("req-shared", "", "", std::move(request_state));
  ASSERT_TRUE(request.expand_sequences(/*share_prefix=*/false));
  ASSERT_EQ(request.sequences().size(), 2u);
  for (const auto& sequence : request.sequences()) {
    sequence->add_blocks(BlockType::KV, manager.allocate(1));
    sequence->kv_state().incr_kv_cache_tokens_num(
        sequence->num_prompt_tokens() - 1);
  }

  Sequence* scheduled_sequence = request.sequences()[0].get();
  Batch batch(scheduled_sequence);
  (void)batch.prepare_forward_input(ModelArgs(), nullptr);
  RawForwardOutput raw_output;
  raw_output.json_object_errors = {{scheduled_sequence->sample_sequence_id(),
                                    "missing prior sampled output row"}};

  batch.process_sample_output(raw_output, BatchOutputAction::RESERVE_PENDING);

  EXPECT_TRUE(request.finished());
  ASSERT_TRUE(request.error_status().has_value());
  for (const auto& sequence : request.sequences()) {
    EXPECT_TRUE(sequence->finished());
    ASSERT_TRUE(sequence->error_status().has_value());
    EXPECT_EQ(sequence->error_status()->message(),
              request.error_status()->message());
    EXPECT_EQ(sequence->num_generated_tokens(), 0u);
  }
}

TEST(BatchTest, OverlapMTPReplacementSkipsPreemptedSequenceWithoutKVBlocks) {
  const bool old_enable_schedule_overlap =
      SchedulerConfig::get_instance().enable_schedule_overlap();
  SchedulerConfig::get_instance().enable_schedule_overlap(true);

  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(2);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = true;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.add_blocks(BlockType::KV, manager.allocate(1));
  seq.kv_state().incr_kv_cache_tokens_num(seq.num_prompt_tokens() - 1);

  Batch batch({&seq});
  batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput fake_output;
  fake_output.outputs.push_back(make_raw_sample_output(-1, std::nullopt));

  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);
  EXPECT_EQ(seq.num_generated_tokens(), 1);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], -1);

  seq.reset();
  EXPECT_EQ(seq.kv_state().num_blocks(BlockType::KV), 0);

  RawSampleOutput real_sample_output;
  RawToken real_token_0;
  real_token_0.id = 101;
  real_sample_output.tokens.push_back(real_token_0);
  RawToken real_token_1;
  real_token_1.id = 102;
  real_sample_output.tokens.push_back(real_token_1);
  RawForwardOutput real_output;
  real_output.outputs.push_back(std::move(real_sample_output));

  EXPECT_NO_FATAL_FAILURE(batch.process_sample_output(
      real_output, BatchOutputAction::COMMIT_PENDING));
  EXPECT_EQ(seq.num_generated_tokens(), 1);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], 101);

  SchedulerConfig::get_instance().enable_schedule_overlap(
      old_enable_schedule_overlap);
}

TEST(BatchTest, OverlapMTPReplacementKeepsCompositeKvBlocks) {
  const bool old_enable_schedule_overlap =
      SchedulerConfig::get_instance().enable_schedule_overlap();
  SchedulerConfig::get_instance().enable_schedule_overlap(true);

  const uint32_t base_block_size = 128;
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;

  BlockManager::Options options;
  options.num_blocks(base_num_blocks)
      .block_size(base_block_size)
      .swa_blocks_per_seq(static_cast<uint32_t>(
          util::ceil_div<int64_t>(window_size, base_block_size)))
      .swa_num_blocks(20)
      .max_tokens_per_batch(1280)
      .max_seqs_per_batch(max_seqs_per_batch)
      .grouped_partitions(
          test::grouped_cache_partitions(base_block_size, window_size));
  CompositeBlockManager manager(build_composite_partitions(options), options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(8);

  Sequence seq = make_overlap_sequence(
      {1, 10, 11}, /*seq_capacity=*/128, &sampling_param, &stopping_checker);
  ASSERT_TRUE(manager.allocate_sequence(&seq, seq.num_prompt_tokens()));
  ASSERT_EQ(seq.kv_state().num_blocks(BlockType::KV), 0u);
  ASSERT_GT(seq.kv_state().current_max_tokens_capacity(), 0u);
  seq.kv_state().incr_kv_cache_tokens_num(seq.num_prompt_tokens() - 1);

  Batch batch({&seq});
  batch.prepare_forward_input(ModelArgs(), nullptr);

  RawForwardOutput fake_output;
  RawSampleOutput fake_sample_output;
  RawToken fake_token;
  fake_token.id = -1;
  fake_sample_output.tokens.push_back(fake_token);
  fake_output.outputs.push_back(std::move(fake_sample_output));
  batch.process_sample_output(fake_output, BatchOutputAction::RESERVE_PENDING);

  RawForwardOutput real_output;
  RawSampleOutput real_sample_output;
  RawToken real_token_0;
  real_token_0.id = 101;
  real_sample_output.tokens.push_back(real_token_0);
  RawToken real_token_1;
  real_token_1.id = 102;
  real_sample_output.tokens.push_back(real_token_1);
  real_output.outputs.push_back(std::move(real_sample_output));
  batch.process_sample_output(real_output, BatchOutputAction::COMMIT_PENDING);

  ASSERT_EQ(seq.num_generated_tokens(), 2);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], 101);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens() + 1], 102);
  EXPECT_EQ(seq.kv_state().kv_cache_tokens_num(), seq.num_prompt_tokens() + 1);

  SchedulerConfig::get_instance().enable_schedule_overlap(
      old_enable_schedule_overlap);
}

namespace {

KVCacheManager::Options prefix_rematch_options() {
  KVCacheManager::Options options;
  options.num_blocks(32).block_size(4).enable_prefix_cache(true);
  return options;
}

void expect_private_tail_write(Sequence& sequence, int32_t private_block_id) {
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 8u);
  Batch batch(&sequence);
  const auto input = batch.prepare_forward_input(ModelArgs());
  EXPECT_TRUE(torch::equal(input.token_ids, torch::tensor({9, 10, 11, 12})));
  EXPECT_TRUE(torch::equal(input.positions, torch::tensor({8, 9, 10, 11})));
  EXPECT_TRUE(torch::equal(input.input_params.attention.device.new_cache_slots,
                           torch::tensor({private_block_id * 4,
                                          private_block_id * 4 + 1,
                                          private_block_id * 4 + 2,
                                          private_block_id * 4 + 3})));

  auto storage = torch::full({128}, -1, torch::kInt32);
  storage.index_copy_(
      /*dim=*/0,
      input.input_params.attention.device.new_cache_slots.to(torch::kInt64),
      input.token_ids);
  EXPECT_TRUE(torch::equal(storage.narrow(/*dim=*/0, private_block_id * 4, 4),
                           torch::tensor({9, 10, 11, 12})));
  batch.process_sample_output(RawForwardOutput(), BatchOutputAction::IMMEDIATE);
}

void expect_prefix_pool_reclaimed(KVCacheManager& pool) {
  EXPECT_EQ(pool.num_used_blocks(), std::vector<size_t>{0});
  Sequence replacement = make_basic_sequence(std::vector<int32_t>(124, 99));
  ASSERT_TRUE(pool.allocate(&replacement, /*num_tokens=*/124));
  EXPECT_EQ(pool.num_free_blocks(), std::vector<size_t>{0});
  pool.deallocate_without_cache(&replacement);
  EXPECT_EQ(pool.num_free_blocks(), std::vector<size_t>{31});
  EXPECT_EQ(pool.num_used_blocks(), std::vector<size_t>{0});
}

}  // namespace

TEST(PrefixRematchTest, AdvancesReservedSequenceToLongerCompletedPrefix) {
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  for (size_t completed_tokens : {4u, 6u}) {
    SCOPED_TRACE(completed_tokens);
    KVCacheManager pool(prefix_rematch_options());
    Sequence consumer = make_basic_sequence(tokens);
    Sequence producer = make_basic_sequence(tokens);
    ASSERT_TRUE(pool.allocate(&consumer, /*num_tokens=*/12));
    ASSERT_TRUE(pool.allocate(&producer, /*num_tokens=*/12));
    consumer.kv_state().set_kv_cache_tokens_num(completed_tokens);
    // Retain a cache alias while the rematch replaces existing block handles.
    pool.publish_prefix(&consumer);
    const int32_t cached_first_block =
        consumer.kv_state().blocks(BlockType::KV)[0].id();
    const int32_t private_tail =
        consumer.kv_state().blocks(BlockType::KV)[2].id();
    producer.kv_state().set_kv_cache_tokens_num(8);
    pool.publish_prefix(&producer);

    pool.allocate_shared(&consumer);
    EXPECT_EQ(consumer.kv_cache_tokens_num(), 8u);
    EXPECT_EQ(consumer.kv_state().shared_blocks_num(BlockType::KV), 2u);
    ASSERT_EQ(consumer.kv_state().num_blocks(BlockType::KV), 3u);
    EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[0].id(),
              cached_first_block);
    EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[1].id(),
              producer.kv_state().blocks(BlockType::KV)[1].id());
    EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[2].id(), private_tail);
    pool.allocate_shared(&consumer);
    expect_private_tail_write(consumer, private_tail);

    pool.deallocate_without_cache(&consumer);
    pool.deallocate_without_cache(&producer);
    expect_prefix_pool_reclaimed(pool);
  }
}

TEST(PrefixRematchTest, WholePromptHitRetainsReservedPrivateTail) {
  KVCacheManager pool(prefix_rematch_options());
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  Sequence consumer = make_basic_sequence(tokens);
  Sequence producer = make_basic_sequence(tokens);
  ASSERT_TRUE(pool.allocate(&consumer, /*num_tokens=*/12));
  ASSERT_TRUE(pool.allocate(&producer, /*num_tokens=*/12));
  consumer.kv_state().set_kv_cache_tokens_num(4);
  const int32_t private_tail =
      consumer.kv_state().blocks(BlockType::KV)[2].id();
  producer.kv_state().set_kv_cache_tokens_num(12);
  pool.publish_prefix(&producer);

  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(consumer.kv_state().shared_blocks_num(BlockType::KV), 2u);
  ASSERT_EQ(consumer.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[0].id(),
            producer.kv_state().blocks(BlockType::KV)[0].id());
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[1].id(),
            producer.kv_state().blocks(BlockType::KV)[1].id());
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[2].id(), private_tail);
  EXPECT_NE(private_tail, producer.kv_state().blocks(BlockType::KV)[2].id());
  expect_private_tail_write(consumer, private_tail);

  pool.deallocate_without_cache(&consumer);
  pool.deallocate_without_cache(&producer);
  expect_prefix_pool_reclaimed(pool);
}

TEST(PrefixRematchTest, ShorterHitPreservesProgressAndPartialPrivateBlock) {
  KVCacheManager pool(prefix_rematch_options());
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  Sequence consumer = make_basic_sequence(tokens);
  Sequence producer = make_basic_sequence(tokens);
  ASSERT_TRUE(pool.allocate(&consumer, /*num_tokens=*/12));
  ASSERT_TRUE(pool.allocate(&producer, /*num_tokens=*/12));
  consumer.kv_state().set_kv_cache_tokens_num(6);
  const int32_t private_first =
      consumer.kv_state().blocks(BlockType::KV)[0].id();
  const int32_t partial_block =
      consumer.kv_state().blocks(BlockType::KV)[1].id();
  const int32_t private_tail =
      consumer.kv_state().blocks(BlockType::KV)[2].id();
  producer.kv_state().set_kv_cache_tokens_num(4);
  pool.publish_prefix(&producer);

  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 6u);
  ASSERT_EQ(consumer.kv_state().shared_blocks_num(BlockType::KV), 0u);
  EXPECT_EQ(consumer.kv_state().num_cached_blocks(BlockType::KV), 0u);
  ASSERT_EQ(consumer.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[0].id(), private_first);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[1].id(), partial_block);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[2].id(), private_tail);

  Batch batch(&consumer);
  const auto input = batch.prepare_forward_input(ModelArgs());
  EXPECT_TRUE(
      torch::equal(input.positions, torch::tensor({6, 7, 8, 9, 10, 11})));
  EXPECT_TRUE(torch::equal(input.input_params.attention.device.new_cache_slots,
                           torch::tensor({partial_block * 4 + 2,
                                          partial_block * 4 + 3,
                                          private_tail * 4,
                                          private_tail * 4 + 1,
                                          private_tail * 4 + 2,
                                          private_tail * 4 + 3})));
  auto storage = torch::full({128}, -1, torch::kInt32);
  storage.index_copy_(
      /*dim=*/0,
      input.input_params.attention.device.new_cache_slots.to(torch::kInt64),
      input.token_ids);
  EXPECT_TRUE(torch::equal(storage.narrow(/*dim=*/0, partial_block * 4, 4),
                           torch::tensor({-1, -1, 7, 8})));
  EXPECT_TRUE(torch::equal(storage.narrow(/*dim=*/0, private_tail * 4, 4),
                           torch::tensor({9, 10, 11, 12})));
  batch.process_sample_output(RawForwardOutput(), BatchOutputAction::IMMEDIATE);

  pool.deallocate_without_cache(&consumer);
  pool.deallocate_without_cache(&producer);
  expect_prefix_pool_reclaimed(pool);
}

TEST(PrefixRematchTest, EqualHitPreservesPrivateBlocksAndCursors) {
  KVCacheManager pool(prefix_rematch_options());
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  Sequence consumer = make_basic_sequence(tokens);
  Sequence producer = make_basic_sequence(tokens);
  ASSERT_TRUE(pool.allocate(&consumer, /*num_tokens=*/12));
  ASSERT_TRUE(pool.allocate(&producer, /*num_tokens=*/12));
  consumer.kv_state().set_kv_cache_tokens_num(8);
  const int32_t private_first =
      consumer.kv_state().blocks(BlockType::KV)[0].id();
  const int32_t private_second =
      consumer.kv_state().blocks(BlockType::KV)[1].id();
  const int32_t private_tail =
      consumer.kv_state().blocks(BlockType::KV)[2].id();
  producer.kv_state().set_kv_cache_tokens_num(8);
  pool.publish_prefix(&producer);

  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 8u);
  ASSERT_EQ(consumer.kv_state().shared_blocks_num(BlockType::KV), 0u);
  EXPECT_EQ(consumer.kv_state().num_cached_blocks(BlockType::KV), 0u);
  ASSERT_EQ(consumer.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[0].id(), private_first);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[1].id(), private_second);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV)[2].id(), private_tail);
  expect_private_tail_write(consumer, private_tail);

  pool.deallocate_without_cache(&consumer);
  pool.deallocate_without_cache(&producer);
  expect_prefix_pool_reclaimed(pool);
}

}  // namespace xllm
