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

#include "core/framework/batch/forward_input_factory.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/common/scheduler_task_queue.h"
#include "core/disaggregation/pd_connector.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/batch/shared_kv_mapping_tracker.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/constrained/json_object_grammar.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/sequence.h"
#include "core/framework/request/stopping_checker.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/composite_block_manager.h"
#include "core/kv_cache/block/static_kv_block_pool.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/util/scope_guard.h"
#include "core/util/tensor_helper.h"
#include "worker.pb.h"

namespace xllm {
namespace {

RequestSamplingParam& test_sampling_params() {
  static RequestSamplingParam params;
  return params;
}

StoppingChecker& test_stopping_checker() {
  static StoppingChecker checker;
  static const bool initialized = [] {
    checker.set_max_generated_tokens(32);
    return true;
  }();
  (void)initialized;
  return checker;
}

Sequence make_sequence(
    const std::vector<int32_t>& token_ids,
    const std::string& request_id,
    bool is_graph_warmup = false,
    std::shared_ptr<const JsonObjectGrammar> grammar = nullptr) {
  SequenceParams params;
  params.seq_capacity = token_ids.size() + 8;
  params.stopping_checker = &test_stopping_checker();
  params.sampling_param = &test_sampling_params();
  params.skip_special_tokens = true;
  params.echo = false;
  params.logprobs = false;
  params.request_id = request_id;
  params.is_graph_warmup = is_graph_warmup;
  params.json_object_grammar = std::move(grammar);

  IncrementalDecoder decoder(/*prompt=*/"",
                             /*num_prompt_tokens=*/token_ids.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(/*index=*/0,
                  token_ids,
                  torch::Tensor(),
                  MMData(),
                  std::move(decoder),
                  params);
}

void add_kv_block(Sequence* sequence, BlockManagerImpl* manager) {
  sequence->add_blocks(BlockType::KV, manager->allocate(1));
}

Batch make_batch(Sequence* sequence) {
  Batch batch;
  batch.add(sequence);
  return batch;
}

ForwardInputFactory make_factory(uint32_t dp_size,
                                 uint32_t cp_size = 1,
                                 int64_t max_tokens_per_batch = 0) {
  ForwardInputFactoryOptions options;
  options.dp_size = dp_size;
  options.cp_size = cp_size;
  options.max_tokens_per_batch = max_tokens_per_batch;
  return ForwardInputFactory(options);
}

class ScopedGraphMode final {
 public:
  explicit ScopedGraphMode(bool enabled)
      : execution_config_(ExecutionConfig::get_instance()),
        previous_value_(execution_config_.enable_graph()) {
    execution_config_.enable_graph(enabled);
  }

  ~ScopedGraphMode() { execution_config_.enable_graph(previous_value_); }

 private:
  ExecutionConfig& execution_config_;
  bool previous_value_;
};

StaticKVLayout make_publication_layout() {
  StaticKVLayoutSpec spec;
  spec.num_slots = 64;
  spec.num_slabs = 16;
  spec.full_row_bytes = 16;
  spec.conv_row_bytes = 8;
  spec.ssm_row_bytes = 32;
  spec.checkpoint_stride = 2;
  spec.full_layer_ids = {0, 3};
  spec.linear_layer_ids = {1, 2};
  return StaticKVLayout(spec);
}

BlockManager::Options make_publication_block_options() {
  BlockManager::Options options;
  options.num_blocks(64)
      .block_size(4)
      .enable_linear_state(true)
      .linear_state_num_slots(64)
      .enable_shared_kv_cache(true)
      .shared_layout(
          std::make_shared<StaticKVLayout>(make_publication_layout()))
      .enable_prefix_cache(false);
  return options;
}

TEST(SharedKVMappingTrackerTest,
     AbandonedPreparationRepublishesUntilConsumerAcknowledges) {
  auto pool = std::make_shared<StaticKVBlockPool>(
      /*logical_capacity=*/64, make_publication_layout());
  const auto ids = pool->allocate(/*num_blocks=*/2, BlockType::KV);
  ASSERT_EQ(ids.size(), 2u);
  const std::vector<Block> blocks = {Block(ids[0], nullptr),
                                     Block(ids[1], nullptr)};
  SharedKVMappingTracker mapping_tracker;
  std::vector<int32_t> initial_rows;
  std::vector<uint64_t> initial_epochs;
  mapping_tracker.begin();
  mapping_tracker.append_rows(
      pool, BlockType::KV, blocks, &initial_rows, &initial_epochs);
  ASSERT_EQ(initial_rows.size(), 6u);
  EXPECT_EQ(initial_epochs, (std::vector<uint64_t>{1, 1}));

  std::vector<int32_t> duplicate_rows;
  mapping_tracker.append_rows(pool, BlockType::KV, blocks, &duplicate_rows);
  EXPECT_TRUE(duplicate_rows.empty());
  mapping_tracker.begin();
  std::vector<int32_t> retried_rows;
  mapping_tracker.append_rows(pool, BlockType::KV, blocks, &retried_rows);
  EXPECT_EQ(retried_rows, initial_rows);
  mapping_tracker.acknowledge();
  mapping_tracker.begin();
  std::vector<int32_t> unchanged_rows;
  mapping_tracker.append_rows(pool, BlockType::KV, blocks, &unchanged_rows);
  EXPECT_TRUE(unchanged_rows.empty());

  const auto next = pool->allocate(/*num_blocks=*/1, BlockType::KV);
  ASSERT_EQ(next.size(), 1u);
  const std::vector<Block> expanded = {
      blocks[0], blocks[1], Block(next[0], nullptr)};
  std::vector<int32_t> new_rows;
  std::vector<uint64_t> new_epochs;
  mapping_tracker.append_rows(
      pool, BlockType::KV, expanded, &new_rows, &new_epochs);
  ASSERT_EQ(new_rows.size(), 3u);
  EXPECT_EQ(new_rows[0], next[0]);
  EXPECT_EQ(new_epochs, (std::vector<uint64_t>{1}));
}

TEST(SharedKVMappingTrackerTest,
     ConsumersKeepIndependentFullAndLinearAllocationGenerations) {
  auto pool = std::make_shared<StaticKVBlockPool>(
      /*logical_capacity=*/64, make_publication_layout());
  const auto full = pool->allocate(/*num_blocks=*/1, BlockType::KV);
  const auto linear = pool->allocate(/*num_blocks=*/1, BlockType::LINEAR);
  ASSERT_EQ(full.size(), 1u);
  ASSERT_EQ(linear.size(), 1u);
  ASSERT_EQ(full[0], linear[0]);
  const std::vector<Block> full_blocks = {Block(full[0], nullptr)};
  const std::vector<Block> linear_blocks = {Block(linear[0], nullptr)};
  SharedKVMappingTracker first;
  SharedKVMappingTracker second;
  std::vector<int32_t> first_full;
  std::vector<int32_t> first_linear;
  first.append_rows(pool, BlockType::KV, full_blocks, &first_full);
  first.append_rows(pool, BlockType::LINEAR, linear_blocks, &first_linear);
  first.acknowledge();
  ASSERT_EQ(first_full.size(), 3u);
  ASSERT_EQ(first_linear.size(), 5u);

  std::vector<int32_t> second_full;
  std::vector<int32_t> second_linear;
  second.append_rows(pool, BlockType::KV, full_blocks, &second_full);
  second.append_rows(pool, BlockType::LINEAR, linear_blocks, &second_linear);
  EXPECT_EQ(second_full, first_full);
  EXPECT_EQ(second_linear, first_linear);
  second.acknowledge();

  pool->release(full[0], BlockType::KV);
  pool->release(linear[0], BlockType::LINEAR);
  const auto reused_full = pool->allocate(/*num_blocks=*/1, BlockType::KV);
  const auto reused_linear =
      pool->allocate(/*num_blocks=*/1, BlockType::LINEAR);
  ASSERT_EQ(reused_full, full);
  ASSERT_EQ(reused_linear, linear);
  std::vector<int32_t> reused_full_rows;
  std::vector<int32_t> reused_linear_rows;
  std::vector<uint64_t> reused_full_epochs;
  first.begin();
  first.append_rows(
      pool, BlockType::KV, full_blocks, &reused_full_rows, &reused_full_epochs);
  first.append_rows(
      pool, BlockType::LINEAR, linear_blocks, &reused_linear_rows);
  EXPECT_EQ(reused_full_rows.size(), 3u);
  EXPECT_EQ(reused_full_epochs, (std::vector<uint64_t>{2}));
  EXPECT_EQ(reused_linear_rows.size(), 5u);

  first.acknowledge();
  first.reset();
  reused_full_rows.clear();
  first.append_rows(pool, BlockType::KV, full_blocks, &reused_full_rows);
  EXPECT_EQ(reused_full_rows.size(), 3u);
  first.acknowledge();
  auto replacement_pool = std::make_shared<StaticKVBlockPool>(
      /*logical_capacity=*/64, make_publication_layout());
  const auto replacement_full =
      replacement_pool->allocate(/*num_blocks=*/1, BlockType::KV);
  ASSERT_EQ(replacement_full, full);
  reused_full_rows.clear();
  first.append_rows(
      replacement_pool, BlockType::KV, full_blocks, &reused_full_rows);
  EXPECT_EQ(reused_full_rows.size(), 3u);
}

template <typename Mode>
class ForwardInputFactoryTypedTest : public ::testing::Test {
 protected:
  using Input = ForwardInput;
  using FactoryOptions = ForwardInputFactoryOptions;

  void create_inputs(ForwardInputFactory& factory,
                     BatchGroup& batches,
                     const ModelArgs& args,
                     std::vector<Input>& inputs) {
    factory.create_inputs(batches, args, inputs);
    ASSERT_EQ(inputs.size(), batches.size());
    for (const auto& input : inputs) {
      EXPECT_EQ(input.uses_vlm_transport(), Mode::value);
      proto::PackedForwardInput packed;
      ASSERT_TRUE(input.to_packed_proto(&packed));
      Input lazy;
      ASSERT_TRUE(lazy.from_packed_proto(packed));
      const Input decoded =
          lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
      EXPECT_EQ(decoded.input_params.embedding.full_block_slot_rows,
                input.input_params.embedding.full_block_slot_rows);
      EXPECT_EQ(decoded.input_params.embedding.full_block_lease_epochs,
                input.input_params.embedding.full_block_lease_epochs);
      EXPECT_EQ(decoded.input_params.embedding.linear_state_slot_rows,
                input.input_params.embedding.linear_state_slot_rows);
    }
  }
};

using InputFactories = ::testing::Types<std::false_type, std::true_type>;
TYPED_TEST_SUITE(ForwardInputFactoryTypedTest, InputFactories);

TYPED_TEST(ForwardInputFactoryTypedTest,
           OptionalMetadataFollowsIndependentInstancePolicies) {
  using Factory = ForwardInputFactory;
  using Input = typename TestFixture::Input;
  EPLBConfig& eplb_config = EPLBConfig::get_instance();
  ServiceConfig& service_config = ServiceConfig::get_instance();
  const bool previous_eplb = eplb_config.enable_eplb();
  const bool previous_json = service_config.enable_json_object_output();
  ScopeGuard restore_config([&] {
    eplb_config.enable_eplb(previous_eplb);
    service_config.enable_json_object_output(previous_json);
  });
  auto grammar = std::make_shared<const JsonObjectGrammar>(
      std::vector<std::string>{"{", "}", ""}, std::unordered_set<int32_t>{2});

  for (const bool enable_json : {false, true}) {
    for (const bool enable_eplb : {false, true}) {
      SCOPED_TRACE(enable_json);
      SCOPED_TRACE(enable_eplb);
      service_config.enable_json_object_output(!enable_json);
      eplb_config.enable_eplb(!enable_eplb);
      ForwardInputFactoryOptions options;
      options.input_options.use_vlm_transport = TypeParam::value;
      options.dp_size = 2;
      options.input_options.enable_json_object_output = enable_json;
      options.input_options.build_eplb_decode_token_mask = enable_eplb;
      Factory factory(options);
      for (const bool global_enabled : {false, true}) {
        SCOPED_TRACE(global_enabled);
        service_config.enable_json_object_output(global_enabled);
        eplb_config.enable_eplb(global_enabled);
        BlockManager::Options block_options;
        block_options.num_blocks(8).block_size(4).enable_prefix_cache(false);
        BlockManagerImpl manager(block_options);
        Sequence prefill =
            make_sequence({10, 11}, "json", /*is_graph_warmup=*/false, grammar);
        Sequence decode = make_sequence({20, 21}, "plain");
        add_kv_block(&prefill, &manager);
        add_kv_block(&decode, &manager);
        decode.kv_state().set_kv_cache_tokens_num(2);
        decode.append_token(Token(/*id=*/22));
        BatchGroup batches(2);
        batches[0].add(&prefill);
        batches[0].add(&decode);
        std::vector<Input> inputs;
        factory.create_inputs(batches, ModelArgs(), inputs);
        ASSERT_EQ(inputs.size(), 2u);
        const Input& input = inputs[0];
        ASSERT_TRUE(input.input_params.meta.batch_forward_type.is_mixed());
        EXPECT_EQ(input.sample_sequence_ids,
                  (std::vector<std::string>{prefill.sample_sequence_id(),
                                            decode.sample_sequence_id()}));
        EXPECT_EQ(input.sampling_params.filter_bitmask().defined(),
                  enable_json);
        EXPECT_EQ(input.json_object_states.size(), enable_json ? 2u : 0u);
        EXPECT_EQ(input.json_object_state_snapshots.size(),
                  enable_json ? 2u : 0u);
        const auto& mask = input.input_params.expert.eplb_decode_token_mask;
        EXPECT_EQ(mask.defined(), enable_eplb);
        if (enable_eplb) {
          EXPECT_TRUE(torch::equal(mask.cpu(),
                                   torch::tensor({false, false, true},
                                                 torch::TensorOptions()
                                                     .dtype(torch::kBool)
                                                     .device(torch::kCPU))));
        }
        proto::PackedForwardInput packed;
        ASSERT_TRUE(input.to_packed_proto(&packed));
        Input lazy;
        ASSERT_TRUE(lazy.from_packed_proto(packed));
        const Input decoded =
            lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
        EXPECT_EQ(decoded.json_object_state_snapshots.size(),
                  input.json_object_state_snapshots.size());
        const auto& decoded_mask =
            decoded.input_params.expert.eplb_decode_token_mask;
        EXPECT_EQ(decoded_mask.defined(), enable_eplb);
        if (enable_eplb) {
          EXPECT_TRUE(torch::equal(decoded_mask.cpu(), mask.cpu()));
        }
      }
    }
  }
}

TYPED_TEST(ForwardInputFactoryTypedTest,
           ExecutionBatchFollowsInstancePolicyDespiteGlobalModelChanges) {
  using Factory = ForwardInputFactory;
  using Input = typename TestFixture::Input;
  ModelConfig& model_config = ModelConfig::get_instance();
  const std::string previous_model_impl = model_config.model_impl();
  ScopeGuard restore_model_impl(
      [&] { model_config.model_impl(previous_model_impl); });
  ForwardInputFactoryOptions python_options;
  python_options.input_options.use_vlm_transport = TypeParam::value;
  python_options.dp_size = 2;
  python_options.input_options.build_execution_batch = true;
  Factory python_factory(python_options);
  ForwardInputFactoryOptions native_options;
  native_options.input_options.use_vlm_transport = TypeParam::value;
  native_options.dp_size = 2;
  Factory native_factory(native_options);

  for (const std::string model_impl : {"cpp", "python"}) {
    SCOPED_TRACE(model_impl);
    model_config.model_impl(model_impl);
    for (const bool build_execution_batch : {false, true}) {
      SCOPED_TRACE(build_execution_batch);
      BlockManager::Options block_options;
      block_options.num_blocks(8).block_size(4).enable_prefix_cache(false);
      BlockManagerImpl manager(block_options);
      Sequence sequence = make_sequence({1, 2, 3}, "decode");
      sequence.add_blocks(BlockType::KV, manager.allocate(/*num_blocks=*/1));
      sequence.kv_state().set_kv_cache_tokens_num(3);
      sequence.append_token(Token(/*id=*/4));
      BatchGroup batches(2);
      batches[0].add(&sequence);
      Factory& factory =
          build_execution_batch ? python_factory : native_factory;
      std::vector<Input> inputs;
      factory.create_inputs(batches, ModelArgs(), inputs);
      ASSERT_EQ(inputs.size(), 2u);
      const auto& batch = inputs[0].input_params.meta.is_prefilling_;
      EXPECT_EQ(batch.has_value(), build_execution_batch);
      if (batch) {
        EXPECT_EQ(*batch, (std::vector<uint8_t>{0}));
      }
    }
  }
}

TYPED_TEST(ForwardInputFactoryTypedTest,
           KvTransferUsesInstanceShardWidthForFlatAndGroupedCaches) {
  using Factory = ForwardInputFactory;
  using Input = typename TestFixture::Input;
  ParallelConfig& global_config = ParallelConfig::get_instance();
  const int32_t previous_cp_size = global_config.cp_size();
  const int32_t previous_kv_split_size = global_config.kv_split_size();
  ScopeGuard restore_config([&] {
    global_config.cp_size(previous_cp_size)
        .kv_split_size(previous_kv_split_size);
  });

  for (const BlockType block_type : {BlockType::KV, BlockType::C4}) {
    SCOPED_TRACE(static_cast<int32_t>(block_type));
    for (const int32_t kv_split_size : {0, 1, 2}) {
      SCOPED_TRACE(kv_split_size);
      for (const bool rank_local_mapping : {false, true}) {
        SCOPED_TRACE(rank_local_mapping);
        global_config.cp_size(4).kv_split_size(0);
        ForwardInputFactoryOptions factory_options;
        factory_options.input_options.use_vlm_transport = TypeParam::value;
        factory_options.cp_size = 2;
        factory_options.input_options.kv_split_size = kv_split_size;
        Factory factory(factory_options);
        global_config.cp_size(3).kv_split_size(3);

        BlockManager::Options block_options;
        block_options.num_blocks(8).block_size(4).enable_prefix_cache(false);
        BlockManagerImpl manager(block_options);
        Sequence sequence = make_sequence({1, 2, 3, 4, 5, 6, 7, 8}, "transfer");
        sequence.add_blocks(block_type, manager.allocate(2));
        EXPECT_EQ(sequence.kv_state().has_multi_block_export(),
                  block_type == BlockType::C4);
        TransferKVInfo transfer_info;
        transfer_info.request_id = sequence.request_id();
        transfer_info.rank_local_mapping = rank_local_mapping;
        KVTransferMapping mapping;
        mapping.group_id = cache_group_id(block_type);
        mapping.remote_ids = {100, 101, 102, 103, 104, 105, 106, 107};
        transfer_info.mappings.emplace_back(std::move(mapping));
        sequence.kv_state().start_pd_send(std::move(transfer_info));

        const bool split_remote_blocks =
            !rank_local_mapping && kv_split_size != 1;
        const std::vector<uint64_t> first_remote_ids =
            split_remote_blocks ? std::vector<uint64_t>{100, 101}
                                : std::vector<uint64_t>{100};
        const std::vector<uint64_t> second_remote_ids =
            split_remote_blocks ? std::vector<uint64_t>{102, 103}
                                : std::vector<uint64_t>{101};
        const auto local_blocks = sequence.kv_state().blocks(block_type);
        std::vector<Input> inputs;
        SchedulerTaskQueue scheduler_tasks;
        auto connector = PDConnector::create(scheduler_tasks,
                                             /*cache=*/nullptr,
                                             /*transport=*/nullptr,
                                             /*transfer_mode=*/"PUSH");
        const int32_t connector_split_size =
            kv_split_size == 0 ? 2 : kv_split_size;
        for (size_t chunk_index = 0; chunk_index < 2; ++chunk_index) {
          BatchGroup chunk(1);
          chunk[0].add(&sequence, /*allowed_max_token=*/4);
          connector->bind_batch(chunk, connector_split_size);
          factory.create_inputs(chunk, ModelArgs(), inputs);
          ASSERT_EQ(inputs.size(), 1u);
          ASSERT_EQ(inputs[0].transfer_kv_infos.size(), 1u);
          const auto& mappings = inputs[0].transfer_kv_infos[0].mappings;
          ASSERT_EQ(mappings.size(), 1u);
          EXPECT_EQ(mappings[0].local_ids,
                    std::vector<uint64_t>{
                        static_cast<uint64_t>(local_blocks[chunk_index].id())});
          EXPECT_EQ(mappings[0].remote_ids,
                    chunk_index == 0 ? first_remote_ids : second_remote_ids);
          if (chunk_index == 0) {
            chunk[0].process_sample_output(
                RawForwardOutput{},
                /*action=*/BatchOutputAction::IMMEDIATE);
            scheduler_tasks.run_ready();
            global_config.cp_size(/*value=*/1).kv_split_size(/*value=*/4);
          }
        }
      }
    }
  }
}

TYPED_TEST(ForwardInputFactoryTypedTest,
           SharedMappingsRequireAcknowledgmentAndResetWithWorkerStorage) {
  using Factory = ForwardInputFactory;
  using Input = typename TestFixture::Input;
  using FactoryOptions = typename TestFixture::FactoryOptions;
  const auto options = make_publication_block_options();
  CompositeBlockManager manager(build_composite_partitions(options), options);
  Sequence sequence = make_sequence({1, 2, 3}, "shared");
  sequence.add_blocks(
      /*type=*/BlockType::KV,
      manager.leaf_of(/*type=*/BlockType::KV)->allocate(/*num_blocks=*/1));
  sequence.add_blocks(
      /*type=*/BlockType::LINEAR,
      manager.leaf_of(/*type=*/BlockType::LINEAR)->allocate(/*num_blocks=*/1));
  ModelArgs args;
  args.layer_types({"full_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"});
  FactoryOptions factory_options;
  factory_options.input_options.use_vlm_transport = TypeParam::value;
  factory_options.enable_shared_kv_cache_deltas = true;
  Factory factory(factory_options);
  std::vector<Input> inputs;
  auto prepare = [&](Factory& selected_factory) {
    sequence.kv_state().set_kv_cache_tokens_num(0);
    BatchGroup batches(1);
    batches[0].add(&sequence);
    this->create_inputs(selected_factory, batches, args, inputs);
  };
  prepare(factory);
  ASSERT_EQ(inputs.size(), 1u);
  const auto full_rows = inputs[0].input_params.embedding.full_block_slot_rows;
  const auto linear_rows =
      inputs[0].input_params.embedding.linear_state_slot_rows;
  ASSERT_EQ(full_rows.size(), 3u);
  ASSERT_EQ(linear_rows.size(), 5u);
  const auto& attention = inputs[0].input_params.attention;
  ASSERT_TRUE(attention.host.shared_full_block_table.defined());
  EXPECT_EQ(attention.host.block_tables.template item<int32_t>(), full_rows[0]);
  EXPECT_EQ(attention.host.shared_full_block_table.template item<int32_t>(),
            full_rows[1]);
  EXPECT_EQ(
      tensor_to_vector<int32_t>(attention.host.shared_full_slot_mapping),
      std::vector<int32_t>(
          {full_rows[1] * 4, full_rows[1] * 4 + 1, full_rows[1] * 4 + 2}));
  const torch::Tensor final_table =
      attention.host.shared_full_block_table.clone();
  const torch::Tensor final_slots =
      attention.host.shared_full_slot_mapping.clone();
  prepare(factory);
  EXPECT_EQ(inputs[0].input_params.embedding.full_block_slot_rows, full_rows);
  EXPECT_EQ(inputs[0].input_params.embedding.linear_state_slot_rows,
            linear_rows);
  factory.acknowledge_shared_kv_cache();
  prepare(factory);
  EXPECT_TRUE(inputs[0].input_params.embedding.full_block_slot_rows.empty());
  EXPECT_TRUE(inputs[0].input_params.embedding.full_block_lease_epochs.empty());
  EXPECT_TRUE(inputs[0].input_params.embedding.linear_state_slot_rows.empty());
  EXPECT_TRUE(torch::equal(
      inputs[0].input_params.attention.host.shared_full_block_table,
      final_table));
  EXPECT_TRUE(torch::equal(
      inputs[0].input_params.attention.host.shared_full_slot_mapping,
      final_slots));
  const ForwardInput draft = make_llm_draft_input(inputs[0]);
  EXPECT_FALSE(
      draft.input_params.attention.host.shared_full_block_table.defined());
  EXPECT_FALSE(
      draft.input_params.attention.device.shared_full_block_table.defined());
  EXPECT_FALSE(
      draft.input_params.attention.host.shared_full_slot_mapping.defined());
  EXPECT_FALSE(
      draft.input_params.attention.device.shared_full_slot_mapping.defined());
  EXPECT_TRUE(torch::equal(draft.input_params.attention.host.block_tables,
                           inputs[0].input_params.attention.host.block_tables));
  const ForwardInput shared_draft =
      make_llm_draft_input(inputs[0], /*shared_full_cache=*/true);
  EXPECT_TRUE(torch::equal(
      shared_draft.input_params.attention.host.shared_full_block_table,
      final_table));
  EXPECT_TRUE(torch::equal(
      shared_draft.input_params.attention.host.shared_full_slot_mapping,
      final_slots));
  EXPECT_TRUE(shared_draft.input_params.embedding.linear_state_ids.empty());
  factory.acknowledge_shared_kv_cache();
  factory.reset_shared_kv_mapping_tracker();
  prepare(factory);
  EXPECT_EQ(inputs[0].input_params.embedding.full_block_slot_rows, full_rows);
  EXPECT_EQ(inputs[0].input_params.embedding.linear_state_slot_rows,
            linear_rows);

  FactoryOptions snapshot_options;
  snapshot_options.input_options.use_vlm_transport = TypeParam::value;
  Factory snapshot_factory(snapshot_options);
  prepare(snapshot_factory);
  EXPECT_EQ(inputs[0].input_params.embedding.full_block_slot_rows, full_rows);
  snapshot_factory.acknowledge_shared_kv_cache();
  prepare(snapshot_factory);
  EXPECT_EQ(inputs[0].input_params.embedding.full_block_slot_rows, full_rows);
  EXPECT_EQ(inputs[0].input_params.embedding.linear_state_slot_rows,
            linear_rows);
}

TYPED_TEST(ForwardInputFactoryTypedTest,
           SharedMappingAcknowledgmentKeepsDpAndEmptyRankCursorsIndependent) {
  ScopedGraphMode graph_mode(true);
  using Factory = ForwardInputFactory;
  using Input = typename TestFixture::Input;
  using FactoryOptions = typename TestFixture::FactoryOptions;
  const auto options = make_publication_block_options();
  CompositeBlockManager first_manager(build_composite_partitions(options),
                                      options);
  CompositeBlockManager second_manager(build_composite_partitions(options),
                                       options);
  Sequence first = make_sequence({1, 2, 3}, "first");
  Sequence second = make_sequence({4, 5, 6}, "second");
  first.add_blocks(BlockType::KV,
                   first_manager.leaf_of(/*type=*/BlockType::KV)
                       ->allocate(/*num_blocks=*/1));
  first.add_blocks(BlockType::LINEAR,
                   first_manager.leaf_of(/*type=*/BlockType::LINEAR)
                       ->allocate(/*num_blocks=*/1));
  second.add_blocks(BlockType::KV,
                    second_manager.leaf_of(/*type=*/BlockType::KV)
                        ->allocate(/*num_blocks=*/1));
  second.add_blocks(BlockType::LINEAR,
                    second_manager.leaf_of(/*type=*/BlockType::LINEAR)
                        ->allocate(/*num_blocks=*/1));
  ModelArgs args;
  args.layer_types({"full_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"});
  FactoryOptions factory_options;
  factory_options.input_options.use_vlm_transport = TypeParam::value;
  factory_options.dp_size = 2;
  if constexpr (!TypeParam::value) {
    factory_options.cp_size = 2;
  }
  factory_options.enable_shared_kv_cache_deltas = true;
  Factory factory(factory_options);
  std::vector<Input> inputs;
  auto prepare = [&](bool include_first, bool include_second) {
    first.kv_state().set_kv_cache_tokens_num(0);
    second.kv_state().set_kv_cache_tokens_num(0);
    BatchGroup batches(2);
    if (include_first) {
      batches[0].add(&first);
    }
    if (include_second) {
      batches[1].add(&second);
    }
    this->create_inputs(factory, batches, args, inputs);
  };
  prepare(/*include_first=*/true, /*include_second=*/true);
  ASSERT_EQ(inputs.size(), 2u);
  EXPECT_EQ(inputs[0].input_params.embedding.full_block_slot_rows.size(), 3u);
  EXPECT_EQ(inputs[1].input_params.embedding.full_block_slot_rows.size(), 3u);
  EXPECT_EQ(inputs[0].input_params.embedding.linear_state_slot_rows.size(), 5u);
  EXPECT_EQ(inputs[1].input_params.embedding.linear_state_slot_rows.size(), 5u);
  factory.acknowledge_shared_kv_cache();
  prepare(/*include_first=*/true, /*include_second=*/true);
  EXPECT_TRUE(inputs[0].input_params.embedding.full_block_slot_rows.empty());
  EXPECT_TRUE(inputs[1].input_params.embedding.full_block_slot_rows.empty());
  factory.acknowledge_shared_kv_cache();

  factory.reset_shared_kv_mapping_tracker();
  prepare(/*include_first=*/false, /*include_second=*/true);
  EXPECT_TRUE(inputs[0].input_params.embedding.full_block_slot_rows.empty());
  EXPECT_EQ(inputs[1].input_params.embedding.full_block_slot_rows.size(), 3u);
  factory.acknowledge_shared_kv_cache();
  prepare(/*include_first=*/true, /*include_second=*/true);
  EXPECT_EQ(inputs[0].input_params.embedding.full_block_slot_rows.size(), 3u);
  EXPECT_EQ(inputs[0].input_params.embedding.linear_state_slot_rows.size(), 5u);
  EXPECT_TRUE(inputs[1].input_params.embedding.full_block_slot_rows.empty());
  EXPECT_TRUE(inputs[1].input_params.embedding.linear_state_slot_rows.empty());
}

TEST(ForwardInputFactoryTest, AggregatesDpMetadataAndMixedForwardTypes) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl prefill_manager(manager_options);
  BlockManagerImpl decode_manager(manager_options);

  Sequence prefill = make_sequence({1, 2, 3}, "prefill");
  add_kv_block(&prefill, &prefill_manager);
  Sequence decode = make_sequence({4, 5}, "decode");
  add_kv_block(&decode, &decode_manager);
  decode.kv_state().set_kv_cache_tokens_num(2);
  decode.append_token(Token(6));

  BatchGroup batches(2);
  batches[0] = make_batch(&prefill);
  batches[1] = make_batch(&decode);

  auto factory = make_factory(/*dp_size=*/2);
  std::vector<ForwardInput> inputs;
  factory.create_inputs(batches, ModelArgs(), inputs);

  ASSERT_EQ(inputs.size(), 2u);
  EXPECT_EQ(inputs[0].input_params.parallel.dp_global_token_nums,
            (std::vector<int32_t>{3, 1}));
  for (const auto& input : inputs) {
    EXPECT_EQ(input.input_params.parallel.dp_global_token_nums,
              (std::vector<int32_t>{3, 1}));
    EXPECT_EQ(input.input_params.parallel.dp_global_sequence_nums,
              (std::vector<int32_t>{1, 1}));
    EXPECT_EQ(input.input_params.parallel.raw_dp_global_token_nums,
              (std::vector<int32_t>{3, 1}));
  }
  EXPECT_TRUE(inputs[0].input_params.meta.batch_forward_type.is_prefill());
  EXPECT_TRUE(inputs[1].input_params.meta.batch_forward_type.is_decode());
}

TEST(ForwardInputFactoryTest, DpMetadataIsIndependentAcrossRanksAndCalls) {
  ScopedGraphMode graph_mode(/*enabled=*/false);
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(manager_options);

  Sequence first = make_sequence({10, 11}, "first");
  Sequence second =
      make_sequence(/*token_ids=*/{20, 21, 22}, /*request_id=*/"second");
  add_kv_block(&first, &manager);
  add_kv_block(&second, &manager);

  BatchGroup batches(3);
  batches[0] = make_batch(&first);
  batches[1] = make_batch(&second);
  auto factory = make_factory(/*dp_size=*/3);
  std::vector<ForwardInput> inputs;
  factory.create_inputs(batches, ModelArgs(), inputs);

  ASSERT_EQ(inputs.size(), 3u);
  const std::vector<int32_t> token_counts = {2, 3, 0};
  const std::vector<int32_t> sequence_counts = {1, 1, 0};
  const std::vector<int32_t> is_decode = {0, 0, 0};
  const std::vector<uint64_t> generations = {1, 1, 0};
  const std::vector<int32_t> json_active = {0, 0, 0};
  for (const auto& input : inputs) {
    const auto& parallel = input.input_params.parallel;
    EXPECT_EQ(parallel.dp_global_token_nums, token_counts);
    EXPECT_EQ(parallel.raw_dp_global_token_nums, token_counts);
    EXPECT_EQ(parallel.dp_global_sequence_nums, sequence_counts);
    EXPECT_EQ(parallel.dp_global_kv_max_seq_lens, token_counts);
    EXPECT_EQ(parallel.dp_is_decode, is_decode);
    EXPECT_EQ(parallel.dp_global_batch_generations, generations);
    EXPECT_EQ(parallel.dp_global_json_object_active, json_active);
  }

  auto& last_parallel = inputs.back().input_params.parallel;
  ASSERT_EQ(last_parallel.dp_global_token_nums.size(), 3u);
  ASSERT_EQ(last_parallel.raw_dp_global_token_nums.size(), 3u);
  ASSERT_EQ(last_parallel.dp_global_sequence_nums.size(), 3u);
  ASSERT_EQ(last_parallel.dp_global_kv_max_seq_lens.size(), 3u);
  ASSERT_EQ(last_parallel.dp_is_decode.size(), 3u);
  ASSERT_EQ(last_parallel.dp_global_batch_generations.size(), 3u);
  ASSERT_EQ(last_parallel.dp_global_json_object_active.size(), 3u);
  last_parallel.dp_global_token_nums[0] = 9;
  EXPECT_EQ(last_parallel.raw_dp_global_token_nums, token_counts);
  last_parallel.raw_dp_global_token_nums[1] = 8;
  EXPECT_EQ(last_parallel.dp_global_token_nums,
            (std::vector<int32_t>{9, 3, 0}));
  last_parallel.dp_global_sequence_nums[0] = 7;
  last_parallel.dp_global_kv_max_seq_lens[1] = 6;
  last_parallel.dp_is_decode[2] = 1;
  last_parallel.dp_global_batch_generations[0] = 99;
  last_parallel.dp_global_json_object_active[1] = 1;

  auto expect_first_rank_metadata = [&] {
    const auto& parallel = inputs.front().input_params.parallel;
    EXPECT_EQ(parallel.dp_global_token_nums, token_counts);
    EXPECT_EQ(parallel.raw_dp_global_token_nums, token_counts);
    EXPECT_EQ(parallel.dp_global_sequence_nums, sequence_counts);
    EXPECT_EQ(parallel.dp_global_kv_max_seq_lens, token_counts);
    EXPECT_EQ(parallel.dp_is_decode, is_decode);
    EXPECT_EQ(parallel.dp_global_batch_generations, generations);
    EXPECT_EQ(parallel.dp_global_json_object_active, json_active);
  };
  expect_first_rank_metadata();

  BatchGroup empty_batches(3);
  std::vector<ForwardInput> next_inputs;
  factory.create_inputs(empty_batches, ModelArgs(), next_inputs);
  ASSERT_EQ(next_inputs.size(), 3u);
  for (const auto& input : next_inputs) {
    const auto& parallel = input.input_params.parallel;
    EXPECT_EQ(parallel.dp_global_token_nums, is_decode);
    EXPECT_EQ(parallel.raw_dp_global_token_nums, is_decode);
    EXPECT_EQ(parallel.dp_global_sequence_nums, is_decode);
    EXPECT_EQ(parallel.dp_global_kv_max_seq_lens, is_decode);
    EXPECT_EQ(parallel.dp_is_decode, is_decode);
    EXPECT_EQ(parallel.dp_global_batch_generations,
              (std::vector<uint64_t>{2, 2, 0}));
    EXPECT_EQ(parallel.dp_global_json_object_active, json_active);
  }
  expect_first_rank_metadata();
  EXPECT_EQ(last_parallel.dp_global_token_nums,
            (std::vector<int32_t>{9, 3, 0}));
  EXPECT_EQ(last_parallel.raw_dp_global_token_nums,
            (std::vector<int32_t>{2, 8, 0}));
  EXPECT_EQ(last_parallel.dp_global_sequence_nums,
            (std::vector<int32_t>{7, 1, 0}));
  EXPECT_EQ(last_parallel.dp_global_kv_max_seq_lens,
            (std::vector<int32_t>{2, 6, 0}));
  EXPECT_EQ(last_parallel.dp_is_decode, (std::vector<int32_t>{0, 0, 1}));
  EXPECT_EQ(last_parallel.dp_global_batch_generations,
            (std::vector<uint64_t>{99, 1, 0}));
  EXPECT_EQ(last_parallel.dp_global_json_object_active,
            (std::vector<int32_t>{0, 1, 0}));
}

TEST(ForwardInputFactoryTest, EmptyRanksUseInstanceGraphDecodeOption) {
  for (const bool enable_graph : {false, true}) {
    SCOPED_TRACE(enable_graph);
    for (const bool is_decode : {false, true}) {
      SCOPED_TRACE(is_decode);
      ScopedGraphMode graph_mode(/*enabled=*/!enable_graph);
      BlockManager::Options manager_options;
      manager_options.num_blocks(8).block_size(4);
      BlockManagerImpl manager(manager_options);
      Sequence sequence = make_sequence({1, 2}, "request");
      add_kv_block(&sequence, &manager);
      if (is_decode) {
        sequence.kv_state().set_kv_cache_tokens_num(2);
        sequence.append_token(Token(3));
      }
      BatchGroup batches(2);
      batches[0] = make_batch(&sequence);
      ForwardInputFactoryOptions options;
      options.dp_size = 2;
      options.enable_graph = enable_graph;
      ForwardInputFactory factory(options);
      options.enable_graph = !enable_graph;
      std::vector<ForwardInput> inputs;
      factory.create_inputs(batches, ModelArgs(), inputs);

      ASSERT_EQ(inputs.size(), 2u);
      for (const auto& input : inputs) {
        EXPECT_EQ(input.input_params.parallel.dp_global_token_nums,
                  (std::vector<int32_t>{is_decode ? 1 : 2, 0}));
        EXPECT_EQ(input.input_params.parallel.dp_is_decode,
                  (std::vector<int32_t>{is_decode ? 1 : 0,
                                        enable_graph && is_decode ? 1 : 0}));
      }
      EXPECT_EQ(inputs[1].input_params.meta.batch_forward_type.is_decode(),
                is_decode);
    }
  }
}

TEST(ForwardInputFactoryTest, GraphDecodeIncludesThreeIdleRanks) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(manager_options);
  Sequence sequence = make_sequence({1, 2}, "request");
  add_kv_block(&sequence, &manager);
  sequence.kv_state().set_kv_cache_tokens_num(2);
  sequence.append_token(Token(3));
  BatchGroup batches(4);
  batches[0] = make_batch(&sequence);

  ForwardInputFactoryOptions options;
  options.dp_size = 4;
  options.enable_graph = true;
  ForwardInputFactory factory(options);
  std::vector<ForwardInput> inputs;
  factory.create_inputs(batches, ModelArgs(), inputs);

  ASSERT_EQ(inputs.size(), 4u);
  for (const auto& input : inputs) {
    EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_decode());
    EXPECT_EQ(input.input_params.parallel.dp_is_decode,
              (std::vector<int32_t>{1, 1, 1, 1}));
    EXPECT_EQ(input.input_params.parallel.dp_global_token_nums,
              (std::vector<int32_t>{1, 0, 0, 0}));
  }
}

TEST(ForwardInputFactoryTest, PropagatesGraphWarmupAndHandlesAllEmptyGroup) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(manager_options);
  Sequence warmup = make_sequence({1, 2}, "warmup", /*is_graph_warmup=*/true);
  add_kv_block(&warmup, &manager);

  BatchGroup warmup_batches(2);
  warmup_batches[0] = make_batch(&warmup);
  auto factory = make_factory(/*dp_size=*/2);
  std::vector<ForwardInput> warmup_inputs;
  const bool warmup_is_graph_warmup =
      factory.create_inputs(warmup_batches, ModelArgs(), warmup_inputs);
  EXPECT_TRUE(warmup_is_graph_warmup);
  for (const auto& input : warmup_inputs) {
    EXPECT_TRUE(input.input_params.meta.is_graph_warmup);
  }

  BatchGroup empty_batches(2);
  std::vector<ForwardInput> empty_inputs;
  const bool empty_is_graph_warmup =
      factory.create_inputs(empty_batches, ModelArgs(), empty_inputs);
  EXPECT_FALSE(empty_is_graph_warmup);
  EXPECT_EQ(empty_inputs[0].input_params.parallel.dp_global_token_nums,
            (std::vector<int32_t>{0, 0}));
  for (const auto& input : empty_inputs) {
    EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_empty());
    EXPECT_TRUE(input.input_params.parallel.dp_is_decode.empty() ||
                input.input_params.parallel.dp_is_decode ==
                    (std::vector<int32_t>{0, 0}));
  }
}

TEST(ForwardInputFactoryTest, KeepsOneInputPerDpRankForContextParallelism) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl first_manager(manager_options);
  BlockManagerImpl second_manager(manager_options);
  Sequence first = make_sequence({1, 2}, "first");
  Sequence second = make_sequence({3, 4}, "second");
  add_kv_block(&first, &first_manager);
  add_kv_block(&second, &second_manager);

  BatchGroup batches(2);
  batches[0] = make_batch(&first);
  batches[1] = make_batch(&second);
  auto factory = make_factory(/*dp_size=*/2, /*cp_size=*/3);
  std::vector<ForwardInput> inputs;
  factory.create_inputs(batches, ModelArgs(), inputs);

  ASSERT_EQ(inputs.size(), 2u);
  EXPECT_EQ(inputs[0].input_params.meta.num_sequences, 1);
  EXPECT_EQ(inputs[1].input_params.meta.num_sequences, 1);
}

TYPED_TEST(ForwardInputFactoryTypedTest, EnforcesDeepseekV4BatchTokenBudget) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(manager_options);
  Sequence sequence = make_sequence({1, 2, 3}, "dsv4");
  add_kv_block(&sequence, &manager);
  BatchGroup batches(1);
  batches[0] = make_batch(&sequence);

  ModelArgs args;
  args.model_type("deepseek_v4");
  using Factory = ForwardInputFactory;
  using Input = typename TestFixture::Input;
  ForwardInputFactoryOptions options;
  options.input_options.use_vlm_transport = TypeParam::value;
  options.max_tokens_per_batch = 3;
  Factory factory(options);
  std::vector<Input> inputs;
  factory.create_inputs(batches, args, inputs);
  ASSERT_EQ(inputs[0].input_params.parallel.dp_global_token_nums,
            (std::vector<int32_t>{3}));
  EXPECT_EQ(inputs[0].host_token_ids().numel(), 3);
}

TEST(ForwardInputFactoryTest, PreparationAdvancesSequenceKvCursor) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(8).block_size(4);
  BlockManagerImpl manager(manager_options);
  Sequence sequence = make_sequence({1, 2, 3}, "cursor");
  add_kv_block(&sequence, &manager);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);

  BatchGroup batches(1);
  batches[0] = make_batch(&sequence);
  auto factory = make_factory(/*dp_size=*/1);
  std::vector<ForwardInput> inputs;
  factory.create_inputs(batches, ModelArgs(), inputs);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 3u);
}

TEST(ForwardInputFactoryTest, TracksPerDpBatchGenerationsAndGlobalJsonState) {
  BlockManager::Options manager_options;
  manager_options.num_blocks(16).block_size(16).enable_prefix_cache(false);
  BlockManagerImpl manager(manager_options);

  auto grammar = std::make_shared<const JsonObjectGrammar>(
      std::vector<std::string>{"{", " ", "}", ""},
      std::unordered_set<int32_t>{3});
  Sequence seq_a = make_sequence({1, 2}, "req-a");
  Sequence seq_b = make_sequence({3, 4}, "req-b");
  Sequence seq_c = make_sequence({5, 6}, "req-c");
  Sequence seq_json =
      make_sequence({7, 8}, "req-json", /*is_graph_warmup=*/false, grammar);
  for (Sequence* seq : {&seq_a, &seq_b, &seq_c, &seq_json}) {
    add_kv_block(seq, &manager);
    seq->kv_state().set_kv_cache_tokens_num(2);
  }

  ForwardInputFactoryOptions options;
  options.dp_size = 2;
  options.input_options.enable_json_object_output = true;
  ForwardInputFactory factory(options);

  auto run_step = [&](std::vector<Sequence*> dp0,
                      std::vector<Sequence*> dp1,
                      int32_t dp0_token_id,
                      int32_t dp1_token_id = 0) {
    BatchGroup batches(2);
    for (Sequence* seq : dp0) {
      seq->append_token(Token(dp0_token_id));
      batches[0].add(seq);
    }
    for (Sequence* seq : dp1) {
      seq->append_token(Token(dp1_token_id));
      batches[1].add(seq);
    }
    std::vector<ForwardInput> inputs;
    factory.create_inputs(batches, ModelArgs(), inputs);
    return inputs;
  };

  // Step 1: DP0=[A], DP1=[] -> generations {1, 0}, json {0, 0}.
  auto inputs = run_step({&seq_a}, {}, /*dp0_token_id=*/10);
  ASSERT_EQ(inputs.size(), 2u);
  for (const auto& input : inputs) {
    EXPECT_EQ(input.input_params.parallel.dp_global_batch_generations,
              (std::vector<uint64_t>{1, 0}));
    EXPECT_EQ(input.input_params.parallel.dp_global_json_object_active,
              (std::vector<int32_t>{0, 0}));
    EXPECT_EQ(input.input_params.parallel.dp_global_kv_block_headroom,
              (std::vector<int32_t>{13, std::numeric_limits<int32_t>::max()}));
  }

  // Step 2: unchanged membership -> generations stay {1, 0}.
  inputs = run_step({&seq_a}, {}, /*dp0_token_id=*/11);
  for (const auto& input : inputs) {
    EXPECT_EQ(input.input_params.parallel.dp_global_batch_generations,
              (std::vector<uint64_t>{1, 0}));
    EXPECT_EQ(input.input_params.parallel.dp_global_json_object_active,
              (std::vector<int32_t>{0, 0}));
    EXPECT_EQ(input.input_params.parallel.dp_global_kv_block_headroom,
              (std::vector<int32_t>{12, std::numeric_limits<int32_t>::max()}));
  }

  // Step 3: DP0 adds B, DP1 adds JSON request -> generations {2, 1}, json {0,
  // 1}.
  inputs = run_step(
      {&seq_a, &seq_b}, {&seq_json}, /*dp0_token_id=*/12, /*dp1_token_id=*/0);
  for (const auto& input : inputs) {
    EXPECT_EQ(input.input_params.parallel.dp_global_batch_generations,
              (std::vector<uint64_t>{2, 1}));
    EXPECT_EQ(input.input_params.parallel.dp_global_json_object_active,
              (std::vector<int32_t>{0, 1}));
  }

  // Step 4: DP0 reorders [B, A], DP1 unchanged -> generations {3, 1}, json {0,
  // 1}.
  inputs = run_step(
      {&seq_b, &seq_a}, {&seq_json}, /*dp0_token_id=*/13, /*dp1_token_id=*/1);
  for (const auto& input : inputs) {
    EXPECT_EQ(input.input_params.parallel.dp_global_batch_generations,
              (std::vector<uint64_t>{3, 1}));
    EXPECT_EQ(input.input_params.parallel.dp_global_json_object_active,
              (std::vector<int32_t>{0, 1}));
  }

  // Step 5: DP0 swaps B -> C (same batch size 2) -> generations {4, 1}.
  inputs = run_step(
      {&seq_c, &seq_a}, {&seq_json}, /*dp0_token_id=*/14, /*dp1_token_id=*/1);
  for (const auto& input : inputs) {
    EXPECT_EQ(input.input_params.parallel.dp_global_batch_generations,
              (std::vector<uint64_t>{4, 1}));
    EXPECT_EQ(input.input_params.parallel.dp_global_json_object_active,
              (std::vector<int32_t>{0, 1}));
  }

  // Step 6: DP1 retires JSON request -> generations {4, 2}, json {0, 0}.
  inputs = run_step({&seq_c, &seq_a}, {}, /*dp0_token_id=*/15);
  for (const auto& input : inputs) {
    EXPECT_EQ(input.input_params.parallel.dp_global_batch_generations,
              (std::vector<uint64_t>{4, 2}));
    EXPECT_EQ(input.input_params.parallel.dp_global_json_object_active,
              (std::vector<int32_t>{0, 0}));
  }
}

}  // namespace
}  // namespace xllm
