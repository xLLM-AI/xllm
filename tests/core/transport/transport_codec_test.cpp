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
#include <torch/torch.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/distributed_runtime/worker_model_codec.h"
#include "core/framework/config/execution_config.h"
#include "core/kv_cache/transfer/kv_transport_codec.h"
#include "core/kv_cache/transfer/prefetch_result.h"
#include "core/runtime/forward_input_encoding.h"
#include "core/runtime/forward_params.h"
#include "core/transport/packed_forward_codec.h"
#include "core/transport/shared_memory_transport.h"
#include "core/util/tensor_codec.h"
#include "worker.pb.h"

namespace xllm {
namespace {

void expect_shared_forward_encoding(bool is_multimodal) {
  ForwardInput input(is_multimodal);
  input.token_ids = torch::arange(32768, torch::kInt32);
  input.positions = torch::tensor({0, 1}, torch::kInt32);
  proto::PackedForwardInput expected_metadata;
  butil::IOBuf expected_payload;
  ASSERT_TRUE(input.to_packed_attachment(&expected_metadata, expected_payload));
  std::string expected;
  expected_payload.copy_to(&expected);

  ForwardInputEncoding encoding;
  constexpr size_t kWorkers = 8;
  std::array<proto::PackedForwardInput, kWorkers> metadata;
  std::array<butil::IOBuf, kWorkers> payloads;
  std::array<bool, kWorkers> succeeded{};
  std::vector<std::thread> workers;
  workers.reserve(kWorkers);
  for (size_t rank = 0; rank < kWorkers; ++rank) {
    workers.emplace_back([&, rank] {
      succeeded[rank] = encoding.encode(input, &metadata[rank], payloads[rank]);
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  for (size_t rank = 0; rank < kWorkers; ++rank) {
    ASSERT_TRUE(succeeded[rank]);
    EXPECT_EQ(metadata[rank].SerializeAsString(),
              expected_metadata.SerializeAsString());
    std::string actual;
    payloads[rank].copy_to(&actual);
    EXPECT_EQ(actual, expected);
    ASSERT_EQ(payloads[rank].backing_block_num(),
              payloads[0].backing_block_num());
    for (size_t block = 0; block < payloads[0].backing_block_num(); ++block) {
      EXPECT_EQ(payloads[rank].backing_block(block).data(),
                payloads[0].backing_block(block).data());
    }
  }
}

TEST(TransportCodecTest, LlmFanoutSharesEncodedBlocksAcrossConcurrentWorkers) {
  expect_shared_forward_encoding(/*is_multimodal=*/false);
}

TEST(TransportCodecTest, VlmFanoutSharesEncodedBlocksAcrossConcurrentWorkers) {
  expect_shared_forward_encoding(/*is_multimodal=*/true);
}

TEST(TransportCodecTest, RejectsTruncatedPackedInputBuffers) {
  for (int64_t capacity = -1; capacity < static_cast<int64_t>(sizeof(uint64_t));
       ++capacity) {
    std::vector<char> bytes(capacity > 0 ? capacity : 0);
    PackedForwardCodec codec(bytes.data(), capacity);
    ForwardInput llm;
    ForwardInput vlm(/*is_multimodal=*/true);
    DiTForwardInput dit;
    EXPECT_FALSE(codec.input_read(
        llm,
        torch::Device(torch::kCPU),
        InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
    EXPECT_FALSE(codec.input_read(
        vlm,
        torch::Device(torch::kCPU),
        InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
    EXPECT_FALSE(codec.input_read(dit));
  }
  uint64_t payload_size = 1;
  PackedForwardCodec codec(&payload_size, sizeof(payload_size));
  ForwardInput llm;
  ForwardInput vlm(/*is_multimodal=*/true);
  DiTForwardInput dit;
  EXPECT_FALSE(codec.input_read(
      llm,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  EXPECT_FALSE(codec.input_read(
      vlm,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  EXPECT_FALSE(codec.input_read(dit));
}

TEST(TransportCodecTest, RejectsStructurallyTruncatedPackedInputs) {
  std::vector<char> bytes(sizeof(uint64_t) + 1);
  const uint64_t payload_size = 1;
  std::memcpy(bytes.data(), &payload_size, sizeof(payload_size));
  PackedForwardCodec codec(bytes.data(), bytes.size());
  ForwardInput llm;
  ForwardInput vlm(/*is_multimodal=*/true);
  DiTForwardInput dit;
  EXPECT_FALSE(codec.input_read(
      llm,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  EXPECT_FALSE(codec.input_read(
      vlm,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  EXPECT_FALSE(codec.input_read(dit));
}

TEST(TransportCodecTest, RejectsEncodingIntoNegativeCapacity) {
  PackedForwardCodec codec(nullptr, -1);
  EXPECT_FALSE(codec.input_write(ForwardInput{}));
  EXPECT_FALSE(codec.input_write(ForwardInput(/*is_multimodal=*/true)));
  EXPECT_FALSE(codec.input_write(DiTForwardInput{}));
}

TEST(TransportCodecTest, PackedBufferMatchesRpcPayloadWithoutShmControl) {
  ForwardInput input;
  input.token_ids = torch::arange(32, torch::kInt32);
  proto::PackedForwardInput expected;
  ASSERT_TRUE(input.to_packed_proto(&expected));
  const size_t capacity = sizeof(uint64_t) + expected.payload().size();
  std::vector<char> bytes(capacity);
  PackedForwardCodec codec(bytes.data(), static_cast<int64_t>(bytes.size()));
  ASSERT_TRUE(codec.input_write(input));
  uint64_t payload_size = 0;
  std::memcpy(&payload_size, bytes.data(), sizeof(payload_size));
  EXPECT_EQ(payload_size, expected.payload().size());
  EXPECT_EQ(std::string(bytes.data() + sizeof(payload_size), payload_size),
            expected.payload());
  EXPECT_TRUE(PackedForwardCodec::can_write_input(input, capacity));
  EXPECT_FALSE(PackedForwardCodec::can_write_input(input, capacity - 1));
  PackedForwardCodec undersized(bytes.data(),
                                static_cast<int64_t>(capacity - 1));
  EXPECT_FALSE(undersized.input_write(input));
}

TEST(TransportCodecTest, RoundTripsReplayMetadataAndRejectsPreviousSchema) {
  ForwardInput source;
  auto& replay = source.input_params.meta.swa_replay;
  replay.encoder_starts = {128, -1};
  replay.encoder_ends = {256, 0};
  replay.engram_history = {10, 11, -1, 12};
  replay.decoder_starts = {257, 384};
  source.input_params.parallel.decoder_replay_dp_token_counts = {128, 0};
  std::vector<char> bytes(65536);
  PackedForwardCodec codec(bytes.data(), bytes.size());
  ASSERT_TRUE(codec.input_write(source));
  ForwardInput decoded;
  const auto policy = InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE;
  ASSERT_TRUE(codec.input_read(decoded, torch::kCPU, policy));
  const auto& actual = decoded.input_params.meta.swa_replay;
  EXPECT_EQ(actual.encoder_starts, replay.encoder_starts);
  EXPECT_EQ(actual.encoder_ends, replay.encoder_ends);
  EXPECT_EQ(actual.engram_history, replay.engram_history);
  EXPECT_EQ(actual.decoder_starts, replay.decoder_starts);
  EXPECT_EQ(decoded.input_params.parallel.decoder_replay_dp_token_counts,
            source.input_params.parallel.decoder_replay_dp_token_counts);

  // The SHM size prefix and the packed magic precede the wire version.
  constexpr uint16_t kPreviousVersion = 21;
  std::memcpy(bytes.data() + 2 * sizeof(uint64_t),
              &kPreviousVersion,
              sizeof(kPreviousVersion));
  EXPECT_FALSE(codec.input_read(decoded, torch::kCPU, policy));
}

TEST(TransportCodecTest, PackedOutputRoundTripWithoutSharedMemory) {
  std::vector<char> bytes(4096);
  PackedForwardCodec codec(bytes.data(), static_cast<int64_t>(bytes.size()));
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7, 9}, torch::kInt32);
  source.prepared_token = 42;
  ASSERT_TRUE(codec.write_token_output(source, {}, "LLM"));
  RawForwardOutput decoded;
  ASSERT_TRUE(codec.read_token_output(decoded, "LLM"));
  ASSERT_EQ(decoded.outputs.size(), 2);
  ASSERT_EQ(decoded.outputs[0].tokens.size(), 1);
  ASSERT_EQ(decoded.outputs[1].tokens.size(), 1);
  EXPECT_EQ(decoded.outputs[0].tokens[0].id, 7);
  EXPECT_EQ(decoded.outputs[1].tokens[0].id, 9);
  EXPECT_EQ(decoded.prepared_token, 42);
}

class ScopedRawOutputTransport final {
 public:
  ScopedRawOutputTransport()
      : previous_(
            ExecutionConfig::get_instance().use_contiguous_input_buffer()) {
    // RAW_OUTPUT serialization uses Host tensors and needs no Device stream.
    ExecutionConfig::get_instance().use_contiguous_input_buffer(false);
  }
  ~ScopedRawOutputTransport() {
    ExecutionConfig::get_instance().use_contiguous_input_buffer(previous_);
  }

 private:
  bool previous_;
};

BlockTransferInfo make_block(int32_t src_id = 7,
                             TransferType transfer_type = TransferType::G2H,
                             BlockType block_type = BlockType::KV) {
  std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash;
  hash.fill(0x5a);
  return BlockTransferInfo(src_id,
                           /*dst_id=*/11,
                           hash.data(),
                           transfer_type,
                           block_type);
}

StoragePrefetchRequest make_prefetch_request() {
  StoragePrefetchRequest request;
  request.transfer_infos = {make_block()};
  request.transfer_infos.emplace_back(
      make_block(/*src_id=*/7, TransferType::G2H, BlockType::LINEAR));
  PrefetchUnit unit;
  unit.gated_end = 1;
  unit.end = 2;
  unit.has_non_gated = true;
  request.units.emplace_back(unit);
  return request;
}

bool write_shared_tokens(
    SharedMemoryTransport& writer,
    const torch::Tensor& tokens,
    const std::vector<SpeculativeTokenStats>& stats,
    int64_t prepared_token = -1,
    const std::vector<JsonObjectOutputError>& errors = {}) {
  ForwardOutput output;
  output.sample_output.next_tokens = tokens;
  output.prepared_token = prepared_token;
  output.json_object_errors = errors;
  return writer.llm_output_write(output, stats);
}

void expect_original_output(const RawForwardOutput& output) {
  EXPECT_EQ(output.prepared_token, 81);
  ASSERT_EQ(output.outputs.size(), 1);
  ASSERT_EQ(output.outputs[0].tokens.size(), 1);
  EXPECT_EQ(output.outputs[0].tokens[0].id, 19);
  ASSERT_EQ(output.dit_forward_output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output.dit_forward_output.audio_tensors[0],
                           torch::tensor({19.0f})));
}

RawForwardOutput original_output() {
  RawForwardOutput output;
  output.prepared_token = 81;
  output.outputs.resize(1);
  output.outputs[0].tokens.resize(1);
  output.outputs[0].tokens[0].id = 19;
  output.dit_forward_output.audio_tensors = {torch::tensor({19.0f})};
  return output;
}

TEST(TransportCodecTest, BlockTransferRoundTripPreservesBatchAndHash) {
  const std::vector<BlockTransferInfo> blocks{
      make_block(/*src_id=*/7, TransferType::D2H, BlockType::LINEAR)};
  proto::BlockTransferInfos encoded;
  ASSERT_TRUE(block_transfer_info_to_proto(/*batch_id=*/42, blocks, &encoded));

  uint64_t batch_id = 0;
  std::vector<BlockTransferInfo> decoded;
  ASSERT_TRUE(proto_to_block_transfer_info(encoded, decoded, &batch_id));
  EXPECT_EQ(batch_id, 42);
  ASSERT_EQ(decoded.size(), 1);
  EXPECT_EQ(decoded[0].src_block_id, 7);
  EXPECT_EQ(decoded[0].dst_block_id, 11);
  EXPECT_EQ(decoded[0].transfer_type, TransferType::D2H);
  EXPECT_EQ(decoded[0].block_type, BlockType::LINEAR);
  EXPECT_EQ(
      std::memcmp(
          decoded[0].hash_key, blocks[0].hash_key, XXH3_128BITS_HASH_VALUE_LEN),
      0);
}

TEST(TransportCodecTest, InvalidBlockTransferDecodePreservesDestination) {
  proto::BlockTransferInfos valid;
  ASSERT_TRUE(block_transfer_info_to_proto(
      /*batch_id=*/42, {make_block()}, &valid));

  std::vector<proto::BlockTransferInfos> invalid_inputs(5, valid);
  invalid_inputs[0].clear_transfer_infos();
  invalid_inputs[1].mutable_transfer_infos(0)->set_hash_key("short");
  invalid_inputs[2].mutable_transfer_infos(0)->set_hash_key(
      std::string(XXH3_128BITS_HASH_VALUE_LEN + 1, 'a'));
  invalid_inputs[3].set_transfer_type(static_cast<proto::TransferType>(99));
  invalid_inputs[4].mutable_transfer_infos(0)->set_block_type(
      static_cast<proto::BlockType>(99));

  for (const proto::BlockTransferInfos& invalid : invalid_inputs) {
    uint64_t batch_id = 81;
    std::vector<BlockTransferInfo> destination{make_block(/*src_id=*/19)};
    EXPECT_FALSE(proto_to_block_transfer_info(invalid, destination, &batch_id));
    EXPECT_EQ(batch_id, 81);
    ASSERT_EQ(destination.size(), 1);
    EXPECT_EQ(destination[0].src_block_id, 19);
  }
}

TEST(TransportCodecTest, InvalidBlockTransferEncodePreservesDestination) {
  proto::BlockTransferInfos destination;
  ASSERT_TRUE(block_transfer_info_to_proto(
      /*batch_id=*/81, {make_block(/*src_id=*/19)}, &destination));
  const std::string original = destination.SerializeAsString();
  const std::vector<std::vector<BlockTransferInfo>> invalid_inputs{
      {},
      {make_block(), make_block(/*src_id=*/8, TransferType::H2D)},
      {make_block(/*src_id=*/7, static_cast<TransferType>(99))},
      {make_block(
          /*src_id=*/7, TransferType::G2H, static_cast<BlockType>(99))},
      {make_block(/*src_id=*/-1)}};

  for (const auto& invalid : invalid_inputs) {
    EXPECT_FALSE(block_transfer_info_to_proto(
        /*batch_id=*/42, invalid, &destination));
    EXPECT_EQ(destination.SerializeAsString(), original);
  }
}

TEST(TransportCodecTest,
     StoreLookupSkipsMissingCheckpointAndStopsAtFirstKvHole) {
  StoragePrefetchRequest candidates;
  const uint8_t hash[XXH3_128BITS_HASH_VALUE_LEN]{};
  for (int i = 0; i < 8; ++i) {
    candidates.transfer_infos.emplace_back(
        -1,
        i,
        hash,
        TransferType::G2H,
        i % 2 == 0 ? BlockType::KV : BlockType::LINEAR);
  }
  candidates.units = {{1, 2, true}, {3, 4, true}, {5, 6, true}, {7, 8, true}};
  const auto selected = candidates.select_present_prefix(
      {1, 0, 1, 1, 0, 1, 1, 1}, /*required_tail=*/0);
  ASSERT_TRUE(selected.valid());
  ASSERT_EQ(selected.units.size(), 2);
  EXPECT_TRUE(selected.units[0].has_non_gated);
  EXPECT_EQ(selected.units[0].end, selected.units[0].gated_end);
  ASSERT_EQ(selected.transfer_infos.size(), 3);
  EXPECT_EQ(selected.transfer_infos[0].dst_block_id, 0);
  EXPECT_EQ(selected.transfer_infos[1].dst_block_id, 2);
  EXPECT_EQ(selected.transfer_infos[2].dst_block_id, 3);
}

TEST(TransportCodecTest, PutAddressesItsDestinationByHash) {
  auto info = make_block(7, TransferType::H2G);
  info.dst_block_id = -1;
  proto::BlockTransferInfos encoded;
  ASSERT_TRUE(block_transfer_info_to_proto({info}, &encoded));
  std::vector<BlockTransferInfo> decoded;
  uint64_t batch_id = 0;
  ASSERT_TRUE(proto_to_block_transfer_info(encoded, decoded, &batch_id));
  ASSERT_EQ(decoded.size(), 1u);
  EXPECT_EQ(decoded[0].src_block_id, 7);
  EXPECT_EQ(decoded[0].dst_block_id, -1);
  EXPECT_EQ(decoded[0].transfer_type, TransferType::H2G);
  EXPECT_EQ(
      std::memcmp(
          info.hash_key, decoded[0].hash_key, XXH3_128BITS_HASH_VALUE_LEN),
      0);
}

TEST(TransportCodecTest, StoreTransfersShareOneHistoryAndKeepLogicalPages) {
  auto prefix = std::make_shared<proto::StorePrefix>();
  prefix->add_token_ids(1234);
  prefix->set_lookahead(true);
  prefix->set_cache_salt("model");
  auto* image = prefix->add_multimodal_salts();
  image->set_offset(0);
  image->set_cache_salt("image");
  auto request = make_prefetch_request();
  for (auto& block : request.transfer_infos) {
    block.store_prefix = prefix;
    block.store_page = block.block_type == BlockType::KV ? 255 : 15;
  }
  proto::PrefetchRequest wire;
  ASSERT_TRUE(request.to_proto(&wire));
  StoragePrefetchRequest read;
  ASSERT_TRUE(read.from_proto(wire));
  ASSERT_EQ(read.transfer_infos.size(), 2u);
  auto& blocks = read.transfer_infos;
  ASSERT_NE(blocks[0].store_prefix, nullptr);
  EXPECT_EQ(blocks[0].store_prefix, blocks[1].store_prefix);
  EXPECT_EQ(blocks[0].store_prefix->token_ids(0), 1234);
  EXPECT_EQ(blocks[0].store_page, 255u);
  EXPECT_EQ(blocks[1].store_page, 15u);
  for (auto& block : blocks) {
    block.transfer_type = TransferType::H2G;
    block.dst_block_id = -1;
  }
  proto::BlockTransferInfos put;
  ASSERT_TRUE(block_transfer_info_to_proto(blocks, &put));
  std::vector<BlockTransferInfo> decoded;
  uint64_t batch_id = 0;
  ASSERT_TRUE(proto_to_block_transfer_info(put, decoded, &batch_id));
  ASSERT_EQ(decoded.size(), blocks.size());
  EXPECT_EQ(decoded[0].store_prefix, decoded[1].store_prefix);
  EXPECT_EQ(decoded[1].store_prefix->cache_salt(), "model");
  ASSERT_EQ(decoded[1].store_prefix->multimodal_salts_size(), 1);
  EXPECT_EQ(decoded[1].store_prefix->multimodal_salts(0).cache_salt(), "image");
  EXPECT_TRUE(decoded[0].store_prefix->lookahead());
  EXPECT_EQ(decoded[1].store_page, 15u);
  blocks[1].store_prefix = std::make_shared<proto::StorePrefix>();
  EXPECT_FALSE(block_transfer_info_to_proto(blocks, &put));
  put.set_transfer_type(proto::H2D);
  EXPECT_FALSE(proto_to_block_transfer_info(put, decoded, &batch_id));
}

TEST(TransportCodecTest, PrefetchCanCarryOnlyATerminalCheckpoint) {
  auto request = make_prefetch_request();
  request.transfer_infos.erase(request.transfer_infos.begin());
  request.units = {{0, 0, true, true}, {0, 1, true, true}};
  proto::PrefetchRequest encoded;
  ASSERT_TRUE(request.to_proto(&encoded));
  StoragePrefetchRequest decoded;
  ASSERT_TRUE(decoded.from_proto(encoded));
  ASSERT_EQ(decoded.units.size(), 2u);
  EXPECT_TRUE(decoded.units.back().gates_cached);
  ASSERT_EQ(decoded.transfer_infos.size(), 1u);
  EXPECT_EQ(decoded.transfer_infos.front().block_type, BlockType::LINEAR);
}

TEST(TransportCodecTest, PrefetchRoundTripAcceptsUnusedSourceBlock) {
  for (int32_t source_id : {-1, 7}) {
    StoragePrefetchRequest request = make_prefetch_request();
    request.transfer_infos[0].src_block_id = source_id;
    proto::PrefetchRequest encoded;
    ASSERT_TRUE(request.to_proto(&encoded));
    StoragePrefetchRequest decoded;
    ASSERT_TRUE(decoded.from_proto(encoded));
    ASSERT_EQ(decoded.units.size(), 1U);
    ASSERT_EQ(decoded.transfer_infos.size(), 2U);
    EXPECT_EQ(decoded.units[0].gated_end, 1U);
    EXPECT_EQ(decoded.units[0].end, 2U);
    EXPECT_EQ(decoded.transfer_infos[0].src_block_id, source_id);
    EXPECT_EQ(decoded.transfer_infos[0].dst_block_id, 11);
    EXPECT_EQ(decoded.transfer_infos[0].transfer_type, TransferType::G2H);
    EXPECT_EQ(std::memcmp(decoded.transfer_infos[0].hash_key,
                          request.transfer_infos[0].hash_key,
                          XXH3_128BITS_HASH_VALUE_LEN),
              0);
    EXPECT_EQ(decoded.transfer_infos[1].block_type, BlockType::LINEAR);
    EXPECT_EQ(std::memcmp(decoded.transfer_infos[1].hash_key,
                          request.transfer_infos[1].hash_key,
                          XXH3_128BITS_HASH_VALUE_LEN),
              0);
    EXPECT_TRUE(decoded.units[0].has_non_gated);
  }
}

TEST(TransportCodecTest, InvalidPrefetchDecodePreservesDestination) {
  proto::PrefetchRequest valid;
  ASSERT_TRUE(make_prefetch_request().to_proto(&valid));
  std::vector<proto::PrefetchRequest> invalid_inputs(7, valid);
  invalid_inputs[0].clear_units();
  invalid_inputs[1].mutable_units(0)->clear_gated_blocks();
  invalid_inputs[2].mutable_units(0)->mutable_gated_blocks(0)->set_hash_key(
      "short");
  invalid_inputs[3].mutable_units(0)->mutable_gated_blocks(0)->set_block_type(
      static_cast<proto::BlockType>(99));
  invalid_inputs[4].mutable_units(0)->mutable_gated_blocks(0)->set_src_block_id(
      -2);
  invalid_inputs[5].mutable_units(0)->mutable_gated_blocks(0)->set_dst_block_id(
      -1);
  invalid_inputs[6]
      .mutable_units(0)
      ->mutable_non_gated_blocks(0)
      ->set_src_block_id(-2);

  for (const proto::PrefetchRequest& invalid : invalid_inputs) {
    StoragePrefetchRequest destination = make_prefetch_request();
    destination.transfer_infos[0].src_block_id = 19;
    EXPECT_FALSE(destination.from_proto(invalid));
    ASSERT_EQ(destination.units.size(), 1);
    ASSERT_EQ(destination.transfer_infos.size(), 2);
    EXPECT_EQ(destination.transfer_infos[0].src_block_id, 19);
  }
}

TEST(TransportCodecTest, InvalidPrefetchEncodePreservesDestination) {
  proto::PrefetchRequest destination;
  ASSERT_TRUE(make_prefetch_request().to_proto(&destination));
  const std::string original = destination.SerializeAsString();
  std::vector<StoragePrefetchRequest> invalid_inputs(5,
                                                     make_prefetch_request());
  invalid_inputs[0].units[0].gated_end = 0;
  invalid_inputs[1].transfer_infos[0].block_type = static_cast<BlockType>(99);
  invalid_inputs[2].transfer_infos[0].src_block_id = -2;
  invalid_inputs[3].transfer_infos[1].src_block_id = -2;
  invalid_inputs[4].transfer_infos[0].dst_block_id = -1;
  for (const auto& invalid : invalid_inputs) {
    EXPECT_FALSE(invalid.to_proto(&destination));
    EXPECT_EQ(destination.SerializeAsString(), original);
  }
}

TEST(TransportCodecTest, PrefetchReuseReplacesTransfersAndUnits) {
  StoragePrefetchRequest first = make_prefetch_request();
  first.transfer_infos.emplace_back(make_block(/*src_id=*/8));
  PrefetchUnit second_unit;
  second_unit.gated_end = 3;
  second_unit.end = 3;
  second_unit.has_non_gated = true;
  first.units.emplace_back(second_unit);
  proto::PrefetchRequest encoded;
  ASSERT_TRUE(first.to_proto(&encoded));
  StoragePrefetchRequest decoded;
  ASSERT_TRUE(decoded.from_proto(encoded));

  StoragePrefetchRequest replacement = make_prefetch_request();
  replacement.transfer_infos.pop_back();
  replacement.units[0].end = 1;
  replacement.units[0].has_non_gated = false;
  ASSERT_TRUE(replacement.to_proto(&encoded));
  ASSERT_TRUE(decoded.from_proto(encoded));
  EXPECT_EQ(encoded.units_size(), 1);
  ASSERT_EQ(decoded.units.size(), 1);
  ASSERT_EQ(decoded.transfer_infos.size(), 1U);
  EXPECT_EQ(decoded.transfer_infos[0].src_block_id, 7);
  EXPECT_EQ(decoded.units[0].end, 1U);
  EXPECT_FALSE(decoded.units[0].has_non_gated);
}

TEST(TransportCodecTest, InvalidMultimodalOutputEncodePreservesDestination) {
  proto::VLMForwardResponse destination;
  destination.add_outputs()->add_tokens()->set_id(19);
  const std::string original = destination.SerializeAsString();
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  source.sample_output.mm_embeddings = {{torch::Tensor()}};
  EXPECT_FALSE(encode_vlm_output(source, /*stats=*/{}, &destination));
  EXPECT_EQ(destination.SerializeAsString(), original);
}

TEST(TransportCodecTest, InvalidDiTOutputEncodePreservesDestination) {
  proto::DITForwardResponse destination;
  destination.mutable_dit_forward_output()
      ->mutable_audio_tensors()
      ->add_tensors();
  const std::string original = destination.SerializeAsString();
  ForwardOutput source;
  source.dit_forward_output.tensors = {torch::Tensor()};
  EXPECT_FALSE(encode_dit_output(source, &destination));
  EXPECT_EQ(destination.SerializeAsString(), original);
}

TEST(TransportCodecTest, InvalidOutputTensorLayoutsPreserveDestination) {
  proto::LLMForwardResponse destination;
  destination.add_outputs()->add_tokens()->set_id(19);
  const std::string original = destination.SerializeAsString();
  ForwardOutput valid;
  valid.sample_output.next_tokens = torch::tensor({7, 8}, torch::kInt32);
  std::vector<ForwardOutput> invalid_inputs(9, valid);
  invalid_inputs[0].sample_output.next_tokens = torch::tensor({7.0f, 8.0f});
  invalid_inputs[1].sample_output.logprobs = torch::tensor({-0.5f});
  invalid_inputs[2].sample_output.top_tokens =
      torch::tensor({{7}, {8}}, torch::kInt64);
  invalid_inputs[3].sample_output.top_tokens =
      torch::tensor({{7}, {8}}, torch::kInt64);
  invalid_inputs[3].sample_output.top_logprobs =
      torch::tensor({{-0.5f}, {-1.0f}});
  invalid_inputs[4].sample_output.embeddings = torch::tensor({1.0f, 2.0f});
  invalid_inputs[5].sample_output.embeddings = torch::tensor({{1.0f}});
  invalid_inputs[6].sample_output.next_tokens =
      torch::tensor({{7, 8}, {9, 10}}, torch::kInt32).transpose(0, 1);

  invalid_inputs[7].sample_output.mm_embeddings = {{torch::tensor({1.0f})},
                                                   {torch::tensor({2.0f})},
                                                   {torch::tensor({3.0f})}};
  invalid_inputs[8].sample_output.next_tokens =
      torch::empty({0}, torch::kInt32);
  invalid_inputs[8].sample_output.embeddings = torch::tensor({{1.0f}, {2.0f}});
  for (const ForwardOutput& invalid : invalid_inputs) {
    EXPECT_FALSE(encode_llm_output(invalid, /*stats=*/{}, &destination));
    EXPECT_EQ(destination.SerializeAsString(), original);
  }
  EXPECT_FALSE(encode_llm_output(valid, {{1, 2}}, &destination));
  EXPECT_EQ(destination.SerializeAsString(), original);
}

TEST(TransportCodecTest, InvalidMultimodalOutputDecodePreservesDestination) {
  proto::VLMForwardResponse source;
  proto::SquenceOutput* sequence = source.add_outputs();
  sequence->add_tokens()->set_id(7);
  sequence->mutable_mm_embeddings()->add_tensors();
  RawForwardOutput destination = original_output();
  EXPECT_FALSE(decode_vlm_output(source, destination));
  expect_original_output(destination);
}

TEST(TransportCodecTest, InvalidDiTOutputDecodePreservesDestination) {
  proto::DITForwardResponse source;
  source.mutable_dit_forward_output()->mutable_tensors()->add_tensors();
  RawForwardOutput destination = original_output();
  EXPECT_FALSE(decode_dit_output(source, destination));
  expect_original_output(destination);
}

TEST(TransportCodecTest, OutputRoundTripPreservesTokenAndTensorPayloads) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7, 8}, torch::kInt32);
  source.sample_output.logprobs = torch::tensor({-0.5f, -1.0f});
  source.sample_output.top_tokens =
      torch::tensor({{7, 9}, {8, 10}}, torch::kInt64);
  source.sample_output.top_logprobs =
      torch::tensor({{-0.5f, -1.5f}, {-1.0f, -2.0f}});
  source.sample_output.embeddings = torch::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}});
  source.sample_output.mm_embeddings = {{torch::tensor({1.0f, 2.0f})},
                                        {torch::tensor({3.0f})}};

  source.json_object_errors = {{"sequence-0", "invalid JSON"}};
  proto::VLMForwardResponse encoded;
  constexpr int64_t kLargeRoundCount = (int64_t{1} << 33) + 5;
  ASSERT_TRUE(encode_vlm_output(
      source, {{1, 2, kLargeRoundCount}, {2, 3, 1}}, &encoded));
  RawForwardOutput decoded;
  ASSERT_TRUE(decode_vlm_output(encoded, decoded));

  ASSERT_EQ(decoded.outputs.size(), 2);
  ASSERT_EQ(decoded.outputs[0].tokens.size(), 1);
  const RawToken& token = decoded.outputs[0].tokens[0];
  EXPECT_EQ(token.id, 7);
  ASSERT_TRUE(token.logprob.has_value());
  EXPECT_FLOAT_EQ(*token.logprob, -0.5f);
  EXPECT_EQ(token.top_tokens, (std::vector<int64_t>{7, 9}));
  EXPECT_EQ(token.top_logprobs, (std::vector<float>{-0.5f, -1.5f}));
  EXPECT_EQ(token.embeddings, (std::vector<float>{1.0f, 2.0f}));
  EXPECT_EQ(
      decoded.outputs[0].speculative_token_stats.num_accepted_draft_tokens_, 1);
  EXPECT_EQ(decoded.outputs[1].speculative_token_stats.proposed_tokens, 3);
  EXPECT_EQ(decoded.outputs[0].speculative_token_stats.verified_rounds,
            kLargeRoundCount);
  EXPECT_EQ(decoded.outputs[1].speculative_token_stats.verified_rounds, 1);
  ASSERT_EQ(decoded.outputs[0].mm_embeddings.size(), 1);
  EXPECT_TRUE(torch::equal(decoded.outputs[0].mm_embeddings[0],
                           source.sample_output.mm_embeddings[0][0]));

  ASSERT_EQ(decoded.json_object_errors.size(), 1);
  EXPECT_EQ(decoded.json_object_errors[0].sample_sequence_id, "sequence-0");
  EXPECT_EQ(decoded.json_object_errors[0].message, "invalid JSON");
}

TEST(TransportCodecTest,
     MultimodalAttachmentRetainsStorageAndDecodesMixedTensors) {
  proto::VLMForwardResponse encoded;
  butil::IOBuf attachment;
  {
    ForwardOutput source;
    source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
    source.sample_output.mm_embeddings = {
        {torch::arange(32768, torch::kFloat32).reshape({128, 256}),
         torch::tensor({3.0f, 4.0f})}};
    ASSERT_TRUE(encode_vlm_output(source, /*stats=*/{}, &encoded, &attachment));
    const auto& large = encoded.outputs(0).mm_embeddings().tensors(0);
    EXPECT_FALSE(large.has_contents());
    EXPECT_TRUE(large.parameters().at("is_binary").bool_param());
    EXPECT_TRUE(encoded.outputs(0).mm_embeddings().tensors(1).has_contents());
    EXPECT_EQ(attachment.backing_block(0).data(),
              source.sample_output.mm_embeddings[0][0].const_data_ptr());
  }
  RawForwardOutput decoded;
  {
    const BinaryPayload payload(attachment);
    attachment.clear();
    ASSERT_TRUE(decode_vlm_output(encoded, decoded, &payload));
  }
  ASSERT_EQ(decoded.outputs.size(), 1);
  EXPECT_EQ(decoded.outputs[0].tokens[0].id, 7);
  ASSERT_EQ(decoded.outputs[0].mm_embeddings.size(), 2);
  EXPECT_TRUE(
      torch::equal(decoded.outputs[0].mm_embeddings[0],
                   torch::arange(32768, torch::kFloat32).reshape({128, 256})));
  EXPECT_TRUE(torch::equal(decoded.outputs[0].mm_embeddings[1],
                           torch::tensor({3.0f, 4.0f})));
}

TEST(TransportCodecTest,
     MultimodalAttachmentRejectsTruncatedPayloadWithoutReplacingOutput) {
  ForwardOutput source;
  source.sample_output.mm_embeddings = {
      {torch::ones({32768}, torch::kFloat32)}};
  proto::LLMForwardResponse encoded;
  butil::IOBuf attachment;
  ASSERT_TRUE(encode_llm_output(source, /*stats=*/{}, &encoded, &attachment));
  attachment.pop_back(1);
  const BinaryPayload truncated(attachment);
  RawForwardOutput destination;
  destination.prepared_token = 123;
  EXPECT_FALSE(decode_llm_output(encoded, destination, &truncated));
  EXPECT_EQ(destination.prepared_token, 123);
}

TEST(TransportCodecTest,
     MultimodalAttachmentEncodeFailurePreservesDestinations) {
  ForwardOutput source;
  source.sample_output.mm_embeddings = {
      {torch::ones({32768}, torch::kFloat32), torch::Tensor()}};
  proto::VLMForwardResponse destination;
  destination.set_prepared_token(123);
  butil::IOBuf attachment;
  EXPECT_FALSE(
      encode_vlm_output(source, /*stats=*/{}, &destination, &attachment));
  EXPECT_EQ(destination.prepared_token(), 123);
  EXPECT_TRUE(attachment.empty());
}

TEST(TransportCodecTest, BinaryTensorAttachmentPreservesHalfTypesAndOffsets) {
  for (const torch::ScalarType dtype : {torch::kFloat16, torch::kBFloat16}) {
    const torch::Tensor source = torch::arange(4096, torch::kFloat32).to(dtype);
    butil::IOBuf attachment;
    ASSERT_EQ(attachment.append("prefix", 6), 0);
    proto::Tensor metadata;
    ASSERT_TRUE(util::torch_to_proto(source, &metadata, attachment));
    EXPECT_EQ(metadata.parameters().at("offset").int64_param(), 6);
    const BinaryPayload payload(attachment);
    attachment.clear();
    const torch::Tensor decoded = util::proto_to_torch(metadata, payload);
    ASSERT_TRUE(decoded.defined());
    EXPECT_EQ(decoded.scalar_type(), dtype);
    EXPECT_TRUE(torch::equal(decoded, source));
  }
}

TEST(TransportCodecTest, EmbeddingAttachmentPreservesLifetimeAndTokenRows) {
  proto::LLMForwardResponse encoded;
  butil::IOBuf attachment;
  {
    ForwardOutput source;
    source.sample_output.next_tokens =
        torch::tensor({{7, 8}, {9, -1}}, torch::kInt32);
    source.sample_output.embeddings =
        torch::arange(4 * 16384, torch::kFloat32).reshape({2, 2, 16384});
    source.sample_output.mm_embeddings = {{torch::ones({16384})}};
    ASSERT_TRUE(encode_llm_output(source, /*stats=*/{}, &encoded, &attachment));
    EXPECT_EQ(attachment.backing_block(0).data(),
              source.sample_output.embeddings.const_data_ptr());
    EXPECT_TRUE(encoded.outputs(0).tokens(0).embeddings().vals().empty());
    EXPECT_EQ(
        encoded.outputs(0).tokens(1).embeddings().attachment_slice().offset(),
        16384 * sizeof(float));
  }
  RawForwardOutput decoded;
  {
    const BinaryPayload payload(attachment);
    attachment.clear();
    ASSERT_TRUE(decode_llm_output(encoded, decoded, &payload));
  }
  ASSERT_EQ(decoded.outputs.size(), 2);
  ASSERT_EQ(decoded.outputs[0].tokens.size(), 2);
  ASSERT_EQ(decoded.outputs[1].tokens.size(), 1);
  EXPECT_EQ(decoded.outputs[0].tokens[0].embeddings.size(), 16384);
  EXPECT_FLOAT_EQ(decoded.outputs[0].tokens[0].embeddings.front(), 0);
  EXPECT_FLOAT_EQ(decoded.outputs[0].tokens[1].embeddings.back(), 32767);
  EXPECT_FLOAT_EQ(decoded.outputs[1].tokens[0].embeddings.front(), 32768);
  EXPECT_TRUE(
      torch::equal(decoded.outputs[0].mm_embeddings[0], torch::ones({16384})));
}

TEST(TransportCodecTest, EmbeddingAttachmentRejectsMalformedSlicesAtomically) {
  ForwardOutput source;
  source.sample_output.embeddings = torch::ones({1, 16384});
  proto::VLMForwardResponse encoded;
  butil::IOBuf attachment;
  ASSERT_TRUE(encode_vlm_output(source, /*stats=*/{}, &encoded, &attachment));
  RawForwardOutput destination;
  destination.prepared_token = 123;
  EXPECT_FALSE(decode_vlm_output(encoded, destination));
  const BinaryPayload payload(attachment);
  auto* embeddings =
      encoded.mutable_outputs(0)->mutable_tokens(0)->mutable_embeddings();
  embeddings->add_vals(1.0f);
  EXPECT_FALSE(decode_vlm_output(encoded, destination, &payload));
  embeddings->clear_vals();
  auto* slice = embeddings->mutable_attachment_slice();
  slice->set_count(0);
  EXPECT_FALSE(decode_vlm_output(encoded, destination, &payload));
  slice->set_count(16384);
  slice->set_offset(1);
  EXPECT_FALSE(decode_vlm_output(encoded, destination, &payload));
  slice->set_offset(0);
  attachment.pop_back(1);
  const BinaryPayload truncated(attachment);
  EXPECT_FALSE(decode_vlm_output(encoded, destination, &truncated));
  EXPECT_EQ(destination.prepared_token, 123);
}

TEST(TransportCodecTest, EmbeddingAttachmentKeepsSmallAndLegacyOutputsInline) {
  for (const int64_t elements : {16383, 16384}) {
    ForwardOutput source;
    source.sample_output.embeddings =
        torch::arange(elements, torch::kFloat32).reshape({1, elements});
    for (const bool attached : {false, true}) {
      proto::LLMForwardResponse encoded;
      butil::IOBuf attachment;
      ASSERT_TRUE(encode_llm_output(
          source, /*stats=*/{}, &encoded, attached ? &attachment : nullptr));
      EXPECT_EQ(
          encoded.outputs(0).tokens(0).embeddings().has_attachment_slice(),
          attached && elements == 16384);
      const BinaryPayload payload(attachment);
      RawForwardOutput decoded;
      ASSERT_TRUE(decode_llm_output(encoded, decoded, &payload));
      EXPECT_EQ(decoded.outputs[0].tokens[0].id, -1);
      EXPECT_EQ(decoded.outputs[0].tokens[0].embeddings.size(), elements);
      EXPECT_FLOAT_EQ(decoded.outputs[0].tokens[0].embeddings.back(),
                      elements - 1);
    }
  }
}

TEST(TransportCodecTest,
     EmbeddingBatchRetainsOneBlockAndPreservesMixedOutputs) {
  proto::VLMForwardResponse encoded;
  butil::IOBuf attachment;
  {
    ForwardOutput source;
    source.sample_output.embeddings =
        torch::arange(4 * 4096, torch::kFloat32).reshape({4, 4096});
    source.sample_output.mm_embeddings = {{torch::ones({16384})}};
    ASSERT_TRUE(encode_vlm_output(source, /*stats=*/{}, &encoded, &attachment));
    EXPECT_EQ(attachment.backing_block_num(), 2);
    EXPECT_EQ(attachment.backing_block(0).data(),
              source.sample_output.embeddings.const_data_ptr());
    EXPECT_EQ(encoded.outputs(0)
                  .mm_embeddings()
                  .tensors(0)
                  .parameters()
                  .at("offset")
                  .int64_param(),
              4 * 4096 * sizeof(float));
    for (int32_t row = 0; row < 4; ++row) {
      const auto& embeddings = encoded.outputs(row).tokens(0).embeddings();
      EXPECT_TRUE(embeddings.vals().empty());
      EXPECT_EQ(embeddings.attachment_slice().offset(),
                row * 4096 * sizeof(float));
      EXPECT_EQ(embeddings.attachment_slice().count(), 4096);
    }
  }
  const BinaryPayload payload(attachment);
  attachment.clear();
  RawForwardOutput decoded;
  ASSERT_TRUE(decode_vlm_output(encoded, decoded, &payload));
  ASSERT_EQ(decoded.outputs.size(), 4);
  for (int32_t row = 0; row < 4; ++row) {
    const auto& values = decoded.outputs[row].tokens[0].embeddings;
    ASSERT_EQ(values.size(), 4096);
    EXPECT_FLOAT_EQ(values.front(), row * 4096);
    EXPECT_FLOAT_EQ(values.back(), (row + 1) * 4096 - 1);
    EXPECT_EQ(decoded.outputs[row].tokens[0].id, -1);
  }
  EXPECT_TRUE(
      torch::equal(decoded.outputs[0].mm_embeddings[0], torch::ones({16384})));
}

TEST(TransportCodecTest, EmbeddingBatchThresholdKeepsSmallBatchesInline) {
  for (const int64_t rows : {3, 4}) {
    ForwardOutput source;
    source.sample_output.next_tokens = torch::arange(rows, torch::kInt32);
    source.sample_output.embeddings = torch::ones({rows, 4096});
    proto::LLMForwardResponse encoded;
    butil::IOBuf attachment;
    ASSERT_TRUE(encode_llm_output(source, /*stats=*/{}, &encoded, &attachment));
    EXPECT_EQ(attachment.empty(), rows == 3);
    const BinaryPayload payload(attachment);
    RawForwardOutput decoded;
    ASSERT_TRUE(decode_llm_output(encoded, decoded, &payload));
    ASSERT_EQ(decoded.outputs.size(), rows);
    for (int64_t row = 0; row < rows; ++row) {
      EXPECT_EQ(
          encoded.outputs(row).tokens(0).embeddings().has_attachment_slice(),
          rows == 4);
      EXPECT_EQ(decoded.outputs[row].tokens[0].id, row);
      EXPECT_EQ(decoded.outputs[row].tokens[0].embeddings,
                std::vector<float>(4096, 1.0f));
    }
  }
}

TEST(TransportCodecTest, DiTOutputRoundTripPreservesTensorAndAudioPayloads) {
  ForwardOutput source;
  source.dit_forward_output.tensors = {torch::tensor({5.0f, 6.0f})};
  source.dit_forward_output.audio_tensors = {torch::tensor({5.0f})};
  proto::DITForwardResponse encoded;
  ASSERT_TRUE(encode_dit_output(source, &encoded));
  RawForwardOutput decoded;
  ASSERT_TRUE(decode_dit_output(encoded, decoded));

  ASSERT_EQ(decoded.dit_forward_output.tensors.size(), 1);
  EXPECT_TRUE(torch::equal(decoded.dit_forward_output.tensors[0],
                           source.dit_forward_output.tensors[0]));
  ASSERT_EQ(decoded.dit_forward_output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(decoded.dit_forward_output.audio_tensors[0],
                           torch::tensor({5.0f})));
  EXPECT_TRUE(decoded.outputs.empty());
}

TEST(TransportCodecTest, SpeculativeOutputStopsAtPaddingAndPreservesPayloads) {
  ForwardOutput source;
  source.sample_output.next_tokens =
      torch::tensor({{7, -1, 99}, {8, 9, -1}}, torch::kInt64);
  source.sample_output.logprobs =
      torch::tensor({{-0.5f, 0.0f, 0.0f}, {-1.0f, -1.5f, 0.0f}});
  source.sample_output.top_tokens =
      torch::tensor({{{7}, {0}, {99}}, {{8}, {9}, {0}}}, torch::kInt64);
  source.sample_output.top_logprobs =
      source.sample_output.logprobs.unsqueeze(/*dim=*/2).contiguous();
  source.sample_output.embeddings =
      torch::tensor({{{1.0f}, {2.0f}, {3.0f}}, {{4.0f}, {5.0f}, {6.0f}}});
  proto::LLMForwardResponse encoded;
  ASSERT_TRUE(encode_llm_output(source, {{1, 2}, {2, 2}}, &encoded));
  RawForwardOutput decoded;
  ASSERT_TRUE(decode_llm_output(encoded, decoded));

  ASSERT_EQ(decoded.outputs.size(), 2);
  ASSERT_EQ(decoded.outputs[0].tokens.size(), 1);
  EXPECT_EQ(decoded.outputs[0].tokens[0].id, 7);
  EXPECT_EQ(decoded.outputs[0].tokens[0].top_tokens, (std::vector<int64_t>{7}));
  EXPECT_EQ(decoded.outputs[0].tokens[0].embeddings,
            (std::vector<float>{1.0f}));
  ASSERT_EQ(decoded.outputs[1].tokens.size(), 2);
  const RawToken& token = decoded.outputs[1].tokens[1];
  EXPECT_EQ(token.id, 9);
  ASSERT_TRUE(token.logprob.has_value());
  EXPECT_FLOAT_EQ(*token.logprob, -1.5f);
  EXPECT_EQ(token.top_tokens, (std::vector<int64_t>{9}));
  EXPECT_EQ(token.top_logprobs, (std::vector<float>{-1.5f}));
  EXPECT_EQ(token.embeddings, (std::vector<float>{5.0f}));
  EXPECT_EQ(
      decoded.outputs[1].speculative_token_stats.num_accepted_draft_tokens_, 2);
}

TEST(TransportCodecTest, MissingLegacyVerifiedRoundsDecodeAsZeroOnReuse) {
  proto::LLMForwardResponse encoded;
  auto* row = encoded.add_outputs();
  row->add_tokens()->set_id(7);
  auto* stats = row->mutable_speculative_token_stats();
  stats->set_accepted_tokens(2);
  stats->set_proposed_tokens(7);
  stats->set_verified_rounds(9);
  RawForwardOutput decoded;
  ASSERT_TRUE(decode_llm_output(encoded, decoded));
  ASSERT_EQ(decoded.outputs.size(), 1U);
  EXPECT_EQ(decoded.outputs[0].speculative_token_stats.verified_rounds, 9);

  // A legacy wire message has only fields 1 and 2 in its stats submessage.
  stats->clear_verified_rounds();
  std::string wire;
  ASSERT_TRUE(encoded.SerializeToString(&wire));
  proto::LLMForwardResponse legacy;
  ASSERT_TRUE(legacy.ParseFromString(wire));
  ASSERT_TRUE(decode_llm_output(legacy, decoded));
  ASSERT_EQ(decoded.outputs.size(), 1U);
  EXPECT_EQ(
      decoded.outputs[0].speculative_token_stats.num_accepted_draft_tokens_, 2);
  EXPECT_EQ(decoded.outputs[0].speculative_token_stats.proposed_tokens, 7);
  EXPECT_EQ(decoded.outputs[0].speculative_token_stats.verified_rounds, 0);
}

TEST(TransportCodecTest,
     SharedOutputPreservesVerifiedRoundsAndFollowingFields) {
  const ScopedRawOutputTransport host_only;
  const std::string name = SharedMemoryTransport::create_unique_name(
      "verified_rounds_" + std::to_string(static_cast<int64_t>(getpid())),
      /*dp_group=*/0,
      ForwardType::RAW_OUTPUT,
      /*rank=*/0);
  bool writer_is_creator = false;
  SharedMemoryTransport writer(
      name, /*size=*/4096, writer_is_creator, ForwardType::RAW_OUTPUT);
  bool reader_is_creator = false;
  SharedMemoryTransport reader(
      name, /*size=*/4096, reader_is_creator, ForwardType::RAW_OUTPUT);
  constexpr int64_t kLargeRoundCount = (int64_t{1} << 33) + 7;
  const std::vector<SpeculativeTokenStats> stats{
      {1, 3, 1}, {0, 0, 1}, {2, 7, kLargeRoundCount}};
  ASSERT_TRUE(write_shared_tokens(
      writer,
      torch::tensor({{30, 31, -1}, {40, -1, -1}, {50, 51, 52}}, torch::kInt64),
      stats,
      /*prepared_token=*/37,
      {{"sequence-2", "error after round stats"}}));
  RawForwardOutput decoded;
  ASSERT_TRUE(reader.llm_output_read(decoded));
  ASSERT_EQ(decoded.outputs.size(), stats.size());
  for (size_t row = 0; row < stats.size(); ++row) {
    EXPECT_EQ(
        decoded.outputs[row].speculative_token_stats.num_accepted_draft_tokens_,
        stats[row].num_accepted_draft_tokens_);
    EXPECT_EQ(decoded.outputs[row].speculative_token_stats.proposed_tokens,
              stats[row].proposed_tokens);
    EXPECT_EQ(decoded.outputs[row].speculative_token_stats.verified_rounds,
              stats[row].verified_rounds);
  }
  ASSERT_EQ(decoded.outputs[1].tokens.size(), 1U);
  EXPECT_EQ(decoded.outputs[1].tokens[0].id, 40);
  EXPECT_EQ(decoded.prepared_token, 37);
  ASSERT_EQ(decoded.json_object_errors.size(), 1U);
  EXPECT_EQ(decoded.json_object_errors[0].message, "error after round stats");
}

TEST(TransportCodecTest, EmbeddingOnlyOutputUsesPlaceholderToken) {
  ForwardOutput source;
  source.sample_output.embeddings = torch::tensor({{1.0f, 2.0f}});
  proto::LLMForwardResponse encoded;
  ASSERT_TRUE(encode_llm_output(source, /*stats=*/{}, &encoded));
  RawForwardOutput decoded;
  ASSERT_TRUE(decode_llm_output(encoded, decoded));
  ASSERT_EQ(decoded.outputs.size(), 1);
  ASSERT_EQ(decoded.outputs[0].tokens.size(), 1);
  EXPECT_EQ(decoded.outputs[0].tokens[0].id, -1);
  EXPECT_FALSE(decoded.outputs[0].tokens[0].logprob.has_value());
  EXPECT_EQ(decoded.outputs[0].tokens[0].embeddings,
            (std::vector<float>{1.0f, 2.0f}));
}

TEST(TransportCodecTest, OutputReuseClearsFieldsAbsentFromAudioOnlyResult) {
  ForwardOutput first;
  first.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  first.sample_output.mm_embeddings = {{torch::tensor({1.0f})}};
  first.json_object_errors = {{"sequence-0", "invalid JSON"}};
  first.dit_forward_output.tensors = {torch::tensor({2.0f})};
  proto::DITForwardResponse encoded;
  ASSERT_TRUE(encode_dit_output(first, &encoded));
  RawForwardOutput decoded = original_output();
  ASSERT_TRUE(decode_dit_output(encoded, decoded));

  ForwardOutput second;
  second.dit_forward_output.audio_tensors = {torch::tensor({3.0f})};
  ASSERT_TRUE(encode_dit_output(second, &encoded));
  ASSERT_TRUE(decode_dit_output(encoded, decoded));
  EXPECT_TRUE(decoded.outputs.empty());
  EXPECT_TRUE(decoded.json_object_errors.empty());
  EXPECT_TRUE(decoded.dit_forward_output.tensors.empty());
  ASSERT_EQ(decoded.dit_forward_output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(decoded.dit_forward_output.audio_tensors[0],
                           torch::tensor({3.0f})));
}

TEST(TransportCodecTest, GenerationParamsEncodeReuseClearsUnsetOptionals) {
  DiTGenerationParams source;
  source.seed = 42;
  source.seed_is_set = true;
  proto::DiTGenerationParams encoded;
  ASSERT_TRUE(source.to_proto(&encoded));
  ASSERT_TRUE(encoded.has_seed());

  source.seed_is_set = false;
  ASSERT_TRUE(source.to_proto(&encoded));
  EXPECT_FALSE(encoded.has_seed());
  EXPECT_FALSE(encoded.seed_is_set());
}

TEST(TransportCodecTest, GenerationParamsDecodeReuseRestoresOptionalDefaults) {
  proto::DiTGenerationParams source;
  source.set_seed(42);
  source.set_seed_is_set(true);
  source.set_audio_duration_frames(8);
  source.set_audio_steps(6);
  source.set_audio_guidance_method("test");
  source.set_audio_sampling_rate(1234);
  DiTGenerationParams decoded;
  ASSERT_TRUE(decoded.from_proto(source));
  ASSERT_EQ(decoded.seed, 42);
  ASSERT_EQ(decoded.audio_steps, 6);

  source.Clear();
  ASSERT_TRUE(decoded.from_proto(source));
  const DiTGenerationParams defaults;
  EXPECT_FALSE(decoded.seed_is_set);
  EXPECT_EQ(decoded.seed, defaults.seed);
  EXPECT_EQ(decoded.audio_duration_frames, defaults.audio_duration_frames);
  EXPECT_EQ(decoded.audio_steps, defaults.audio_steps);
  EXPECT_EQ(decoded.audio_guidance_method, defaults.audio_guidance_method);
  EXPECT_EQ(decoded.audio_sampling_rate, defaults.audio_sampling_rate);
}

TEST(TransportCodecTest, GenerationParamsAcceptLegacyAndExplicitZeroSeed) {
  proto::DiTGenerationParams legacy;
  legacy.set_seed(42);
  ASSERT_FALSE(legacy.seed_is_set());
  DiTGenerationParams decoded;
  ASSERT_TRUE(decoded.from_proto(legacy));
  EXPECT_TRUE(decoded.seed_is_set);
  EXPECT_EQ(decoded.seed, 42);

  DiTGenerationParams explicit_zero;
  explicit_zero.seed_is_set = true;
  explicit_zero.seed = 0;
  proto::DiTGenerationParams encoded;
  ASSERT_TRUE(explicit_zero.to_proto(&encoded));
  ASSERT_TRUE(encoded.has_seed());
  EXPECT_EQ(encoded.seed(), 0);
  ASSERT_TRUE(decoded.from_proto(encoded));
  EXPECT_TRUE(decoded.seed_is_set);
  EXPECT_EQ(decoded.seed, 0);
}

}  // namespace

TEST(TransportCodecTest, CacheDiTResolvedParametersSurviveProtoRoundTrip) {
  DiTGenerationParams source;
  source.num_inference_steps = 4;
  source.enable_cache_dit = true;
  source.cache_dit_params.fn_compute_blocks = 2;
  source.cache_dit_params.bn_compute_blocks = 1;
  source.cache_dit_params.max_warmup_steps = 0;
  source.cache_dit_params.residual_diff_threshold = 0.4;
  source.cache_dit_params.max_continuous_cached_steps = -1;
  source.cache_dit_params.enable_taylorseer = false;
  source.cache_dit_params.taylorseer_order = 2;
  source.cache_dit_params.static_step_mask = "1010";
  proto::DiTGenerationParams encoded;
  ASSERT_TRUE(source.to_proto(&encoded));
  DiTGenerationParams decoded;
  ASSERT_TRUE(decoded.from_proto(encoded));
  EXPECT_EQ(source, decoded);
  DiTForwardInput input;
  input.model_params.batch_size = 1;
  input.model_params.generation_params = source;
  proto::PackedForwardInput packed;
  ASSERT_TRUE(input.to_packed_proto(&packed));
  DiTForwardInput lazy;
  ASSERT_TRUE(lazy.from_packed_proto(packed));
  const DiTForwardInput restored = lazy.to(torch::Device(torch::kCPU));
  EXPECT_EQ(restored.model_params.generation_params, source);
  decoded.cache_dit_params.enable_taylorseer = true;
  EXPECT_NE(source, decoded);
  decoded = source;
  decoded.enable_cache_dit = false;
  EXPECT_NE(source, decoded);
}

}  // namespace xllm
