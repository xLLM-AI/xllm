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

#include <butil/iobuf.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/framework/config/execution_config.h"
#include "core/runtime/forward_params.h"
#include "core/transport/shared_memory_transport.h"
#include "worker.pb.h"

namespace xllm {
namespace {

using LayerOffsets = std::vector<VirtualKVCacheLayerGlobalOffsets>;

LayerOffsets make_sparse_role_offsets() {
  constexpr uint64_t kLargeOffset = uint64_t{1} << 34;
  return {{{0, kLargeOffset, 128}, {64, kLargeOffset + 64, 256}, {}},
          {{512, 768, 1024}, {576, 832, 1088}, {640, kLargeOffset + 128, 1152}},
          {{1280, 1536, 1792}, {1344, 1600, 1856}, {}}};
}

void expect_role_offsets(const LayerOffsets& actual,
                         const LayerOffsets& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t layer_id = 0; layer_id < expected.size(); ++layer_id) {
    SCOPED_TRACE(layer_id);
    EXPECT_EQ(actual[layer_id].k_offsets, expected[layer_id].k_offsets);
    EXPECT_EQ(actual[layer_id].v_offsets, expected[layer_id].v_offsets);
    EXPECT_EQ(actual[layer_id].index_offsets, expected[layer_id].index_offsets);
  }
}

template <typename Input>
Input make_input(const LayerOffsets& offsets) {
  Input input;
  input.token_ids = torch::tensor({11, 23}, torch::kInt32);
  input.positions = torch::tensor({0, 1}, torch::kInt32);
  input.input_params.meta.num_sequences = 1;
  input.input_params.attention.host.q_cu_seq_lens = {0, 2};
  input.input_params.attention.host.kv_seq_lens = {2};
  TransferKVInfo transfer;
  transfer.request_id = "sparse-index";
  transfer.rank_local_mapping = true;
  transfer.dst_virtual_kv_cache_layer_global_offsets = offsets;
  transfer.mappings = {{0, {3, 0, 7}, {8, 1, 9}, 0}};
  input.transfer_kv_infos.emplace_back(std::move(transfer));
  return input;
}

template <typename Input>
class SharedMemoryInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_contiguous_ =
        ExecutionConfig::get_instance().use_contiguous_input_buffer();
    ExecutionConfig::get_instance().use_contiguous_input_buffer(false);
  }

  void TearDown() override {
    ExecutionConfig::get_instance().use_contiguous_input_buffer(
        previous_contiguous_);
  }

 private:
  bool previous_contiguous_ = false;
};

using TokenInputTypes = ::testing::Types<ForwardInput>;

TYPED_TEST_SUITE(SharedMemoryInputTest, TokenInputTypes);

template <typename Input>
class SharedMemoryFullLeaseInputTest : public SharedMemoryInputTest<Input> {};

using SharedFullLeaseInputTypes = ::testing::Types<ForwardInput>;
TYPED_TEST_SUITE(SharedMemoryFullLeaseInputTest, SharedFullLeaseInputTypes);

TYPED_TEST(SharedMemoryFullLeaseInputTest,
           PackedInputPreservesFullLeasesAfterSourceRelease) {
  constexpr uint64_t kReusedEpoch = (uint64_t{1} << 35) + 7;
  const std::vector<int32_t> expected_rows = {
      4, 120, 122, 6, 180, 182, 6, 180, 182};
  const std::vector<uint64_t> expected_epochs = {1, kReusedEpoch, kReusedEpoch};
  TypeParam lazy;
  {
    TypeParam source = make_input<TypeParam>({});
    source.input_params.embedding.full_block_slot_rows = expected_rows;
    source.input_params.embedding.full_block_lease_epochs = expected_epochs;
    source.input_params.attention.host.shared_full_block_table =
        torch::tensor({{120, 180}}, torch::kInt32);
    source.input_params.attention.host.shared_full_slot_mapping =
        torch::tensor({15360, 15361}, torch::kInt32);
    source.input_params.attention.host.shared_full_read_padding_page = 60;
    source.input_params.attention.device.shared_full_block_table =
        source.input_params.attention.host.shared_full_block_table;
    source.input_params.attention.device.shared_full_slot_mapping =
        source.input_params.attention.host.shared_full_slot_mapping;
    const TypeParam copied =
        source.to(torch::Device(torch::kCPU), torch::kFloat32);
    EXPECT_EQ(copied.input_params.embedding.full_block_slot_rows,
              expected_rows);
    EXPECT_EQ(copied.input_params.embedding.full_block_lease_epochs,
              expected_epochs);
    proto::PackedForwardInput packed;
    ASSERT_TRUE(copied.to_packed_proto(&packed));
    ASSERT_TRUE(lazy.from_packed_proto(packed));
    packed.mutable_payload()->assign(packed.payload().size(), '\0');
  }
  const TypeParam decoded =
      lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
  EXPECT_EQ(decoded.input_params.embedding.full_block_slot_rows, expected_rows);
  EXPECT_EQ(decoded.input_params.embedding.full_block_lease_epochs,
            expected_epochs);
  EXPECT_TRUE(
      torch::equal(decoded.input_params.attention.host.shared_full_block_table,
                   torch::tensor({{120, 180}}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(
      decoded.input_params.attention.device.shared_full_block_table,
      decoded.input_params.attention.host.shared_full_block_table));
  EXPECT_TRUE(
      torch::equal(decoded.input_params.attention.host.shared_full_slot_mapping,
                   torch::tensor({15360, 15361}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(
      decoded.input_params.attention.device.shared_full_slot_mapping,
      decoded.input_params.attention.host.shared_full_slot_mapping));
  EXPECT_EQ(decoded.input_params.attention.host.shared_full_read_padding_page,
            60);
}

TYPED_TEST(SharedMemoryFullLeaseInputTest,
           SharedMemoryReplacesFullLeaseEpochsOnFollowingInput) {
  std::string name = "forward_full_leases_" + std::to_string(getpid()) + "_" +
                     ::testing::UnitTest::GetInstance()
                         ->current_test_info()
                         ->test_suite_name();
  std::replace(name.begin(), name.end(), '/', '_');
  bool is_creator = false;
  constexpr size_t kSegmentBytes = 1 << 20;
  SharedMemoryTransport writer(
      name, kSegmentBytes, is_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(is_creator);
  SharedMemoryTransport reader(
      name, kSegmentBytes, is_creator, ForwardType::RAW_INPUT);
  ASSERT_FALSE(is_creator);
  TypeParam source = make_input<TypeParam>({});
  source.input_params.embedding.full_block_slot_rows = {
      4, 120, 122, 6, 180, 182};
  constexpr uint64_t kReusedEpoch = uint64_t{1} << 36;
  source.input_params.embedding.full_block_lease_epochs = {1, kReusedEpoch};
  ASSERT_TRUE(SharedMemoryTransport::can_write_input(source, kSegmentBytes));
  ASSERT_TRUE(writer.input_write(source));
  TypeParam decoded;
  ASSERT_TRUE(reader.input_read(
      decoded,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  EXPECT_EQ(decoded.input_params.embedding.full_block_lease_epochs,
            (std::vector<uint64_t>{1, kReusedEpoch}));

  source.input_params.embedding.full_block_slot_rows = {4, 120, 122};
  source.input_params.embedding.full_block_lease_epochs = {2};
  ASSERT_TRUE(writer.input_write(source));
  ASSERT_TRUE(reader.input_read(
      decoded,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  EXPECT_EQ(decoded.input_params.embedding.full_block_slot_rows,
            (std::vector<int32_t>{4, 120, 122}));
  EXPECT_EQ(decoded.input_params.embedding.full_block_lease_epochs,
            (std::vector<uint64_t>{2}));

  source.input_params.embedding.full_block_slot_rows.clear();
  source.input_params.embedding.full_block_lease_epochs.clear();
  ASSERT_TRUE(writer.input_write(source));
  ASSERT_TRUE(reader.input_read(
      decoded,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  EXPECT_TRUE(decoded.input_params.embedding.full_block_slot_rows.empty());
  EXPECT_TRUE(decoded.input_params.embedding.full_block_lease_epochs.empty());
}

TYPED_TEST(SharedMemoryInputTest, PreservesSparseCacheSlotsAcrossShmAndRpc) {
  TypeParam source;
  source.token_ids = torch::tensor({11, 23, 31}, torch::kInt32);
  source.positions = torch::tensor({0, 127, 255}, torch::kInt32);
  source.input_params.meta.num_sequences = 3;
  source.input_params.attention.host.q_cu_seq_lens = {0, 1, 2, 3};
  source.input_params.attention.host.kv_seq_lens = {1, 128, 256};
  // An empty C1 table cannot move C2 or the private decoder window forward.
  auto& tables = source.input_params.multi_block_tables;
  tables = {torch::tensor({{-1, -1}, {11, -1}, {12, 13}}, torch::kInt32),
            torch::full({3, 1}, -1, torch::kInt32),
            torch::tensor({-1, 21, 22}, torch::kInt32).view({3, 1}),
            torch::tensor({31, -1, 33}, torch::kInt32).view({3, 1})};

  proto::PackedForwardInput metadata;
  butil::IOBuf attachment;
  ASSERT_TRUE(source.to_packed_attachment(&metadata, attachment));
  TypeParam lazy;
  ASSERT_TRUE(lazy.from_packed_attachment(metadata, attachment));
  attachment.clear();
  const TypeParam rpc = lazy.to(torch::kCPU, torch::kFloat32);

  const std::string name = "forward_cache_slots_" + std::to_string(getpid());
  bool creator = false;
  SharedMemoryTransport writer(
      name, /*size=*/1 << 20, creator, ForwardType::RAW_INPUT);
  SharedMemoryTransport reader(
      name, /*size=*/1 << 20, creator, ForwardType::RAW_INPUT);
  const auto policy = InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE;
  TypeParam decoded;
  ASSERT_TRUE(writer.input_write(source));
  ASSERT_TRUE(reader.input_read(decoded, torch::kCPU, policy));
  ASSERT_EQ(rpc.input_params.multi_block_tables.size(), tables.size());
  ASSERT_EQ(decoded.input_params.multi_block_tables.size(), tables.size());
  for (size_t slot = 0; slot < tables.size(); ++slot) {
    SCOPED_TRACE(slot);
    EXPECT_TRUE(
        torch::equal(rpc.input_params.multi_block_tables[slot], tables[slot]));
    EXPECT_TRUE(torch::equal(decoded.input_params.multi_block_tables[slot],
                             tables[slot]));
  }

  // Reusing the receive buffer with a single history table drops old slots.
  tables.erase(tables.begin() + 1);
  tables.pop_back();
  ASSERT_TRUE(writer.input_write(source));
  ASSERT_TRUE(reader.input_read(decoded, torch::kCPU, policy));
  ASSERT_EQ(decoded.input_params.multi_block_tables.size(), 2u);
  EXPECT_TRUE(
      torch::equal(decoded.input_params.multi_block_tables[1], tables[1]));
}

TYPED_TEST(SharedMemoryInputTest, RejectsPreviousPackedInputSchema) {
  const TypeParam source = make_input<TypeParam>(make_sparse_role_offsets());
  proto::PackedForwardInput packed;
  ASSERT_TRUE(source.to_packed_proto(&packed));
  constexpr uint16_t kPreviousVersion = 13;
  ASSERT_GE(packed.payload().size(),
            sizeof(uint64_t) + sizeof(kPreviousVersion));
  std::memcpy(packed.mutable_payload()->data() + sizeof(uint64_t),
              &kPreviousVersion,
              sizeof(kPreviousVersion));
  TypeParam decoded;
  EXPECT_FALSE(decoded.from_packed_proto(packed));
}

TYPED_TEST(SharedMemoryInputTest, PackedInputPreservesExecutionMetadata) {
  TypeParam source = make_input<TypeParam>(make_sparse_role_offsets());
  source.input_params.meta.is_prefilling_.emplace(std::vector<uint8_t>{1});
  proto::PackedForwardInput packed;
  ASSERT_TRUE(source.to_packed_proto(&packed));
  TypeParam lazy;
  ASSERT_TRUE(lazy.from_packed_proto(packed));
  const TypeParam decoded =
      lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
  const auto& batch = decoded.input_params.meta.is_prefilling_;
  ASSERT_TRUE(batch);
  EXPECT_EQ(*batch, (std::vector<uint8_t>{1}));
}

TYPED_TEST(SharedMemoryInputTest,
           PackedProtoPreservesSparseIndexOffsetsAfterSourceRelease) {
  const LayerOffsets expected = make_sparse_role_offsets();
  TypeParam lazy_input;
  {
    TypeParam source = make_input<TypeParam>(expected);
    proto::PackedForwardInput packed_input;
    ASSERT_TRUE(source.to_packed_proto(&packed_input));
    ASSERT_TRUE(lazy_input.from_packed_proto(packed_input));
    source.transfer_kv_infos.clear();
    packed_input.mutable_payload()->assign(packed_input.payload().size(), '\0');
  }

  TypeParam decoded =
      lazy_input.to(torch::Device(torch::kCPU), torch::kFloat32);
  ASSERT_EQ(decoded.transfer_kv_infos.size(), 1);
  const auto& transfer = decoded.transfer_kv_infos.front();
  EXPECT_EQ(transfer.request_id, "sparse-index");
  EXPECT_TRUE(transfer.rank_local_mapping);
  expect_role_offsets(transfer.dst_virtual_kv_cache_layer_global_offsets,
                      expected);
  ASSERT_EQ(transfer.mappings.size(), 1);
  EXPECT_EQ(transfer.mappings.front().remote_ids,
            (std::vector<uint64_t>{8, 1, 9}));
}

TYPED_TEST(SharedMemoryInputTest,
           SharedMemoryReplacesSparseIndexOffsetsOnFollowingInput) {
  std::string name = "forward_input_offsets_" + std::to_string(getpid()) + "_" +
                     ::testing::UnitTest::GetInstance()
                         ->current_test_info()
                         ->test_suite_name();
  std::replace(name.begin(), name.end(), '/', '_');
  bool is_creator = false;
  constexpr size_t kSegmentBytes = 1 << 20;
  SharedMemoryTransport writer(
      name, kSegmentBytes, is_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(is_creator);
  SharedMemoryTransport reader(
      name, kSegmentBytes, is_creator, ForwardType::RAW_INPUT);
  ASSERT_FALSE(is_creator);
  const LayerOffsets expected = make_sparse_role_offsets();
  TypeParam source = make_input<TypeParam>(expected);
  ASSERT_TRUE(SharedMemoryTransport::can_write_input(source, kSegmentBytes));
  ASSERT_TRUE(writer.input_write(source));
  source.transfer_kv_infos.clear();

  TypeParam decoded;
  ASSERT_TRUE(reader.input_read(
      decoded,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  ASSERT_EQ(decoded.transfer_kv_infos.size(), 1);
  expect_role_offsets(decoded.transfer_kv_infos.front()
                          .dst_virtual_kv_cache_layer_global_offsets,
                      expected);

  const LayerOffsets shorter = {{{4096}, {8192}, {}}};
  source = make_input<TypeParam>(shorter);
  ASSERT_TRUE(writer.input_write(source));
  ASSERT_TRUE(reader.input_read(
      decoded,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  ASSERT_EQ(decoded.transfer_kv_infos.size(), 1);
  expect_role_offsets(decoded.transfer_kv_infos.front()
                          .dst_virtual_kv_cache_layer_global_offsets,
                      shorter);
}

TYPED_TEST(SharedMemoryInputTest,
           PackedInputPreservesNoncontiguousCpuTensorValues) {
  TypeParam source = make_input<TypeParam>({});
  source.token_ids = torch::tensor({11, 0, 23, 0}, torch::kInt32)
                         .slice(/*dim=*/0, /*start=*/0, /*end=*/4, /*step=*/2);
  source.positions = torch::tensor({0, 0, 1, 0}, torch::kInt32)
                         .slice(/*dim=*/0, /*start=*/0, /*end=*/4, /*step=*/2);
  ASSERT_FALSE(source.token_ids.is_contiguous());
  ASSERT_FALSE(source.positions.is_contiguous());
  proto::PackedForwardInput packed;
  ASSERT_TRUE(source.to_packed_proto(&packed));
  source.token_ids.zero_();
  source.positions.zero_();

  TypeParam lazy;
  ASSERT_TRUE(lazy.from_packed_proto(packed));
  const TypeParam decoded =
      lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
  EXPECT_TRUE(
      torch::equal(decoded.token_ids, torch::tensor({11, 23}, torch::kInt32)));
  EXPECT_TRUE(
      torch::equal(decoded.positions, torch::tensor({0, 1}, torch::kInt32)));
}

using VlmSharedMemoryInputTest = SharedMemoryInputTest<ForwardInput>;

TEST_F(VlmSharedMemoryInputTest,
       PackedVisualPayloadSurvivesSourceAndProtoRelease) {
  const auto expected = torch::arange(12, torch::kFloat32).reshape({3, 4});
  ForwardInput lazy(/*is_multimodal=*/true);
  {
    ForwardInput source = make_input<ForwardInput>({});
    source.input_params.multimodal.emplace();
    auto pixels = expected.clone();
    source.input_params.multimodal->mm_data.batch({MMData(
        MMType::IMAGE,
        MMItemVec{MMDataItem(MMType::IMAGE, {{"pixel_values", pixels}})})});
    proto::PackedForwardInput packed;
    ASSERT_TRUE(source.to_packed_proto(&packed));
    pixels.zero_();
    ASSERT_TRUE(lazy.from_packed_proto(packed));
  }
  const ForwardInput decoded =
      lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
  const auto pixels =
      decoded.input_params.multimodal->mm_data.get<torch::Tensor>(
          "pixel_values");
  ASSERT_TRUE(pixels.has_value());
  EXPECT_TRUE(torch::equal(*pixels, expected));
}

TEST_F(VlmSharedMemoryInputTest,
       SharedVisualPayloadSurvivesPublisherSourceRelease) {
  const auto expected = torch::arange(12, torch::kFloat32).reshape({3, 4});
  const std::string name = "/xllm_visual_input_" + std::to_string(getpid());
  bool creator = false;
  SharedMemoryTransport writer(
      name, /*size=*/1 << 20, creator, ForwardType::RAW_INPUT);
  SharedMemoryTransport reader(
      name, /*size=*/1 << 20, creator, ForwardType::RAW_INPUT);
  {
    ForwardInput source = make_input<ForwardInput>({});
    source.input_params.multimodal.emplace();
    auto pixels = expected.clone();
    source.input_params.multimodal->mm_data.batch({MMData(
        MMType::IMAGE,
        MMItemVec{MMDataItem(MMType::IMAGE, {{"pixel_values", pixels}})})});
    ASSERT_TRUE(writer.input_write(source));
    pixels.zero_();
  }
  ForwardInput decoded(/*is_multimodal=*/true);
  ASSERT_TRUE(reader.input_read(
      decoded,
      torch::Device(torch::kCPU),
      InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE));
  const auto pixels =
      decoded.input_params.multimodal->mm_data.get<torch::Tensor>(
          "pixel_values");
  ASSERT_TRUE(pixels.has_value());
  EXPECT_TRUE(torch::equal(*pixels, expected));
}

TYPED_TEST(SharedMemoryInputTest,
           AttachmentPreservesValuesAfterTransportRelease) {
  TypeParam source = make_input<TypeParam>({});
  source.token_ids = torch::tensor({11, 23}, torch::kInt32);
  proto::PackedForwardInput metadata;
  butil::IOBuf attachment;
  ASSERT_TRUE(source.to_packed_attachment(&metadata, attachment));
  EXPECT_TRUE(metadata.payload().empty());

  // Force the receive path to span several independently owned IOBuf blocks.
  std::string bytes;
  attachment.copy_to(&bytes);
  attachment.clear();
  butil::IOBuf fragmented;
  for (size_t offset = 0; offset < bytes.size(); offset += 7) {
    const size_t length = std::min(size_t{7}, bytes.size() - offset);
    char* block = new char[length];
    std::memcpy(block, bytes.data() + offset, length);
    ASSERT_EQ(fragmented.append_user_data(
                  block,
                  length,
                  [](void* data) { delete[] static_cast<char*>(data); }),
              0);
  }
  TypeParam lazy;
  ASSERT_TRUE(lazy.from_packed_attachment(metadata, fragmented));
  fragmented.clear();
  source.token_ids.zero_();
  const TypeParam decoded =
      lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
  EXPECT_TRUE(
      torch::equal(decoded.token_ids, torch::tensor({11, 23}, torch::kInt32)));
}

TYPED_TEST(SharedMemoryInputTest,
           AttachmentRetainsLargeTensorStorageAfterSourceRelease) {
  proto::PackedForwardInput metadata;
  butil::IOBuf attachment;
  std::string expected_payload;
  const void* tensor_storage = nullptr;
  {
    TypeParam source = make_input<TypeParam>({});
    source.token_ids = torch::arange(32768, torch::kInt32);
    tensor_storage = source.token_ids.const_data_ptr();
    proto::PackedForwardInput packed;
    ASSERT_TRUE(source.to_packed_proto(&packed));
    expected_payload = packed.payload();
    ASSERT_TRUE(source.to_packed_attachment(&metadata, attachment));
    bool retained_tensor_storage = false;
    for (size_t index = 0; index < attachment.backing_block_num(); ++index) {
      retained_tensor_storage |=
          attachment.backing_block(index).data() == tensor_storage;
    }
    EXPECT_TRUE(retained_tensor_storage);
  }
  std::string actual_payload;
  attachment.copy_to(&actual_payload);
  EXPECT_EQ(actual_payload, expected_payload);
  TypeParam lazy;
  ASSERT_TRUE(lazy.from_packed_attachment(metadata, attachment));
  attachment.clear();
  const TypeParam decoded =
      lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
  EXPECT_TRUE(
      torch::equal(decoded.token_ids, torch::arange(32768, torch::kInt32)));
}

TYPED_TEST(SharedMemoryInputTest,
           AttachmentMaterializesLargeNoncontiguousTensor) {
  proto::PackedForwardInput metadata;
  butil::IOBuf attachment;
  {
    TypeParam source = make_input<TypeParam>({});
    source.token_ids =
        torch::arange(65536, torch::kInt32)
            .slice(/*dim=*/0, /*start=*/0, /*end=*/65536, /*step=*/2);
    ASSERT_FALSE(source.token_ids.is_contiguous());
    ASSERT_TRUE(source.to_packed_attachment(&metadata, attachment));
    source.token_ids.zero_();
  }
  TypeParam lazy;
  ASSERT_TRUE(lazy.from_packed_attachment(metadata, attachment));
  attachment.clear();
  const TypeParam decoded =
      lazy.to(torch::Device(torch::kCPU), torch::kFloat32);
  EXPECT_TRUE(torch::equal(decoded.token_ids,
                           torch::arange(0, 65536, 2, torch::kInt32)));
}

TYPED_TEST(SharedMemoryInputTest, RejectsInvalidAttachmentEnvelope) {
  TypeParam source = make_input<TypeParam>({});
  proto::PackedForwardInput metadata;
  butil::IOBuf attachment;
  ASSERT_TRUE(source.to_packed_attachment(&metadata, attachment));
  TypeParam decoded;
  metadata.set_payload("ambiguous");
  EXPECT_FALSE(decoded.from_packed_attachment(metadata, attachment));
  metadata.clear_payload();
  butil::IOBuf truncated;
  truncated.append("short", 5);
  EXPECT_FALSE(decoded.from_packed_attachment(metadata, truncated));
  std::string bytes;
  attachment.copy_to(&bytes);
  bytes[sizeof(uint64_t)] ^= 1;
  butil::IOBuf wrong_version;
  wrong_version.append(bytes);
  EXPECT_FALSE(decoded.from_packed_attachment(metadata, wrong_version));
}

}  // namespace
}  // namespace xllm
