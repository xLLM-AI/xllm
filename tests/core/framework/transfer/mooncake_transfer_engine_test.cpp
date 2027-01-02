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

#include "core/framework/transfer/mooncake_transfer_engine.h"

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <google/protobuf/descriptor.pb.h>
#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <utility>

#include "core/framework/transfer/mooncake_session_service.h"
#include "core/util/scope_guard.h"
#include "tests/core/framework/transfer/mooncake_transfer_engine_test_peer.h"

namespace xllm {

namespace {

class RecordingClosure final : public google::protobuf::Closure {
 public:
  void Run() override { ran = true; }
  bool ran = false;
};

class RecordingExtension final : public proto::MooncakeTransferEngineService {
 public:
  void SetCachePeer(google::protobuf::RpcController* /*controller*/,
                    const proto::CachePeerRequest* /*request*/,
                    proto::Status* response,
                    google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    response->set_ok(true);
    ++calls;
  }
  int32_t calls = 0;
};

}  // namespace

TEST(MooncakeTransferEngineServiceTest, OpenSessionRejectsMissingAddr) {
  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  proto::Status response;
  brpc::Controller cntl;

  service.OpenSession(&cntl, &request, &response, nullptr);

  EXPECT_FALSE(response.ok());
}

TEST(MooncakeTransferEngineServiceTest, CloseSessionRejectsMissingAddr) {
  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  proto::Status response;
  brpc::Controller cntl;

  service.CloseSession(&cntl, &request, &response, nullptr);

  EXPECT_FALSE(response.ok());
}

TEST(MooncakeTransferEngineServiceTest, CloseSessionWithoutHandleReturnsTrue) {
  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  request.set_addr("127.0.0.1:5001");
  proto::Status response;
  brpc::Controller cntl;

  service.CloseSession(&cntl, &request, &response, nullptr);

  EXPECT_TRUE(response.ok());
}

TEST(MooncakeTransferEngineServiceTest,
     ExtensionUsesExistingServiceDescriptor) {
  MooncakeTransferEngineService service;
  auto extension = std::make_shared<RecordingExtension>();
  service.register_rpc_service(extension);
  service.register_rpc_service(extension);
  proto::CachePeerRequest request;
  proto::Status response;
  brpc::Controller controller;
  RecordingClosure done;

  service.CallMethod(service.GetDescriptor()->FindMethodByName("SetCachePeer"),
                     &controller,
                     &request,
                     &response,
                     &done);

  EXPECT_FALSE(controller.Failed());
  EXPECT_TRUE(response.ok());
  EXPECT_EQ(extension->calls, 1);
  EXPECT_TRUE(done.ran);
}

TEST(MooncakeTransferEngineServiceTest,
     RetainsExtensionUntilServiceIsDestroyed) {
  std::weak_ptr<RecordingExtension> weak_extension;
  {
    MooncakeTransferEngineService service;
    auto extension = std::make_shared<RecordingExtension>();
    weak_extension = extension;
    service.register_rpc_service(std::move(extension));
    EXPECT_FALSE(weak_extension.expired());
    proto::CachePeerRequest request;
    proto::Status response;
    brpc::Controller controller;
    service.CallMethod(
        service.GetDescriptor()->FindMethodByName("SetCachePeer"),
        &controller,
        &request,
        &response,
        nullptr);
    EXPECT_TRUE(response.ok());
  }
  EXPECT_TRUE(weak_extension.expired());
}

TEST(MooncakeTransferEngineServiceTest, MissingExtensionFailsAndCompletesRpc) {
  MooncakeTransferEngineService service;
  proto::CachePeerRequest request;
  proto::Status response;
  brpc::Controller controller;
  RecordingClosure done;

  service.CallMethod(service.GetDescriptor()->FindMethodByName("SetCachePeer"),
                     &controller,
                     &request,
                     &response,
                     &done);

  EXPECT_TRUE(controller.Failed());
  EXPECT_TRUE(done.ran);
}

TEST(MooncakeTransferEngineServiceTest, RejectsRequestAndResponseTypeMismatch) {
  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  proto::Status response;
  proto::Empty wrong_message;
  const auto* method = service.GetDescriptor()->FindMethodByName("OpenSession");
  brpc::Controller request_controller;
  RecordingClosure request_done;
  service.CallMethod(
      method, &request_controller, &wrong_message, &response, &request_done);
  EXPECT_TRUE(request_controller.Failed());
  EXPECT_TRUE(request_done.ran);

  brpc::Controller response_controller;
  RecordingClosure response_done;
  service.CallMethod(
      method, &response_controller, &request, &wrong_message, &response_done);
  EXPECT_TRUE(response_controller.Failed());
  EXPECT_TRUE(response_done.ran);
}

TEST(MooncakeTransferEngineServiceTest, RejectsMethodFromAnotherService) {
  google::protobuf::FileDescriptorProto file;
  file.set_name("other_transfer_service.proto");
  file.add_message_type()->set_name("Message");
  auto* service_descriptor = file.add_service();
  service_descriptor->set_name("OtherService");
  auto* method_descriptor = service_descriptor->add_method();
  method_descriptor->set_name("OpenSession");
  method_descriptor->set_input_type(".Message");
  method_descriptor->set_output_type(".Message");
  google::protobuf::DescriptorPool pool;
  const auto* descriptor = pool.BuildFile(file);
  ASSERT_NE(descriptor, nullptr);

  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  proto::Status response;
  brpc::Controller controller;
  RecordingClosure done;
  service.CallMethod(descriptor->service(0)->method(0),
                     &controller,
                     &request,
                     &response,
                     &done);

  EXPECT_TRUE(controller.Failed());
  EXPECT_TRUE(done.ran);
}

TEST(MooncakeTransferEngineServiceTest, MissingArgumentsCompleteRpc) {
  MooncakeTransferEngineService service;
  const auto* method = service.GetDescriptor()->FindMethodByName("OpenSession");
  proto::SessionInfo request;
  proto::Status response;
  for (int32_t missing = 0; missing < 4; ++missing) {
    brpc::Controller controller;
    RecordingClosure done;
    service.CallMethod(missing == 0 ? nullptr : method,
                       missing == 1 ? nullptr : &controller,
                       missing == 2 ? nullptr : &request,
                       missing == 3 ? nullptr : &response,
                       &done);
    EXPECT_TRUE(done.ran);
    if (missing != 1) {
      EXPECT_TRUE(controller.Failed());
    }
  }
}

TEST(MooncakeTransferEngineTest, SharedPageLeasesAndSparseLoopbackTransfers) {
  constexpr size_t kPage = 4096;
  alignas(kPage) std::array<uint8_t, 3 * kPage> source{};
  alignas(kPage) std::array<uint8_t, 3 * kPage> destination{};
  auto local = std::make_unique<TransferEngine>();
  TransferEngine remote;
  ASSERT_TRUE(MooncakeTransferEngineTestPeer::start_loopback(*local));
  ASSERT_TRUE(MooncakeTransferEngineTestPeer::start_loopback(remote));
  auto& core = MooncakeTransferEngineCore::get_instance();
  ASSERT_EQ(core.engine(), nullptr);
  MooncakeTransferEngineTestPeer::set_engine(std::move(local));
  ScopeGuard reset([] { MooncakeTransferEngineTestPeer::set_engine(nullptr); });
  MooncakeTransferEngine transfer(/*listen_port=*/0, torch::kCPU);
  const std::string address = remote.getLocalIpAndPort();
  ASSERT_TRUE(transfer.open_session("", address));
  ScopeGuard close([&] { transfer.close_session("", address); });

  auto pin = std::make_shared<uint8_t>(0);
  std::weak_ptr<uint8_t> first_pin = pin;
  auto first = core.register_pages(
      source.data(), kPage, {2 * kPage, 0, 0}, std::move(pin));
  ASSERT_NE(first, nullptr);
  ASSERT_FALSE(first_pin.expired());
  auto second = core.register_pages(
      source.data(), kPage, {0}, std::make_shared<uint8_t>(0));
  ASSERT_NE(second, nullptr);
  EXPECT_FALSE(core.unregister_memory(source.data()));

  // Link before publishing the buffers and register in reverse address order.
  // The middle page of each arena must never be touched.
  ASSERT_EQ(remote.registerLocalMemory(destination.data() + 2 * kPage, kPage),
            0);
  ASSERT_EQ(remote.registerLocalMemory(destination.data(), kPage), 0);
  const auto move = [&](const std::vector<ByteRegion>& regions,
                        MooncakeTransferEngine::MoveOpcode opcode) {
    return transfer.move_page_ranges(
        address,
        reinterpret_cast<uint64_t>(source.data()),
        reinterpret_cast<uint64_t>(destination.data()),
        regions,
        opcode);
  };
  using Opcode = MooncakeTransferEngine::MoveOpcode;
  source[kPage - 1] = 17;
  source[2 * kPage] = 23;
  std::vector<ByteRegion> fragments{
      {.local_offset = kPage - 1, .remote_offset = 2 * kPage + 1, .length = 1},
      {.local_offset = 2 * kPage, .remote_offset = kPage - 2, .length = 2}};
  auto invalid = fragments;
  invalid.back().remote_offset = kPage - 1;
  EXPECT_FALSE(move(invalid, Opcode::WRITE));
  EXPECT_EQ(destination[2 * kPage + 1], 0);
  ASSERT_TRUE(move(fragments, Opcode::WRITE));
  EXPECT_EQ(destination[2 * kPage + 1], 17);
  EXPECT_EQ(destination[kPage - 2], 23);
  EXPECT_EQ(destination[kPage], 0);
  first.reset();
  EXPECT_TRUE(first_pin.expired());
  EXPECT_TRUE(core.is_memory_registered(source.data(), kPage));
  EXPECT_FALSE(core.is_memory_registered(source.data() + 2 * kPage, kPage));
  EXPECT_FALSE(move(fragments, Opcode::READ));
  fragments.pop_back();
  destination[2 * kPage + 1] = 31;
  ASSERT_TRUE(move(fragments, Opcode::READ));
  EXPECT_EQ(source[kPage - 1], 31);
  second.reset();
  EXPECT_FALSE(core.is_memory_registered(source.data(), kPage));
  EXPECT_EQ(remote.unregisterLocalMemory(destination.data()), 0);
  EXPECT_EQ(remote.unregisterLocalMemory(destination.data() + 2 * kPage), 0);
}

TEST(MooncakeTransferEngineTest, FailedRegistrationDoesNotRetainMappingLease) {
  auto lifetime = std::make_shared<uint8_t>(0);
  std::weak_ptr<uint8_t> weak_lifetime = lifetime;
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();

  EXPECT_FALSE(core.register_memory(nullptr, /*bytes=*/1, std::move(lifetime)));

  EXPECT_TRUE(weak_lifetime.expired());
  EXPECT_FALSE(core.is_memory_registered(nullptr, /*bytes=*/1));
  EXPECT_TRUE(core.unregister_memory(nullptr));
}

TEST(MooncakeTransferEngineTest,
     ShutdownReleasesRpcExtensionsAndAllowsRepeatedCleanup) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  auto extension = std::make_shared<RecordingExtension>();
  const std::weak_ptr<RecordingExtension> weak_extension = extension;
  core.register_rpc_service(std::move(extension));
  ASSERT_FALSE(weak_extension.expired());

  core.shutdown();

  EXPECT_TRUE(weak_extension.expired());
  EXPECT_FALSE(core.is_initialized());
  EXPECT_EQ(core.engine(), nullptr);
  core.shutdown();
  EXPECT_TRUE(core.close_session("", "127.0.0.1:5001"));
  EXPECT_EQ(core.get_handle("127.0.0.1:5001"), static_cast<SegmentHandle>(-1));
}

}  // namespace xllm
