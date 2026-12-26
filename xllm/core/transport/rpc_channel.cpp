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

#include "core/transport/rpc_channel.h"

#include <brpc/controller.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/global_flags.h"
#include "core/distributed_runtime/kv_cache_allocation_codec.h"
#include "core/distributed_runtime/worker_model_codec.h"
#include "core/kv_cache/transfer/kv_transport_codec.h"
#include "core/runtime/forward_input_encoding.h"
#include "runtime/forward_params.h"

namespace xllm {

namespace {
class InitModelClosure final : public google::protobuf::Closure {
 public:
  void Run() override;

  proto::Status response_;
  brpc::Controller controller_;
  folly::Promise<bool> promise_;
};

class ExecuteDITModelClosure final : public google::protobuf::Closure {
 public:
  void Run() override;

  proto::DITForwardResponse response_;
  brpc::Controller controller_;
  folly::Promise<std::optional<RawForwardOutput>> promise_;
};

class TransferBlocksClosure final : public google::protobuf::Closure {
 public:
  void Run() override;

  proto::TransferStatus response_;
  brpc::Controller controller_;
  folly::Promise<uint32_t> promise_;
};
}  // namespace

bool RpcChannel::init_brpc(const std::string& server_address) {
  brpc::ChannelOptions options;
  options.connection_type = "pooled";
  options.timeout_ms = -1;
  options.connect_timeout_ms = -1;
  options.max_retry = 3;

  if (channel_.Init(server_address.c_str(), /*load_balancer=*/"", &options) !=
      0) {
    LOG(ERROR) << "Failed to initialize brpc Channel";
    return false;
  }

  stub_ = std::make_unique<proto::DistributeWorker_Stub>(&channel_);
  return true;
}

bool RpcChannel::hello() {
  cache_allocation_version_.reset();
  supports_draft_cache_allocation_ = false;
  proto::Status req;
  proto::Status resp;
  brpc::Controller cntl;

  stub_->Hello(&cntl, &req, &resp, nullptr);
  if (cntl.Failed() || !resp.ok()) {
    LOG(ERROR) << "Hello request failed: " << cntl.ErrorText();
    return false;
  }
  if (resp.has_cache_allocation_version()) {
    cache_allocation_version_ = resp.cache_allocation_version();
    supports_draft_cache_allocation_ = resp.supports_draft_cache_allocation();
  }
  return true;
}

bool RpcChannel::check_health() {
  proto::Status req;
  proto::Status resp;
  brpc::Controller cntl;

  // Set a timeout for health check
  // check hang status: 10min(magic num)
  cntl.set_timeout_ms(600000);
  stub_->Hello(&cntl, &req, &resp, nullptr);
  if (cntl.Failed()) {
    LOG(WARNING) << "Health check failed: " << cntl.ErrorText();
    return false;
  }

  return resp.ok();
}

bool RpcChannel::allocate_kv_cache(const KVCacheAllocation& allocation,
                                   bool with_transfer) {
  if (allocation.layout &&
      cache_allocation_version_ != KVCacheAllocationCodec::kVersion) {
    LOG(ERROR) << "Worker does not support KV cache allocation v"
               << KVCacheAllocationCodec::kVersion;
    return false;
  }
  if (allocation.draft && !supports_draft_cache_allocation_) {
    LOG(ERROR) << "Worker does not support draft KV cache allocation";
    return false;
  }
  const KVCacheAllocationCodec codec;
  proto::AllocateKVCacheRequest request;
  const Status status = codec.encode(allocation, &request);
  if (!status.ok()) {
    LOG(ERROR) << status.message();
    return false;
  }

  proto::Status response;
  brpc::Controller cntl;
  if (with_transfer) {
    stub_->AllocateKVCacheWithTransfer(&cntl, &request, &response, nullptr);
  } else {
    stub_->AllocateKVCache(&cntl, &request, &response, nullptr);
  }
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << (with_transfer ? "AllocateKVCacheWithTransfer"
                                 : "AllocateKVCache")
               << " failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

void RpcChannel::get_store_key_layout(proto::StoreKeyLayout* layout) {
  proto::Empty req;
  brpc::Controller cntl;
  stub_->GetStoreKeyLayout(&cntl, &req, layout, nullptr);
  CHECK(!cntl.Failed()) << cntl.ErrorText();
}

void RpcChannel::get_cache_info(uint64_t& cluster_id,
                                std::string& addr,
                                uint16_t& port) {
  proto::Empty req;
  proto::CacheInfo resp;
  brpc::Controller cntl;

  stub_->GetCacheInfo(&cntl, &req, &resp, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "GetCacheInfo failed: " << cntl.ErrorText();
    return;
  }

  cluster_id = resp.cluster_id();
  addr = resp.addr();
  port = static_cast<uint16_t>(resp.listen_port());
}

bool RpcChannel::set_cluster_link(const std::vector<uint64_t>& cluster_ids,
                                  const std::vector<std::string>& addrs,
                                  const std::vector<uint16_t>& ports,
                                  bool link) {
  proto::ClusterInfo request;
  request.mutable_cluster_ids()->Add(cluster_ids.begin(), cluster_ids.end());
  request.mutable_addrs()->Add(addrs.begin(), addrs.end());
  request.mutable_ports()->Add(ports.begin(), ports.end());
  proto::Status response;
  brpc::Controller cntl;
  if (link) {
    stub_->LinkCluster(&cntl, &request, &response, /*done=*/nullptr);
  } else {
    stub_->UnlinkCluster(&cntl, &request, &response, /*done=*/nullptr);
  }
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << (link ? "LinkCluster" : "UnlinkCluster")
               << " failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool RpcChannel::set_p2p_link(const std::string& remote_addr, bool link) {
  proto::P2PLinkWorkerRequest request;
  request.set_remote_addr(remote_addr);
  proto::Status response;
  brpc::Controller cntl;
  if (link) {
    stub_->LinkP2P(&cntl, &request, &response, /*done=*/nullptr);
  } else {
    stub_->UnlinkP2P(&cntl, &request, &response, /*done=*/nullptr);
  }
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << (link ? "LinkP2P" : "UnlinkP2P")
               << " failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

void RpcChannel::init_model_async(const std::string& model_weights_path,
                                  int32_t random_seed,
                                  folly::Promise<bool>& promise,
                                  MasterStatus master_status) {
  proto::InitModelRequest request;

  request.set_model_weights_path(model_weights_path);
  request.set_random_seed(random_seed);
  request.set_master_status(master_status.to_proto());
  auto done = new InitModelClosure();
  done->promise_ = std::move(promise);
  stub_->InitModel(&done->controller_, &request, &done->response_, done);
}

std::tuple<int64_t, int64_t> RpcChannel::estimate_kv_cache_capacity() {
  proto::Empty req;
  proto::DeviceMemory mem;
  brpc::Controller cntl;

  stub_->ProfileDeviceMemory(&cntl, &req, &mem, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "estimate_kv_cache_capacity failed: " << cntl.ErrorText();
    return {};
  }
  return {mem.available_memory(), mem.total_memory()};
}

bool RpcChannel::pull_kv_blocks(
    const uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings) {
  proto::PullKVCacheRequest request;
  request.set_cluster_id(src_cluster_id);
  request.set_addr(src_addr);

  for (const KVTransferMapping& mapping : mappings) {
    proto::KVTransferMapping* proto_mapping = request.add_mappings();
    proto_mapping->set_group_id(mapping.group_id);
    ADD_VECTOR_TO_PROTO(proto_mapping->mutable_local_ids(), mapping.local_ids);
    ADD_VECTOR_TO_PROTO(proto_mapping->mutable_remote_ids(),
                        mapping.remote_ids);
  }

  proto::Status s;
  brpc::Controller cntl;
  stub_->PullKVCache(&cntl, &request, &s, nullptr);

  return !cntl.Failed() && s.ok();
}

void RpcChannel::warmup_process_group() {
  proto::Empty req;
  proto::Status s;
  brpc::Controller cntl;

  stub_->ProcessGroupTest(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "Process group warmup failed: " << cntl.ErrorText();
  }
}

void RpcChannel::transfer_kv_blocks(
    const std::vector<BlockTransferInfo>& block_transfer_info,
    folly::Promise<uint32_t>& promise) {
  proto::BlockTransferInfos pb_block_transfer_info;
  if (!block_transfer_info_to_proto(block_transfer_info,
                                    &pb_block_transfer_info)) {
    LOG(ERROR) << "transfer_kv_blocks fail: create proto fail!";
    promise.setValue(0);
    return;
  }

  auto done = new TransferBlocksClosure();
  done->promise_ = std::move(promise);
  stub_->TransferBlocks(
      &done->controller_, &pb_block_transfer_info, &done->response_, done);
}

void RpcChannel::transfer_kv_blocks(
    const uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  proto::BlockTransferInfos pb_block_transfer_info;
  CHECK(block_transfer_info_to_proto(
      batch_id, block_transfer_info, &pb_block_transfer_info))
      << "Failed to serialize H2D transfer for batch_id=" << batch_id;
  brpc::Controller cntl;
  proto::TransferStatus response;
  stub_->TransferBlocks(&cntl, &pb_block_transfer_info, &response, nullptr);
  CHECK(!cntl.Failed()) << "H2D transfer registration RPC failed for batch_id="
                        << batch_id << ": " << cntl.ErrorText();
  CHECK_EQ(response.success_cnt(), block_transfer_info.size())
      << "H2D transfer registration was not acknowledged for batch_id="
      << batch_id;
}

bool RpcChannel::wait_for_kv_blocks_transfer(uint64_t batch_id,
                                             bool writeback) {
  proto::WaitForKVBlocksTransferRequest request;
  request.set_batch_id(batch_id);
  request.set_writeback(writeback);
  proto::Status response;
  brpc::Controller controller;
  stub_->WaitForKVBlocksTransfer(
      &controller, &request, &response, /*done=*/nullptr);
  if (controller.Failed() || !response.ok()) {
    LOG(ERROR) << "Host KV completion RPC failed for batch_id=" << batch_id
               << ": " << controller.ErrorText();
    return false;
  }
  return true;
}

bool RpcChannel::sleep(MasterStatus master_status, uint64_t transition_id) {
  proto::SleepRequest req;
  proto::Status s;
  brpc::Controller cntl;

  req.set_master_status(master_status.to_proto());
  req.set_transition_id(transition_id);
  stub_->Sleep(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "Sleep failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool RpcChannel::wakeup(const WakeupOptions& options) {
  proto::Status s;
  brpc::Controller cntl;
  proto::WakeupRequest req;

  req.set_master_status(options.master_status.to_proto());
  req.set_transition_id(options.transition_id);
  req.mutable_remote_addrs()->Assign(options.remote_addrs.begin(),
                                     options.remote_addrs.end());
  for (const auto& segments : options.src_weight_segments) {
    auto* seg_list = req.add_src_weight_segments();
    for (const auto& seg : segments) {
      auto* proto_seg = seg_list->add_segments();
      proto_seg->set_offset(seg.offset);
      proto_seg->set_size(seg.size);
    }
  }
  stub_->Wakeup(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "Wakeup failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool RpcChannel::set_profile(bool is_start) {
  proto::Empty request;
  proto::Status response;
  brpc::Controller cntl;
  if (is_start) {
    stub_->StartProfile(&cntl, &request, &response, /*done=*/nullptr);
  } else {
    stub_->StopProfile(&cntl, &request, &response, /*done=*/nullptr);
  }
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << (is_start ? "StartProfile" : "StopProfile")
               << " failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

class ClientStreamReceiver final : public brpc::StreamInputHandler {
 private:
  std::shared_ptr<PrefetchResult> result_;
  std::vector<uint8_t> gated_hits_;
  std::vector<uint8_t> non_gated_hits_;
  size_t worker_index_ = 0;
  bool stop_sent_ = false;
  bool failed_ = false;

  void fail_and_close(brpc::StreamId id) {
    failed_ = true;
    result_->mark_worker_failed();
    brpc::StreamClose(id);
  }

  bool send_control(brpc::StreamId id, PrefetchControl control) {
    const uint8_t control_byte = static_cast<uint8_t>(control);
    butil::IOBuf response;
    response.append(&control_byte, sizeof(control_byte));
    if (brpc::StreamWrite(id, response) == 0) {
      stop_sent_ = control == PrefetchControl::STOP;
      return true;
    }
    LOG(ERROR) << "Failed to write Mooncake prefetch decision: worker="
               << worker_index_;
    fail_and_close(id);
    return false;
  }

 public:
  ClientStreamReceiver(std::shared_ptr<PrefetchResult> result,
                       size_t worker_index)
      : result_(std::move(result)), worker_index_(worker_index) {
    CHECK(result_ != nullptr);
    CHECK_LT(worker_index_, result_->worker_count());
    gated_hits_.resize(result_->batch_wire_size());
    non_gated_hits_.resize(result_->batch_wire_size());
  }

  int on_received_messages(brpc::StreamId id,
                           butil::IOBuf* const messages[],
                           size_t size) override {
    if (stop_sent_) {
      fail_and_close(id);
      return -1;
    }
    const size_t batch_size = result_->batch_wire_size();
    // The worker pads a short final batch to the configured batch size. The
    // result object validates the configured size and ignores padding units.
    if (size == 1 && messages[0]->length() == 1) {
      uint8_t code = 0;
      messages[0]->copy_to(&code, sizeof(code));
      if (code == kPrefetchReadError) {
        result_->mark_worker_failed();
        return send_control(id, PrefetchControl::STOP) ? 0 : -1;
      }
    }
    const size_t expected_bytes = batch_size * 2;
    if (size != 1 || messages[0]->length() != expected_bytes) {
      LOG(ERROR) << "Invalid Mooncake prefetch result frame: worker="
                 << worker_index_ << ", messages=" << size
                 << ", bytes=" << (size == 1 ? messages[0]->length() : 0)
                 << ", expected_bytes=" << expected_bytes;
      fail_and_close(id);
      return -1;
    }

    messages[0]->copy_to(gated_hits_.data(), gated_hits_.size());
    messages[0]->copy_to(
        non_gated_hits_.data(), non_gated_hits_.size(), gated_hits_.size());
    const std::optional<PrefetchControl> control = result_->record_batch_result(
        worker_index_, gated_hits_, non_gated_hits_);
    if (!control.has_value()) {
      LOG(ERROR) << "Unexpected Mooncake prefetch result: worker="
                 << worker_index_;
      fail_and_close(id);
      return -1;
    }
    if (!send_control(id, *control)) {
      return -1;
    }
    return 0;
  }

  void on_idle_timeout(brpc::StreamId id) override {
    if (stop_sent_) {
      brpc::StreamClose(id);
      return;
    }
    fail_and_close(id);
  }

  void on_failed(brpc::StreamId /*id*/,
                 int /*error_code*/,
                 const std::string& /*error_text*/) override {
    failed_ = true;
    result_->mark_worker_failed();
  }

  void on_closed(brpc::StreamId /*id*/) override {
    // STOP is sent only after a completed batch result. A transport close
    // without STOP does not certify that the remote write has finished.
    result_->mark_worker_ended(
        worker_index_, stop_sent_ && !failed_, /*worker_quiescent=*/stop_sent_);
    delete this;
  }
};

void RpcChannel::prefetch_from_storage(const StoragePrefetchRequest& request,
                                       std::shared_ptr<PrefetchResult> result,
                                       size_t worker_index) {
  CHECK(result != nullptr);
  proto::PrefetchRequest proto_request;
  if (!request.to_proto(&proto_request)) {
    LOG(ERROR) << "Failed to serialize Mooncake prefetch request.";
    result->mark_worker_ended(
        worker_index, /*worker_ok=*/false, /*worker_quiescent=*/true);
    return;
  }

  proto_request.set_batch_size(result->batch_wire_size());

  auto* receiver = new ClientStreamReceiver(result, worker_index);
  brpc::Controller cntl;
  brpc::StreamOptions stream_options;
  brpc::StreamId stream_id;
  proto::Status response;
  stream_options.handler = receiver;
  stream_options.idle_timeout_ms = result->stream_idle_timeout_ms();
  result->begin_worker_rpc(worker_index);
  if (brpc::StreamCreate(&stream_id, cntl, &stream_options) != 0) {
    LOG(ERROR) << "Failed to create Mooncake prefetch stream.";
    delete receiver;
    result->complete_worker_rpc(worker_index, /*rejected_before_start=*/true);
    return;
  }

  stub_->PrefetchFromStorage(&cntl, &proto_request, &response, nullptr);
  result->complete_worker_rpc(
      worker_index, /*rejected_before_start=*/!cntl.Failed() && !response.ok());
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << "Failed to connect Mooncake prefetch stream: "
               << cntl.ErrorText();
    result->mark_worker_failed();
    brpc::StreamClose(stream_id);
  }
}

namespace {
template <typename Response>
std::optional<RawForwardOutput> decode_token_rpc(brpc::Controller& controller,
                                                 const Response& response) {
  if (controller.Failed()) {
    const auto* method = controller.method();
    LOG(ERROR) << (method ? method->name() : "Token RPC") << " failed for "
               << controller.remote_side() << ": " << controller.ErrorText();
    return std::nullopt;
  }
  RawForwardOutput output;
  const BinaryPayload attachment(controller.response_attachment());
  bool decoded;
  if constexpr (std::is_same_v<Response, proto::VLMForwardResponse>) {
    decoded = decode_vlm_output(response, output, &attachment);
  } else {
    decoded = decode_llm_output(response, output, &attachment);
  }
  if (!decoded) {
    LOG(ERROR) << "Failed to decode worker token output";
    return std::nullopt;
  }
  return output;
}

template <typename Response>
class TokenModelClosure final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<TokenModelClosure> self(this);
    promise_.setValue(decode_token_rpc(controller_, response_));
  }

  Response response_;
  brpc::Controller controller_;
  folly::Promise<std::optional<RawForwardOutput>> promise_;
};
}  // namespace

std::optional<RawForwardOutput> RpcChannel::get_last_llm_step_result() {
  proto::Empty request;
  proto::LLMForwardResponse response;
  brpc::Controller controller;
  stub_->GetLastLLMStepResult(
      &controller, &request, &response, /*done=*/nullptr);
  return decode_token_rpc(controller, response);
}

std::optional<RawForwardOutput> RpcChannel::get_last_vlm_step_result() {
  proto::Empty request;
  proto::VLMForwardResponse response;
  brpc::Controller controller;
  stub_->GetLastVLMStepResult(
      &controller, &request, &response, /*done=*/nullptr);
  return decode_token_rpc(controller, response);
}

void RpcChannel::execute_model_async(
    const ForwardInput& input,
    folly::Promise<std::optional<RawForwardOutput>>& promise,
    ForwardInputEncoding* encoding) {
  auto execute = [&](auto request) {
    constexpr bool vlm =
        std::is_same_v<decltype(request), proto::VLMForwardRequest>;
    using Response = std::conditional_t<vlm,
                                        proto::VLMForwardResponse,
                                        proto::LLMForwardResponse>;
    auto done = std::make_unique<TokenModelClosure<Response>>();
    auto* packed = request.mutable_packed_input();
    auto& attachment = done->controller_.request_attachment();
    const bool encoded = encoding
                             ? encoding->encode(input, packed, attachment)
                             : input.to_packed_attachment(packed, attachment);
    if (!encoded) {
      LOG(ERROR) << "Failed to pack ForwardInput for remote execution";
      promise.setValue(std::nullopt);
      return;
    }
    done->promise_ = std::move(promise);
    auto* closure = done.release();
    if constexpr (vlm) {
      stub_->ExecuteVLMModel(
          &closure->controller_, &request, &closure->response_, closure);
    } else {
      stub_->ExecuteLLMModel(
          &closure->controller_, &request, &closure->response_, closure);
    }
  };
  if (input.uses_vlm_transport()) {
    execute(proto::VLMForwardRequest{});
  } else {
    execute(proto::LLMForwardRequest{});
  }
}

void RpcChannel::execute_dit_model_async(
    const DiTForwardInput& input,
    folly::Promise<std::optional<RawForwardOutput>>& promise) {
  proto::DITForwardRequest request;
  if (!input.to_packed_proto(request.mutable_packed_input())) {
    LOG(ERROR) << "Failed to pack DiTForwardInput for remote execution";
    promise.setValue(std::optional<RawForwardOutput>{});
    return;
  }
  auto* done = new ExecuteDITModelClosure();
  done->promise_ = std::move(promise);
  stub_->ExecuteDITModel(&done->controller_, &request, &done->response_, done);
}

void ExecuteDITModelClosure::Run() {
  std::unique_ptr<ExecuteDITModelClosure> self_guard(this);
  if (controller_.Failed()) {
    LOG(ERROR) << "ExecuteDITModel failed: " << controller_.ErrorText();
    promise_.setValue(std::optional<RawForwardOutput>{});
    return;
  }
  RawForwardOutput output;
  if (!decode_dit_output(response_, output)) {
    LOG(ERROR) << "Failed to decode DIT model output";
    promise_.setValue(std::optional<RawForwardOutput>{});
    return;
  }
  promise_.setValue(std::move(output));
}

void InitModelClosure::Run() {
  std::unique_ptr<InitModelClosure> self_guard(this);

  bool success = !controller_.Failed() && response_.ok();
  if (!success) {
    LOG(ERROR) << "Init_model_async failed, " << controller_.ErrorText();
  } else {
    LOG(INFO) << "Init_model_async succeed.";
  }
  promise_.setValue(success);
}

void TransferBlocksClosure::Run() {
  std::unique_ptr<TransferBlocksClosure> self_guard(this);

  if (controller_.Failed()) {
    promise_.setException(std::runtime_error(controller_.ErrorText()));
  } else {
    promise_.setValue(response_.success_cnt());
  }
}

}  // namespace xllm
