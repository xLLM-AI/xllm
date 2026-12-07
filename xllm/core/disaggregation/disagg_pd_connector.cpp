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

#include "core/disaggregation/disagg_pd_connector.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <butil/endpoint.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <utility>

#include "common/macros.h"
#include "core/disaggregation/pd_request_converter.h"
#include "core/distributed_runtime/kv_transfer_coordinator.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/config/service_config.h"
#include "core/framework/request/request.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#include "core/util/tensor_codec.h"
#include "core/util/tensor_helper.h"
#include "core/util/timer.h"
#include "core/util/utils.h"
#include "core/util/uuid.h"

namespace xllm {

std::unique_ptr<PDConnector> PDConnector::create(
    SchedulerTaskQueue& scheduler_tasks,
    KVCacheManager* cache,
    std::shared_ptr<KVTransferCoordinator> transport) {
  return std::make_unique<DisaggPDConnector>(
      scheduler_tasks, cache, std::move(transport));
}

bool has_rank_preserving_kv_groups(const proto::DisaggResponse& response) {
  return std::all_of(
      response.groups().begin(),
      response.groups().end(),
      [](const proto::KVTransferGroup& group) {
        const std::optional<BlockType> block_type =
            block_type_from_cache_group_id(group.group_id());
        return block_type.has_value() &&
               (block_type.value() == BlockType::KV ||
                !is_kv_split_cache_block_type(block_type.value()));
      });
}

namespace {

void send_reservation_release(const std::string& req_id,
                              const std::string& reservation_id,
                              const std::string& address) {
  constexpr int32_t kMaxAttempts = 3;
  constexpr int32_t kTimeoutMs = 1000;
  constexpr int32_t kBackoffMs = 50;
  brpc::Channel channel;
  brpc::ChannelOptions options;
  options.timeout_ms = kTimeoutMs;
  options.connect_timeout_ms = kTimeoutMs;
  options.max_retry = 0;
  if (channel.Init(address.c_str(), nullptr, &options) != 0) {
    LOG(ERROR) << "Decode reservation release failed, request_id=" << req_id
               << ", peer=" << address << ", channel initialization failed; "
               << "reservation may remain allocated";
    return;
  }
  proto::DisaggPDService_Stub stub(&channel);
  proto::ReleaseReservationRequest req;
  req.set_req_id(req_id);
  req.set_reservation_id(reservation_id);
  for (int32_t attempt = 1; attempt <= kMaxAttempts; ++attempt) {
    brpc::Controller cntl;
    proto::ReleaseReservationResponse resp;
    stub.ReleaseReservation(&cntl, &req, &resp, nullptr);
    if (!cntl.Failed() &&
        (resp.result() == proto::ReleaseReservationResponse::RELEASED ||
         resp.result() == proto::ReleaseReservationResponse::NOT_WAITING)) {
      LOG(INFO) << "Decode reservation release, request_id=" << req_id
                << ", peer=" << address << ", result=" << resp.result()
                << ", attempt=" << attempt;
      return;
    }
    LOG(WARNING) << "Decode reservation release retry, request_id=" << req_id
                 << ", peer=" << address << ", attempt=" << attempt
                 << ", result=" << resp.result()
                 << ", rpc_error=" << cntl.ErrorText();
    if (attempt < kMaxAttempts) {
      absl::SleepFor(absl::Milliseconds(kBackoffMs));
    }
  }
  LOG(ERROR) << "Decode reservation release exhausted retries, request_id="
             << req_id << ", peer=" << address
             << "; reservation may remain allocated";
}

void install_push_destination(Request& request,
                              const InstanceInfo& remote_info,
                              const proto::DisaggResponse& resp,
                              int32_t kv_split_size) {
  for (auto& sequence : request.sequences()) {
    TransferKVInfo info;
    info.request_id = request.request_id();
    info.rank_local_mapping =
        kv_split_size > 1 && has_rank_preserving_kv_groups(resp);
    info.mappings.reserve(resp.groups_size());
    for (const proto::KVTransferGroup& proto_group : resp.groups()) {
      KVTransferMapping mapping;
      mapping.group_id = proto_group.group_id();
      mapping.remote_ids.assign(proto_group.ids().begin(),
                                proto_group.ids().end());
      mapping.remote_shared_num = proto_group.remote_shared_num();
      info.mappings.emplace_back(std::move(mapping));
    }
    info.dp_rank = resp.dp_rank();
    info.remote_instance_info = remote_info;

    // VirtualMemory mode: save destination offsets from D-node
    if (resp.virtual_kv_cache_layer_global_offsets_size() > 0) {
      info.dst_virtual_kv_cache_layer_global_offsets.reserve(
          resp.virtual_kv_cache_layer_global_offsets_size());
      for (const auto& layer_offsets :
           resp.virtual_kv_cache_layer_global_offsets()) {
        VirtualKVCacheLayerGlobalOffsets layer;
        layer.k_offsets.assign(layer_offsets.k_offsets().begin(),
                               layer_offsets.k_offsets().end());
        layer.v_offsets.assign(layer_offsets.v_offsets().begin(),
                               layer_offsets.v_offsets().end());
        layer.index_offsets.assign(layer_offsets.index_offsets().begin(),
                                   layer_offsets.index_offsets().end());
        info.dst_virtual_kv_cache_layer_global_offsets.emplace_back(
            std::move(layer));
      }
      VLOG(5) << "Received VirtualMemory offsets from D-node for request "
              << request.request_id() << ", num_layers="
              << info.dst_virtual_kv_cache_layer_global_offsets.size();
    }

    sequence->kv_state().start_pd_send(std::move(info));
  }
}

}  // namespace

DisaggPDConnector::DisaggPDConnector(
    SchedulerTaskQueue& scheduler_tasks,
    KVCacheManager* cache,
    std::shared_ptr<KVTransferCoordinator> transport)
    : KVConnector(scheduler_tasks),
      cache_(cache),
      transport_(std::move(transport)) {}

proto::DisaggPDService_Stub* DisaggPDConnector::channel_for(
    const std::string& address) {
  std::lock_guard lock(channels_mutex_);
  auto it = channels_.find(address);
  if (it != channels_.end()) {
    return it->second.get();
  }
  auto channel = std::make_unique<brpc::Channel>();
  brpc::ChannelOptions options;
  options.timeout_ms = ServiceConfig::get_instance().rpc_channel_timeout_ms();
  options.max_retry = 3;
  if (channel->Init(address.c_str(), "", &options) != 0) {
    LOG(ERROR) << "Failed to initialize P/D channel to " << address;
    return nullptr;
  }
  auto stub = std::make_unique<proto::DisaggPDService_Stub>(
      channel.get(), google::protobuf::Service::STUB_OWNS_CHANNEL);
  channel.release();
  return channels_.emplace(address, std::move(stub)).first->second.get();
}

Status DisaggPDConnector::reserve_decode(Request& request,
                                         const InstanceInfo& prefill,
                                         const InstanceInfo& decode,
                                         bool push,
                                         int32_t& remote_status) {
  auto* stub = channel_for(decode.rpc_address);
  if (stub == nullptr) {
    return {StatusCode::UNKNOWN, "Fail to create rpc channel"};
  }
  if (request.state().pd_reservation_id.empty()) {
    request.state().pd_reservation_id = ShortUUID().random();
  }
  Timer decode_allocation_timer;
  proto::DisaggRequests reqs;
  proto::DisaggResponses resps;
  reqs.set_prefill_name(prefill.name);
  // The RPC supports batches; dispatch admits one request at a time.
  fill_pd_request(request, reqs.add_reqs());
  reqs.mutable_cluster_infos()->mutable_cluster_ids()->Add(
      prefill.cluster_ids.begin(), prefill.cluster_ids.end());
  reqs.mutable_cluster_infos()->mutable_addrs()->Add(prefill.addrs.begin(),
                                                     prefill.addrs.end());
  reqs.mutable_cluster_infos()->mutable_ports()->Add(prefill.ports.begin(),
                                                     prefill.ports.end());
  reqs.mutable_cluster_infos()->set_dp_size(prefill.dp_size);
  const double allocation_prepare_seconds =
      decode_allocation_timer.elapsed_seconds();

  brpc::Controller cntl;
  Timer allocation_rpc_timer;
  stub->AddNewRequests(&cntl, &reqs, &resps, nullptr);
  const double allocation_rpc_seconds = allocation_rpc_timer.elapsed_seconds();

  // An ambiguous RPC failure also needs a release at the endpoint that
  // received the allocation. A later discovery update cannot redirect it.
  const std::string endpoint =
      cntl.remote_side().port > 0
          ? butil::endpoint2str(cntl.remote_side()).c_str()
          : decode.rpc_address;
  if (cntl.Failed()) {
    request.state().decode_rpc_address = endpoint;
    LOG(ERROR) << "Decode reservation RPC failed for " << request.request_id()
               << ": " << cntl.ErrorText();
    return {StatusCode::UNKNOWN,
            "Failed to add new requests to decode instance"};
  }
  CHECK_EQ(resps.resps_size(), 1);
  const auto& response = resps.resps(0);
  remote_status = response.status_code();
  if (remote_status != 200) {
    return {};
  }
  request.state().decode_rpc_address = endpoint;
  if (!reqs.reqs(0).media_spans().empty() &&
      !response.supports_media_handoff()) {
    return {StatusCode::UNAVAILABLE,
            "The Decode instance does not support image handoff."};
  }
  if (push) {
    install_push_destination(request, decode, response, prefill.kv_split_size);
  }
  VLOG(1) << "Prefill Decode allocation request_id=" << request.request_id()
          << ", request_count=1"
          << ", prepare_ms=" << allocation_prepare_seconds * 1000.0
          << ", rpc_ms=" << allocation_rpc_seconds * 1000.0 << ", total_ms="
          << decode_allocation_timer.elapsed_seconds() * 1000.0;

  return {};
}

Status DisaggPDConnector::send_first_generation(
    Request& request,
    const InstanceInfo& prefill,
    const std::string& transfer_mode,
    bool include_linear,
    bool requires_bootstrap_hidden) {
  auto& sequence = *request.sequences().front();
  const auto source_operation = sequence.kv_state().pd_transfer();
  const auto source_lease =
      transfer_mode == "PULL" ? sequence.kv_state().retain_blocks() : nullptr;
  if (source_operation) {
    source_operation->wait_for_push();
  }
  if (request.cancelled()) {
    return {StatusCode::CANCELLED, "Request cancelled before decode handoff"};
  }
  Timer first_generation_timer;
  // TODO: support batch request later
  proto::DisaggGenerationsRequests gens;
  brpc::Controller cntl;
  auto gen = gens.mutable_multi_gens()->Add();
  gen->set_req_id(request.request_id());
  gen->set_reservation_id(request.state().pd_reservation_id);
  gen->set_mrope_position_delta(
      request.sequences().front()->get_mrope_position_delta());
  gen->set_x_request_id(request.x_request_id());
  gen->set_x_request_time(request.x_request_time());
  const size_t num_cached_tokens = request.num_prefix_cache_tokens();
  if (num_cached_tokens >
      static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    LOG(WARNING) << "Invalid num_cached_tokens on prefill, request_id: "
                 << request.request_id()
                 << ", num_cached_tokens: " << num_cached_tokens
                 << ". Falling back to 0.";
    gen->set_num_cached_tokens(0);
  } else {
    gen->set_num_cached_tokens(static_cast<int32_t>(num_cached_tokens));
  }
  if (request.sequences()[0]->first_token().has_value()) {
    auto token = gen->mutable_tokens()->Add();
    token->set_token_id(request.sequences()[0]->first_token().value().token_id);
    token->set_time_to_first_token_latency_seconds(
        request.sequences()[0]->time_to_first_token_latency_seconds());
    if (request.sequences()[0]
            ->first_token()
            .value()
            .token_logprob.has_value()) {
      token->set_logprob(
          request.sequences()[0]->first_token().value().token_logprob.value());
      token->set_has_logprob(true);
    } else {
      token->set_has_logprob(false);
    }
    ADD_VECTOR_TO_PROTO(
        token->mutable_top_tokens(),
        request.sequences()[0]->first_token().value().token_top_tokens);
    ADD_VECTOR_TO_PROTO(
        token->mutable_top_logprobs(),
        request.sequences()[0]->first_token().value().token_top_logprobs);
  }
  gen->set_kv_cache_transfer_mode(transfer_mode);
  // PUSH is completed before FirstGeneration. Only native PULL needs
  // source cache metadata in this request.
  if (transfer_mode == "PULL") {
    advertise_pull_source(
        *request.sequences().front(), prefill, include_linear, *gen);
  }
  if (requires_bootstrap_hidden) {
    torch::Tensor embedding =
        request.sequences()[0]->get_mtp_bootstrap_embedding();
    if (!embedding.defined()) {
      LOG(ERROR) << "Missing MTP bootstrap embedding, request_id: "
                 << request.request_id();
      return {StatusCode::UNKNOWN, "Missing MTP bootstrap embedding"};
    }
    torch::Tensor embedding_cpu = safe_to(embedding, torch::kCPU);
    // Match the large-output attachment threshold; keep small bootstrap
    // vectors inline to avoid extra IOBuf segments.
    constexpr size_t kAttachmentThreshold = 64 * 1024;
    auto* encoded_embedding = gen->mutable_mtp_bootstrap_embedding();
    const bool use_attachment = embedding_cpu.nbytes() >= kAttachmentThreshold;
    const bool encoded =
        use_attachment
            ? util::torch_to_proto(
                  embedding_cpu, encoded_embedding, cntl.request_attachment())
            : util::torch_to_proto(embedding_cpu, encoded_embedding);
    if (!encoded) {
      LOG(ERROR) << "Failed to serialize MTP bootstrap embedding, "
                 << "request_id: " << request.request_id();
      return {StatusCode::UNKNOWN,
              "Failed to serialize MTP bootstrap embedding"};
    }
    request.sequences()[0]->clear_mtp_bootstrap_embedding();
  }
  const double prepare_seconds = first_generation_timer.elapsed_seconds();
  auto* stub = channel_for(request.state().decode_rpc_address);
  if (stub == nullptr) {
    return {StatusCode::UNAVAILABLE,
            "Failed to create first generation channel"};
  }
  Timer rpc_timer;
  gen->set_upstream_elapsed_seconds(request.end_to_end_latency_seconds());
  proto::Status response;
  stub->FirstGeneration(&cntl, &gens, &response, nullptr);
  VLOG(1) << "Prefill first-generation request_id=" << request.request_id()
          << ", prepare_ms=" << prepare_seconds * 1000.0
          << ", rpc_ms=" << rpc_timer.elapsed_milliseconds()
          << ", total_ms=" << first_generation_timer.elapsed_milliseconds();
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << "FirstGeneration failed for " << request.request_id() << ": "
               << cntl.ErrorText() << ", accepted=" << response.ok();
    return {StatusCode::UNAVAILABLE,
            "Failed to send first generation to decode instance"};
  }
  request.state().decode_rpc_address.clear();
  if (source_operation) {
    source_operation->retire();
  }
  return {};
}

void DisaggPDConnector::release_remote(Request& request) {
  std::string address = std::move(request.state().decode_rpc_address);
  request.state().decode_rpc_address.clear();
  if (address.empty()) {
    return;
  }
  const std::string req_id = request.request_id();
  const std::string reservation_id = request.state().pd_reservation_id;
  if (reservation_id.empty()) {
    LOG(ERROR)
        << "Cannot release Decode reservation without identity, request_id="
        << req_id << ", peer=" << address;
    return;
  }

  // This request has been removed from the scheduling queue. LLMEngine::step
  // waits for every worker, whose step_internal waits for all PUSH futures
  // (also in overlap mode). Thus prior chunks cannot still write remote KV,
  // and this failed request cannot enter a later batch or FirstGeneration.
  // The release task only needs the reservation identity and endpoint.
  release_thread_.schedule([req_id, reservation_id, address] {
    send_reservation_release(req_id, reservation_id, address);
  });
}

void DisaggPDConnector::advertise_pull_source(
    Sequence& sequence,
    const InstanceInfo& prefill,
    bool include_linear,
    proto::DisaggGenerationsRequest& generation) {
  ADD_VECTOR_TO_PROTO(generation.mutable_cluster_ids(), prefill.cluster_ids);
  ADD_VECTOR_TO_PROTO(generation.mutable_addrs(), prefill.addrs);
  const auto& kv = sequence.kv_state();
  if (kv.has_multi_block_export()) {
    for (const BlockType block_type : kMultiBlockExportOrder) {
      const auto blocks = kv.blocks(block_type);
      if (blocks.empty()) {
        continue;
      }
      proto::KVTransferGroup* group = generation.add_source_groups();
      group->set_group_id(cache_group_id(block_type));
      group->mutable_ids()->Reserve(blocks.size());
      for (const Block& block : blocks) {
        if (block.is_valid()) {
          group->add_ids(static_cast<uint64_t>(block.id()));
        }
      }
    }
  } else {
    const Slice<Block> blocks = kv.blocks(/*type=*/BlockType::KV);
    proto::KVTransferGroup* group = generation.add_source_groups();
    group->set_group_id(cache_group_id(BlockType::KV));
    group->mutable_ids()->Reserve(blocks.size());
    for (const Block& block : blocks) {
      CHECK(block.is_valid());
      group->add_ids(static_cast<uint64_t>(block.id()));
    }
  }
  if (include_linear) {
    const int32_t linear_state_id = sequence.get_linear_state_slot_id();
    CHECK_GE(linear_state_id, 0)
        << "Prefill did not allocate a linear-state slot.";
    proto::KVTransferGroup* group = generation.add_source_groups();
    group->set_group_id(cache_group_id(BlockType::LINEAR));
    group->add_ids(static_cast<uint64_t>(linear_state_id));
  }
  generation.set_dp_size(prefill.dp_size);
  generation.set_dp_rank(sequence.dp_rank());
}

bool DisaggPDConnector::reserve(const std::shared_ptr<Request>& request,
                                const std::string& peer) {
  std::lock_guard lock(reservations_mutex_);
  const auto& id = request->request_id();
  return !cancelled_.contains(id, request->state().pd_reservation_id) &&
         waiting_.try_emplace(id, request, peer).second;
}

std::shared_ptr<Request> DisaggPDConnector::take_locked(
    const std::string& id,
    const std::string& reservation) {
  auto it = waiting_.find(id);
  if (it == waiting_.end() ||
      it->second.request->state().pd_reservation_id != reservation) {
    return nullptr;
  }
  auto request = std::move(it->second.request);
  waiting_.erase(it);
  return request;
}

std::shared_ptr<Request> DisaggPDConnector::claim(
    const std::string& id,
    const std::string& reservation) {
  std::lock_guard lock(reservations_mutex_);
  return take_locked(id, reservation);
}

std::shared_ptr<Request> DisaggPDConnector::cancel(
    const std::string& id,
    const std::string& reservation) {
  if (reservation.empty()) {
    return nullptr;
  }
  std::lock_guard lock(reservations_mutex_);
  cancelled_.record(id, reservation);
  return take_locked(id, reservation);
}

std::vector<std::shared_ptr<Request>> DisaggPDConnector::detach(
    const std::string& peer) {
  std::lock_guard lock(reservations_mutex_);
  std::vector<std::shared_ptr<Request>> requests;
  for (auto it = waiting_.begin(); it != waiting_.end();) {
    if (it->second.peer == peer) {
      requests.push_back(std::move(it->second.request));
      it = waiting_.erase(it);
    } else {
      ++it;
    }
  }
  return requests;
}

class DisaggPDConnector::DecodeReservation final
    : public PDConnector::Reservation {
 public:
  DecodeReservation(DisaggPDConnector& owner, std::shared_ptr<Request> request)
      : owner(owner), request(std::move(request)) {}
  ~DecodeReservation() override {
    if (request) {
      owner.retire(std::move(request), false).get();
    }
  }
  DisaggPDConnector& owner;
  std::shared_ptr<Request> request;
};

PDConnector::Allocation DisaggPDConnector::reserve_destination(
    const std::shared_ptr<Request>& request) {
  if (!cache_->reserve_pd_receive(request->sequences().front().get())) {
    return folly::makeUnexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "No Decode KV capacity"});
  }
  return std::unique_ptr<PDConnector::Reservation>(
      std::make_unique<DecodeReservation>(*this, request));
}

bool DisaggPDConnector::register_destination(
    std::unique_ptr<PDConnector::Reservation> dest,
    const std::string& peer) {
  auto& reserved = static_cast<DecodeReservation&>(*dest);
  if (!reserve(reserved.request, peer)) {
    return false;
  }
  reserved.request.reset();
  return true;
}

class DisaggPDConnector::PushPlan final : public TransferPlan {
 public:
  struct Write {
    std::shared_ptr<PDCacheTransfer> transfer;
    PDCacheTransfer::Chunk chunk;
  };

  PushPlan(DisaggPDConnector& owner,
           PushOption& options,
           std::vector<Write> writes,
           std::vector<TransferKVInfo> mappings)
      : TransferPlan(owner, options.dp_rank, options.batch.batch_id()),
        binding_(options.batch.bind_kv_transfers()),
        writes_(std::move(writes)),
        mappings_(std::move(mappings)) {}

 private:
  void dispatch(Done done) const override {
    auto binding = binding_.lock();
    if (!binding) {
      done({Outcome::CANCELLED, 0});
      return;
    }
    // The completion callback holds the plan and its source pages through
    // forward. A discarded input cannot advance the send cursor.
    auto commit = [this, receipt = completed_.get_future().share()] {
      for (const Write& write : writes_) {
        write.transfer->submit_push(write.chunk, receipt);
      }
    };
    auto finish = [done = std::move(done), count = mappings_.size()](bool ran) {
      done({ran ? Outcome::SUCCEEDED : Outcome::CANCELLED, ran ? count : 0});
    };
    binding->bind_push(
        std::move(mappings_), std::move(commit), std::move(finish));
  }

  void finish(const Result&) const override { completed_.set_value(); }

  std::weak_ptr<BatchKVTransfers> binding_;
  std::vector<Write> writes_;
  mutable std::vector<TransferKVInfo> mappings_;
  mutable std::promise<void> completed_;
};

KVConnector::BuildResult DisaggPDConnector::build_transfer_plan(
    TransferOption&& option) {
  auto* push = dynamic_cast<PushOption*>(&option);
  if (!push) {
    return folly::makeUnexpected(
        Status{StatusCode::INVALID_ARGUMENT, "Expected a P/D PUSH option"});
  }
  std::vector<TransferKVInfo> mappings;
  std::vector<PushPlan::Write> writes;
  const size_t batch_size = push->batch.size();
  const auto& budgets = push->batch.get_allowed_max_tokens();
  mappings.reserve(batch_size);
  writes.reserve(batch_size);
  for (size_t i = 0; i < batch_size; ++i) {
    Sequence* sequence = push->batch[i];
    auto& kv = sequence->kv_state();
    const auto& transfer = kv.pd_transfer();
    if (!sequence->is_prefill_stage() || !transfer) {
      continue;
    }
    const size_t end =
        std::min(sequence->num_tokens(), kv.kv_cache_tokens_num() + budgets[i]);
    auto chunk =
        kv.prepare_pd_push(static_cast<uint32_t>(end), push->kv_split_size);
    const bool has_write = std::ranges::any_of(
        chunk.info.mappings, [](const KVTransferMapping& mapping) {
          return !mapping.local_ids.empty();
        });
    if (has_write) {
      mappings.emplace_back(std::move(chunk.info));
    }
    if (has_write || !chunk.next_block_indices.empty()) {
      writes.emplace_back(PushPlan::Write{transfer, std::move(chunk)});
    }
  }
  if (writes.empty()) {
    return Plan{};
  }
  return Plan(std::make_shared<PushPlan>(
      *this, *push, std::move(writes), std::move(mappings)));
}

void DisaggPDConnector::bind_batch(BatchGroup& batches,
                                   uint32_t kv_split_size) {
  for (size_t rank = 0; rank < batches.size(); ++rank) {
    auto built =
        build_transfer_plan(PushOption(rank, batches[rank], kv_split_size));
    CHECK(built.hasValue());
    if (*built) {
      const auto status = submit(std::move(*built));
      CHECK(status.ok()) << status.message();
    }
  }
}

bool DisaggPDConnector::complete_receive(
    Request& request,
    Sequence& sequence,
    const std::string& transfer_mode,
    int32_t src_dp_size,
    int32_t src_dp_rank,
    const std::vector<uint64_t>& src_cluster_ids,
    const std::vector<std::string>& src_addrs,
    std::vector<KVTransferMapping> mappings) {
  const auto receive = sequence.kv_state().pd_transfer();
  if (transfer_mode == "PULL") {
    Timer pull_timer;
    if (!receive->prepare_pull(std::move(mappings))) {
      return false;
    }
    CHECK(transport_);
    if (!transport_->pull_kv_blocks(src_dp_size,
                                    src_dp_rank,
                                    src_cluster_ids,
                                    src_addrs,
                                    sequence.dp_rank(),
                                    receive->info().mappings)) {
      LOG(ERROR) << "Failed to pull KV blocks, request_id: "
                 << request.request_id();
      return false;
    }
    VLOG(1) << "Decode KV restore request_id=" << request.request_id()
            << ", pull_ms=" << pull_timer.elapsed_milliseconds();
  }
  return !request.cancelled() &&
         cache_->complete_pd_receive(&sequence, receive);
}

std::future<void> DisaggPDConnector::retire(std::shared_ptr<Request> request,
                                            bool cache_prefix) {
  std::promise<void> released;
  auto receipt = released.get_future();
  scheduler_tasks_.post([this,
                         request = std::move(request),
                         cache_prefix,
                         released = std::move(released)]() mutable {
    if (cache_prefix) {
      cache_->deallocate(request.get());
    } else {
      for (const auto& sequence : request->sequences()) {
        if (sequence) {
          cache_->deallocate_without_cache(sequence.get());
        }
      }
    }
    released.set_value();
  });
  return receipt;
}

}  // namespace xllm
