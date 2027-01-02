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

#include "core/disaggregation/pd_service_impl.h"

#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "api_service/openai_json.h"
#include "common/options.h"
#include "core/common/types.h"
#include "core/disaggregation/pd_kv_response.h"
#include "core/disaggregation/pd_request_converter.h"
#include "core/disaggregation/pd_response.h"
#include "core/disaggregation/pd_scheduler.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/constrained/json_object_grammar.h"
#include "core/framework/request/request_output.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/util/tensor_codec.h"
#include "util/utils.h"

namespace xllm {
namespace {

bool set_cluster_link(DistributedWorkerManager* workers,
                      const proto::InstanceClusterInfo& request,
                      bool connect) {
  const int32_t size = request.cluster_ids_size();
  const int64_t dp_size = request.dp_size();
  const int32_t kv_split_size = request.kv_split_size();
  if (!workers || dp_size <= 0 || kv_split_size <= 0 || size == 0 ||
      size % (dp_size * kv_split_size) != 0 || request.addrs_size() != size ||
      request.ports_size() != size) {
    LOG(ERROR) << "Invalid source topology for " << request.instance_name();
    return false;
  }
  return workers->set_cluster_link(
      {request.cluster_ids().begin(), request.cluster_ids().end()},
      {request.addrs().begin(), request.addrs().end()},
      {request.ports().begin(), request.ports().end()},
      connect);
}

}  // namespace

PDServiceOptions make_pd_service_options(const Options& options,
                                         const ModelArgs& model_args) {
  PDServiceOptions response_options;
  if (options.enable_disagg_pd()) {
    response_options.enable_response_formatting = true;
    response_options.tool_parser_format =
        options.tool_call_parser().value_or("");
    response_options.reasoning_parser_format =
        options.reasoning_parser().value_or("");
    response_options.system_fingerprint =
        api_service::openai_system_fingerprint(options, &model_args);
  }
  return response_options;
}

PDServiceImpl::PDServiceImpl(PDScheduler& scheduler,
                             PDServiceOptions response_options)
    : scheduler_(scheduler),
      response_options_(std::move(response_options)),
      xservice_client_(XServiceClient::get_instance()) {
  CHECK(xservice_client_->initialize_done()) << "XServiceClient not init.";
}

std::shared_ptr<Request> PDServiceImpl::generate_request(
    const proto::DisaggRequest& req) {
  // Additional Decode sequences reuse the first sequence's cached prompt.
  if (req.best_of() > 1 && !scheduler_.options_.enable_prefix_cache()) {
    LOG(ERROR) << "best_of > 1 in disaggregated PD mode requires "
               << "enable_prefix_cache=true on the decode instance, "
               << "request_id=" << req.req_id()
               << ", best_of=" << req.best_of();
    return nullptr;
  }

  auto media = make_pd_media_data(req);
  if (!media) {
    LOG(ERROR) << "Invalid media spans in P/D request " << req.req_id();
    return nullptr;
  }
  std::shared_ptr<ServiceOutputFormatter> response_formatter;
  if (response_options_.enable_response_formatting) {
    response_formatter =
        make_decode_output_formatter(req,
                                     response_options_.tool_parser_format,
                                     response_options_.reasoning_parser_format,
                                     response_options_.system_fingerprint);
  }

  const bool json_object = req.json_object();
  const bool json_reasoning_enabled =
      json_object && req.json_reasoning_enabled();
  std::shared_ptr<const JsonObjectGrammar> grammar;
  if (json_object) {
    std::string grammar_error;
    grammar = json_object_grammar_cache_.get_or_create(
        *scheduler_.engine_->tokenizer(),
        scheduler_.engine_->model_args(),
        json_reasoning_enabled,
        grammar_error);
    if (!grammar) {
      LOG(ERROR) << "Failed to initialize json_object constraint: "
                 << grammar_error << ", request_id=" << req.req_id();
      return nullptr;
    }
  }

  // Queued outputs can outlive the RPC service during scheduler shutdown.
  // Capture the process-wide client without retaining the service.
  OutputCallback output_callback =
      [client = xservice_client_](const RequestOutput& output) {
        return client->generation(output);
      };

  OutputsFunc batch_output_callback =
      [client = xservice_client_](const std::vector<RequestOutput>& outputs) {
        return client->generations(outputs);
      };

  RequestState req_state(
      req.prompt(),
      {req.prompt_tokens().begin(), req.prompt_tokens().end()},
      make_pd_sampling_param(req),
      make_pd_scheduler_param(req),
      make_pd_stopping_checker(req),
      req.seq_capacity(),
      req.n(),
      req.best_of(),
      req.logprobs(),
      req.stream(),
      req.echo(),
      req.skip_special_tokens(),
      scheduler_.enable_schedule_overlap(),
      output_callback,
      batch_output_callback);
  req_state.mm_data = std::move(*media);
  req_state.retain_first_token = true;
  req_state.include_stop_str_in_output = req.include_stop_str_in_output();

  req_state.json_object_grammar = std::move(grammar);
  req_state.json_reasoning_enabled = json_reasoning_enabled;
  req_state.pd_reservation_id = req.reservation_id();
  req_state.response_formatter = std::move(response_formatter);
  return std::make_shared<Request>(req.req_id(),
                                   req.x_request_id(),
                                   req.x_request_time(),
                                   std::move(req_state),
                                   req.service_req_id(),
                                   req.source_xservice_addr());
}

void PDServiceImpl::release_reservation(
    const proto::ReleaseReservationRequest* request,
    proto::ReleaseReservationResponse* response) {
  const bool released = scheduler_.release_reservation(
      request->req_id(), request->reservation_id());
  response->set_result(released
                           ? proto::ReleaseReservationResponse::RELEASED
                           : proto::ReleaseReservationResponse::NOT_WAITING);
}

bool PDServiceImpl::append_vmm_kv_offsets(const std::vector<int32_t>& block_ids,
                                          proto::DisaggResponse* response) {
  if (block_ids.empty()) {
    return true;
  }

  std::vector<VirtualKVCacheLayerGlobalOffsets> layer_offsets;
  const bool offsets_available =
      DistributedVmmCoordinator::get_instance().get_vmm_kv_offsets(
          response->dp_rank(),
          scheduler_.kv_cache_manager_->model_id(),
          block_ids,
          layer_offsets);
  if (!offsets_available) {
    LOG(ERROR) << "Failed to get VirtualMemory offsets for request "
               << response->req_id();
    return false;
  }

  auto* layers = response->mutable_virtual_kv_cache_layer_global_offsets();
  layers->Reserve(layers->size() + static_cast<int32_t>(layer_offsets.size()));
  for (const auto& offsets : layer_offsets) {
    auto* layer = layers->Add();
    layer->mutable_k_offsets()->Add(offsets.k_offsets.begin(),
                                    offsets.k_offsets.end());
    layer->mutable_v_offsets()->Add(offsets.v_offsets.begin(),
                                    offsets.v_offsets.end());
    layer->mutable_index_offsets()->Add(offsets.index_offsets.begin(),
                                        offsets.index_offsets.end());
  }
  VLOG(5) << "VirtualMemory offsets added for request " << response->req_id()
          << ", num_blocks=" << block_ids.size()
          << ", num_layers=" << layer_offsets.size();
  return true;
}

void PDServiceImpl::decode_recv_new_requests(
    const proto::DisaggRequests* request,
    proto::DisaggResponses* response) {
  response->mutable_resps()->Reserve(response->resps_size() +
                                     request->reqs_size());
  for (const auto& req : request->reqs()) {
    auto* resp = response->add_resps();
    resp->set_req_id(req.req_id());

    if (req.best_of() < req.n() ||
        (response_options_.enable_response_formatting &&
         (req.service_req_id().empty() ||
          (req.response_type() != proto::CHAT_COMPLETION &&
           req.response_type() != proto::TEXT_COMPLETION) ||
          !xservice_client_->is_registered_service(
              req.source_xservice_addr())))) {
      LOG(ERROR) << "Invalid PD request metadata, request_id=" << req.req_id();
      resp->set_status_code(kDecodeAddNewInvalidRequestStatusCode);
      continue;
    }

    auto new_request = generate_request(req);
    if (new_request == nullptr) {
      resp->set_status_code(500);
      continue;
    }

    auto dest = scheduler_.reserve_decode_destination(new_request);
    if (!dest.hasValue()) {
      resp->set_status_code(dest.error().code() == StatusCode::INVALID_ARGUMENT
                                ? kDecodeAddNewPromptTooLongStatusCode
                                : 404);
      continue;
    }

    Sequence* sequence = new_request->sequences().front().get();
    resp->set_dp_rank(sequence->dp_rank());
    // Elastic peers resolve and pin each worker's actual pages when the
    // transfer starts. Only fixed arenas publish offsets at reservation time.
    const bool publish_offsets =
        scheduler_.kv_cache_manager_->uses_virtual_memory() &&
        !KVCacheConfig::get_instance().vmm_elastic();
    std::vector<int32_t> virtual_memory_block_ids;
    append_pd_kv_transfer_groups(
        sequence->kv_state(),
        has_linear_attention_layers(scheduler_.engine_->model_args()),
        resp,
        publish_offsets ? &virtual_memory_block_ids : nullptr);
    if (!append_vmm_kv_offsets(virtual_memory_block_ids, resp)) {
      resp->clear_groups();
      resp->set_status_code(500);
      continue;
    }

    // Publish the reservation only after its transfer metadata is complete.
    if (!std::move(**dest).publish_reservation(request->prefill_name())) {
      LOG(ERROR) << "Failed to schedule new decode instance request: "
                 << req.req_id();
      resp->clear_groups();
      resp->clear_virtual_kv_cache_layer_global_offsets();
      resp->set_status_code(500);
      continue;
    }
    resp->set_supports_media_handoff(true);
    resp->set_status_code(200);
  }
}

void PDServiceImpl::decode_recv_first_generation(
    const proto::DisaggGenerationsRequests* request,
    proto::Status* response,
    const BinaryPayload& attachment) {
  for (const auto& gen : request->multi_gens()) {
    if (gen.tokens().empty()) {
      response->set_ok(false);
      return;
    }

    const auto& wire_token = *gen.tokens().begin();
    Token first_token(wire_token.token_id());
    if (wire_token.has_logprob()) {
      first_token.logprob = wire_token.logprob();
      first_token.top_tokens = {
          wire_token.top_tokens().data(),
          static_cast<size_t>(wire_token.top_tokens_size())};
      first_token.top_logprobs = {
          wire_token.top_logprobs().data(),
          static_cast<size_t>(wire_token.top_logprobs_size())};
    }
    torch::Tensor mtp_bootstrap_embedding;
    if (gen.has_mtp_bootstrap_embedding()) {
      mtp_bootstrap_embedding =
          util::proto_to_torch(gen.mtp_bootstrap_embedding(), attachment);
      if (!mtp_bootstrap_embedding.defined()) {
        LOG(ERROR) << "Invalid MTP bootstrap embedding, request_id: "
                   << gen.req_id();
        response->set_ok(false);
        return;
      }
    }
    std::optional<PDPullSource> pull_source;
    if (gen.kv_cache_transfer_mode() == "PULL") {
      pull_source.emplace(PDPullSource{
          .dp_size_ = gen.dp_size(),
          .dp_rank_ = gen.dp_rank(),
          .cluster_ids_ = {gen.cluster_ids().begin(), gen.cluster_ids().end()},
          .addrs_ = {gen.addrs().begin(), gen.addrs().end()},
          .mappings_ = decode_pd_pull_source(gen),
      });
    }

    if (!scheduler_.decode_recv_first_generation(
            gen.req_id(),
            gen.reservation_id(),
            first_token,
            wire_token.time_to_first_token_latency_seconds(),
            gen.upstream_elapsed_seconds(),
            std::move(pull_source),
            std::move(mtp_bootstrap_embedding),
            gen.num_cached_tokens(),
            gen.mrope_position_delta())) {
      response->set_ok(false);
      return;
    }
  }

  response->set_ok(true);
}

void PDServiceImpl::link_instance(const proto::InstanceClusterInfo* request,
                                  proto::Status* response) {
  response->set_ok(
      set_cluster_link(scheduler_.distributed_worker_manager_.get(),
                       *request,
                       /*connect=*/true));
}

void PDServiceImpl::unlink_instance(const proto::InstanceClusterInfo* request,
                                    proto::Status* response) {
  for (auto& pending :
       scheduler_.pd_connector_->detach(request->instance_name())) {
    scheduler_.pd_connector_->retire(std::move(pending), false).get();
  }
  response->set_ok(
      set_cluster_link(scheduler_.distributed_worker_manager_.get(),
                       *request,
                       /*connect=*/false));
}

}  // namespace xllm
