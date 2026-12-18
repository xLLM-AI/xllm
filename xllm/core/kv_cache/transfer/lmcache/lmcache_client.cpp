/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/kv_cache/transfer/lmcache/lmcache_client.h"

#include <arpa/inet.h>
#include <curl/curl.h>
#include <folly/experimental/coro/Baton.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <nlohmann/json.hpp>
#include <thread>
#include <utility>

#include "core/kv_cache/block/block.h"
#include "core/util/timer.h"
#include "core/util/uuid.h"

namespace xllm::lmcache_client {
namespace {
size_t token_shift(const proto::StorePrefix& prefix, BlockType type) {
  return type != BlockType::LINEAR && prefix.lookahead() ? 1 : 0;
}

size_t append_config(char* src, size_t size, size_t count, void* data) {
  static_cast<std::string*>(data)->append(src, size * count);
  return size * count;
}

std::optional<Service> discover(const std::string& endpoint, long timeout_ms) {
  const auto url = "http://" + endpoint + "/config";
  std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(),
                                                           curl_easy_cleanup);
  if (!curl) {
    return std::nullopt;
  }
  std::string body;
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_PROXY, "");
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT_MS, timeout_ms);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, append_config);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &body);
  long status = 0;
  char* local = nullptr;
  char* remote = nullptr;
  if (curl_easy_perform(curl.get()) != CURLE_OK ||
      curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status) !=
          CURLE_OK ||
      status != 200 ||
      curl_easy_getinfo(curl.get(), CURLINFO_LOCAL_IP, &local) != CURLE_OK ||
      curl_easy_getinfo(curl.get(), CURLINFO_PRIMARY_IP, &remote) != CURLE_OK ||
      !local || !remote) {
    LOG(ERROR) << "Cannot discover LMCache at " << url;
    return std::nullopt;
  }

  // Use the server that answered discovery even when endpoint is a DNS name.
  const std::string host = std::strchr(remote, ':')
                               ? "[" + std::string(remote) + "]:"
                               : std::string(remote) + ":";
  try {
    const auto config = nlohmann::json::parse(body);
    const auto& mp_config = config.at("mp");
    const auto& p2p = mp_config.at("p2p_config");
    const auto port = mp_config.at("port").get<int64_t>();
    const auto peer = p2p.at("rpc_port").get<int64_t>();
    const auto chunk = mp_config.at("chunk_size").get<int64_t>();
    const auto advertise = p2p.at("advertise_url").get<std::string>();
    const auto& storage = config.at("storage_manager");
    const auto& memory = storage.at("l1_manager_config").at("memory_config");
    const auto capacity = memory.at("size_in_bytes").get<int64_t>();
    const auto alignment = memory.at("align_bytes").get<int64_t>();
    const auto watermark =
        storage.at("prefetch_inflight_watermark").get<double>();
    if (alignment <= 0 || capacity < alignment || watermark <= 0 ||
        watermark > 1 || capacity * watermark < 1) {
      LOG(ERROR) << "Invalid LMCache L1 capacity or prefetch watermark";
      return std::nullopt;
    }
    if (port <= 0 || port > UINT16_MAX || peer <= 0 || peer > UINT16_MAX ||
        chunk <= 0 || chunk > UINT32_MAX || advertise.empty() ||
        p2p.at("transfer_engine") != "mooncake_te" ||
        mp_config.at("hash_algorithm") != "blake3") {
      LOG(ERROR)
          << "LMCache requires blake3, mooncake_te and fixed MP and P2P ports";
      return std::nullopt;
    }
    return Service{
        .local_ip = local,
        .control = host + std::to_string(port),
        .peer = host + std::to_string(peer),
        .advertise_url = advertise,
        .chunk_size = static_cast<uint32_t>(chunk),
        .local = std::strcmp(local, remote) == 0,
        .l1_alignment = alignment,
        .prefetch_budget_bytes = static_cast<size_t>(capacity * watermark)};
  } catch (const nlohmann::json::exception& error) {
    LOG(ERROR) << "Invalid LMCache MP configuration (JSON error " << error.id
               << ")";
    return std::nullopt;
  }
}

std::shared_ptr<grpc::Channel> make_channel(const std::string& address) {
  grpc::ChannelArguments args;
  args.SetMaxReceiveMessageSize(-1);
  args.SetMaxSendMessageSize(-1);
  args.SetInt(GRPC_ARG_ENABLE_RETRIES, 0);
  return grpc::CreateCustomChannel(
      address, grpc::InsecureChannelCredentials(), args);
}

bool rpc_ok(const char* operation, const grpc::Status& status) {
  if (!status.ok()) {
    LOG(ERROR) << "LMCache " << operation << " failed: " << status.error_code()
               << " " << status.error_message();
  }
  return status.ok();
}

// The gRPC callback only signals completion. The awaiting task resumes on
// the prefetch executor and owns the context and messages until then.
class RpcCompletion final {
 public:
  auto callback() {
    return [this](grpc::Status status) {
      status_ = std::move(status);
      ready_.post();
    };
  }

  folly::coro::Task<bool> wait(const char* operation) {
    co_await ready_;
    co_return rpc_ok(operation, status_);
  }

 private:
  folly::coro::Baton ready_;
  grpc::Status status_;
};
}  // namespace

Client::Client(const KVStoreConnectionConfig& options)
    : id_(ShortUUID().random()), timeout_(options.timeout_ms) {
  auto service = discover(options.master_server_address, timeout_.count());
  if (!service) {
    return;
  }
  service_ = std::move(*service);
  const auto control = make_channel(service_.control);
  lookup_ = mp::LookupService::NewStub(control);
  transfer_ = mp::EngineDrivenService::NewStub(control);
  management_ = mp::ManagementService::NewStub(control);
  peer_ = mp::P2PService::NewStub(make_channel(service_.peer));
}

void Client::configure(grpc::ClientContext& context) const {
  context.AddMetadata("lmcache-client-id-bin", id_);
  if (timeout_.count() > 0) {
    context.set_deadline(std::chrono::system_clock::now() + timeout_);
  }
}

bool Client::register_layout(
    const mp::RegisterKvCacheEngineDrivenContextRequest& request) {
  mp::RegisterKvCacheEngineDrivenContextResponse response;
  grpc::ClientContext context;
  configure(context);
  if (!rpc_ok("RegisterKvCacheEngineDrivenContext",
              transfer_->RegisterKvCacheEngineDrivenContext(
                  &context, request, &response))) {
    return false;
  }
  if (service_.local) {
    service_.shm_name = response.shm_name();
    service_.pool_size = response.pool_size();
  }
  return true;
}

void Client::unregister_layout(int64_t instance_id) {
  mp::UnregisterKvCacheEngineDrivenContextRequest request;
  request.set_instance_id(instance_id);
  mp::UnregisterKvCacheEngineDrivenContextResponse response;
  grpc::ClientContext context;
  configure(context);
  rpc_ok("UnregisterKvCacheEngineDrivenContext",
         transfer_->UnregisterKvCacheEngineDrivenContext(
             &context, request, &response));
}

bool Client::ping(int64_t instance_id) {
  mp::PingRegisteredRequest request;
  request.set_instance_id(instance_id);
  request.set_registration_type("register_kv_cache_engine_driven_context");
  mp::PingRegisteredResponse response;
  grpc::ClientContext context;
  configure(context);
  return rpc_ok("PingRegistered",
                management_->PingRegistered(&context, request, &response)) &&
         response.registered();
}

folly::coro::Task<std::optional<int64_t>> Client::lookup(
    const mp::IpcCacheServerKey& key,
    const StoreLookupContext& control) {
  using Clock = StoreLookupContext::Clock;
  mp::LookupRequest request;
  *request.mutable_key() = key;
  request.set_tp_size(key.world_size());
  mp::LookupResponse response;
  grpc::ClientContext context;
  configure(context);
  if (control.deadline != Clock::time_point::max()) {
    context.set_deadline(std::chrono::system_clock::now() +
                         (control.deadline - Clock::now()));
  }
  Timer timer;
  RpcCompletion submit;
  lookup_->async()->Lookup(&context, &request, &response, submit.callback());
  if (!(co_await submit.wait("Lookup"))) {
    co_return std::nullopt;
  }
  mp::QueryPrefetchStatusRequest query;
  query.set_request_id(key.request_id());
  auto delay = std::chrono::milliseconds(1);
  for (uint64_t polls = 1;; ++polls) {
    if (control.stopped()) {
      // EndSession abandons an unconsumed prefetch and its locks.
      co_return key.start();
    }
    grpc::ClientContext poll_context;
    configure(poll_context);
    poll_context.set_deadline(context.deadline());
    mp::QueryPrefetchStatusResponse result;
    RpcCompletion poll;
    lookup_->async()->QueryPrefetchStatus(
        &poll_context, &query, &result, poll.callback());
    if (!(co_await poll.wait("QueryPrefetchStatus"))) {
      co_return std::nullopt;
    }
    // The first present count consumes the result, including a zero hit.
    if (!result.has_chunk_count()) {
      const auto remaining = control.deadline - Clock::now();
      if (remaining > Clock::duration::zero()) {
        co_await folly::futures::sleep(
            std::min(std::chrono::microseconds(delay),
                     std::chrono::ceil<std::chrono::microseconds>(remaining)));
      }
      delay = std::min(delay * 2, std::chrono::milliseconds(16));
      continue;
    }
    // In v0.5.9 this field carries the absolute token boundary, including
    // start.
    VLOG(1) << "[LMCache][Lookup] start=" << key.start()
            << ", end=" << key.end() << ", hit_tokens=" << result.chunk_count()
            << ", polls=" << polls << ", elapsed_us="
            << static_cast<int64_t>(timer.elapsed_microseconds());
    co_return result.chunk_count();
  }
}

folly::coro::Task<bool> Client::free_locks(const mp::IpcCacheServerKey& key) {
  mp::FreeLookupLocksRequest request;
  *request.mutable_key() = key;
  request.set_tp_size(key.world_size());
  mp::FreeLookupLocksResponse response;
  grpc::ClientContext context;
  configure(context);
  RpcCompletion rpc;
  lookup_->async()->FreeLookupLocks(
      &context, &request, &response, rpc.callback());
  co_return co_await rpc.wait("FreeLookupLocks");
}

folly::coro::Task<bool> Client::end_session(const std::string& id) {
  mp::EndSessionRequest request;
  request.set_request_id(id);
  mp::EndSessionResponse response;
  grpc::ClientContext context;
  configure(context);
  RpcCompletion rpc;
  lookup_->async()->EndSession(&context, &request, &response, rpc.callback());
  co_return co_await rpc.wait("EndSession");
}

bool Client::lock(const mp::P2pLookupAndLockRequest& request,
                  mp::P2pQueryLookupResultsResponse& response) {
  grpc::ClientContext context;
  configure(context);
  Timer timer;
  mp::P2pLookupAndLockResponse job;
  if (!rpc_ok("P2PLookupAndLock",
              peer_->P2PLookupAndLock(&context, request, &job))) {
    return false;
  }
  const auto submit_us = static_cast<int64_t>(timer.elapsed_microseconds());
  timer.reset();
  mp::P2pQueryLookupResultsRequest poll;
  poll.set_task_id(job.task_id());
  for (int32_t polls = 1;; ++polls) {
    grpc::ClientContext query;
    configure(query);
    query.set_deadline(context.deadline());
    if (!rpc_ok("P2PQueryLookupResults",
                peer_->P2PQueryLookupResults(&query, poll, &response))) {
      return false;
    }
    if (response.has_addresses()) {
      VLOG(1) << "[LMCache][Lock] task_id=" << job.task_id()
              << ", keys=" << request.keys_size() << ", polls=" << polls
              << ", submit_us=" << submit_us << ", query_us="
              << static_cast<int64_t>(timer.elapsed_microseconds());
      return true;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

bool Client::unlock(const mp::P2pUnlockObjectsRequest& request) {
  if (!request.keys_size()) {
    return true;
  }
  mp::P2pUnlockObjectsResponse response;
  grpc::ClientContext context;
  configure(context);
  return rpc_ok("P2PUnlockObjects",
                peer_->P2PUnlockObjects(&context, request, &response));
}

bool Client::reserve(const mp::P2pReserveWriteRequest& request,
                     mp::P2pReserveWriteResponse& response) {
  grpc::ClientContext context;
  configure(context);
  return rpc_ok("P2PReserveWrite",
                peer_->P2PReserveWrite(&context, request, &response));
}

bool Client::finish_write(const mp::P2pFinishWriteRequest& request,
                          mp::P2pFinishWriteResponse& response) {
  if (!request.keys_size()) {
    return true;
  }
  grpc::ClientContext context;
  configure(context);
  return rpc_ok("P2PFinishWrite",
                peer_->P2PFinishWrite(&context, request, &response));
}

size_t salt_index(const proto::StorePrefix& prefix,
                  BlockType type,
                  size_t end) {
  const auto& salts = prefix.multimodal_salts();
  const auto next = std::lower_bound(
      salts.begin(),
      salts.end(),
      end + token_shift(prefix, type),
      [](const auto& item, size_t limit) { return item.offset() < limit; });
  return next - salts.begin();
}

std::string page_salt(const proto::StorePrefix& prefix,
                      BlockType type,
                      size_t end) {
  const size_t count = salt_index(prefix, type, end);
  std::string salt = count ? prefix.multimodal_salts(count - 1).cache_salt()
                           : prefix.cache_salt();
  // The draft consumes [1, N+1), the target [0, N). Bind token 0 in the
  // salt so one native N-token range identifies both. Linear has no draft.
  if (token_shift(prefix, type)) {
    salt += "-mtp-" + std::to_string(prefix.token_ids(0));
  }
  return salt;
}

std::optional<mp::IpcCacheServerKey> make_key(
    const proto::StorePrefixLayout& layout,
    const proto::StorePrefix& prefix,
    BlockType type,
    size_t begin_page,
    size_t end_page) {
  const size_t shift = token_shift(prefix, type);
  const size_t tokens = prefix.token_ids_size();
  if (begin_page >= end_page || !layout.chunk_size() || tokens <= shift ||
      end_page > (tokens - shift) / layout.chunk_size()) {
    LOG(ERROR) << "Invalid LMCache token range or missing MTP draft input";
    return std::nullopt;
  }
  mp::IpcCacheServerKey key;
  key.set_model_name(layout.model_name());
  key.set_world_size(layout.world_size());
  key.set_start(begin_page * layout.chunk_size());
  key.set_end(end_page * layout.chunk_size());
  key.set_request_id(prefix.lookup_id() + "-" + layout.model_name() + "-" +
                     std::to_string(begin_page));
  key.set_cache_salt(page_salt(prefix, type, key.end()));
  auto& bytes = *key.mutable_token_bytes();
  bytes.resize(key.end() * sizeof(uint32_t));
  for (size_t i = 0; i < static_cast<size_t>(key.end()); ++i) {
    const uint32_t token =
        htonl(static_cast<uint32_t>(prefix.token_ids(i + shift)));
    std::memcpy(bytes.data() + i * sizeof(token), &token, sizeof(token));
  }
  return key;
}

}  // namespace xllm::lmcache_client
