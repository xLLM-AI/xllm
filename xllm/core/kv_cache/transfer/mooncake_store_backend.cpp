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

#include "core/kv_cache/transfer/mooncake_store_backend.h"

#pragma push_macro("BLOCK_SIZE")
#include <Mooncake/mooncake-store/include/real_client.h>
#pragma pop_macro("BLOCK_SIZE")

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace xllm {

MooncakeStoreBackend::~MooncakeStoreBackend() { unregister_ranges(); }

bool MooncakeStoreBackend::init(const KVStoreConnectionConfig& config,
                                const std::vector<StoreBufferRange>& ranges) {
  const std::optional<std::vector<StoreBufferRange>> unique =
      unique_host_ranges(ranges);
  if (!unique.has_value()) {
    LOG(ERROR) << "Invalid Mooncake Host tensor registration ranges.";
    return false;
  }

  try {
    client_ptr_ = mooncake::RealClient::create();
    const int setup_result =
        client_ptr_->setup_real(config.localhost_name,
                                config.metadata_server,
                                /*global_segment_size=*/0,
                                /*local_buffer_size=*/0,
                                config.protocol,
                                config.rdma_devices,
                                config.master_server_address,
                                /*transfer_engine=*/nullptr,
                                /*ipc_socket_path=*/"",
                                /*enable_ssd_offload=*/false,
                                /*ssd_offload_path=*/"",
                                /*tenant_id=*/"default");
    if (setup_result != 0) {
      LOG(ERROR) << "Failed to initialize Mooncake RealClient: result="
                 << setup_result;
      client_ptr_.reset();
      return false;
    }
    replica_num_ = config.replica_num;
    registered_ranges_.reserve(unique->size());
    for (const StoreBufferRange& range : *unique) {
      const int register_result =
          client_ptr_->register_buffer(range.address, range.bytes);
      if (register_result != 0) {
        LOG(ERROR) << "Failed to register Mooncake Host tensor: result="
                   << register_result;
        unregister_ranges();
        client_ptr_.reset();
        return false;
      }
      registered_ranges_.emplace_back(range);
    }
  } catch (const std::exception& error) {
    LOG(ERROR) << "Mooncake RealClient initialization failed: " << error.what();
    unregister_ranges();
    client_ptr_.reset();
    return false;
  } catch (...) {
    LOG(ERROR) << "Mooncake RealClient initialization failed unexpectedly.";
    unregister_ranges();
    client_ptr_.reset();
    return false;
  }
  return true;
}

std::vector<uint8_t> MooncakeStoreBackend::batch_put(
    std::span<StoreTransfer> writes) {
  std::vector<uint8_t> statuses(writes.size(), 0);
  std::vector<std::string> keys;
  std::vector<std::vector<void*>> all_buffers;
  std::vector<std::vector<size_t>> all_sizes;
  keys.reserve(writes.size());
  all_buffers.reserve(writes.size());
  all_sizes.reserve(writes.size());
  for (auto& write : writes) {
    keys.emplace_back(write.key);
    all_buffers.emplace_back(std::move(write.buffer.addresses));
    all_sizes.emplace_back(std::move(write.buffer.sizes));
  }

  try {
    mooncake::ReplicateConfig rep_config;
    rep_config.replica_num = static_cast<size_t>(replica_num_);
    const std::vector<int> results = client_ptr_->batch_put_from_multi_buffers(
        keys, all_buffers, all_sizes, rep_config);
    if (results.size() > keys.size()) {
      LOG(ERROR) << "Mooncake Put returned extra result items.";
    }
    const size_t result_count = std::min(keys.size(), results.size());
    for (size_t result_index = 0; result_index < result_count; ++result_index) {
      statuses[result_index] = put_succeeded(results[result_index]) ? 1 : 0;
    }
  } catch (const std::exception& error) {
    LOG(ERROR) << "Mooncake Put failed: " << error.what();
  } catch (...) {
    LOG(ERROR) << "Mooncake Put failed unexpectedly.";
  }
  return statuses;
}

StoreKeyHits MooncakeStoreBackend::exists(
    const std::vector<std::string>& keys) {
  std::vector<int> results;
  try {
    results = client_ptr_->batchIsExist(keys);
  } catch (const std::exception& error) {
    return folly::makeUnexpected(std::string(error.what()));
  }
  if (results.size() != keys.size()) {
    return folly::makeUnexpected(std::string("Incomplete Mooncake key lookup"));
  }
  std::vector<uint8_t> hits;
  hits.reserve(results.size());
  for (const int32_t result : results) {
    if (result != 0 && result != 1) {
      return folly::makeUnexpected("Mooncake key lookup failed: " +
                                   std::to_string(result));
    }
    hits.emplace_back(static_cast<uint8_t>(result));
  }
  return hits;
}

StoreKeyHits MooncakeStoreBackend::batch_get(std::span<StoreTransfer> reads) {
  constexpr size_t kMaxResult = std::numeric_limits<int32_t>::max();
  std::vector<uint8_t> statuses(reads.size(), 1);
  std::vector<size_t> full_indices;
  std::vector<std::string> keys;
  std::vector<std::vector<void*>> addresses;
  std::vector<std::vector<size_t>> sizes;
  std::vector<size_t> expected;
  keys.reserve(reads.size());
  addresses.reserve(reads.size());
  sizes.reserve(reads.size());
  expected.reserve(reads.size());
  full_indices.reserve(reads.size());
  for (size_t i = 0; i < reads.size(); ++i) {
    auto& read = reads[i];
    auto& buffer = read.buffer;
    if (read.local_read_indices.empty()) {
      continue;
    }
    if (read.local_read_indices.size() != buffer.addresses.size()) {
      auto hit = get_components(read.key, buffer, read.local_read_indices);
      if (!hit.hasValue()) {
        return folly::makeUnexpected(std::move(hit).error());
      }
      statuses[i] = *hit;
      continue;
    }
    full_indices.push_back(i);
    keys.emplace_back(read.key);
    size_t bytes = 0;
    for (const size_t size : buffer.sizes) {
      if (size > kMaxResult - bytes) {
        return folly::makeUnexpected(
            std::string("Mooncake Get exceeds int32 result range"));
      }
      bytes += size;
    }
    expected.emplace_back(bytes);
    addresses.emplace_back(std::move(buffer.addresses));
    sizes.emplace_back(std::move(buffer.sizes));
  }
  if (keys.empty()) {
    return statuses;
  }
  std::vector<int> results;
  try {
    results = client_ptr_->batch_get_into_multi_buffers(
        keys, addresses, sizes, /*prefer_same_node=*/false);
  } catch (const std::exception& error) {
    return folly::makeUnexpected(std::string(error.what()));
  }
  auto hits = get_statuses(expected, results);
  if (!hits.hasValue()) {
    return hits;
  }
  for (size_t i = 0; i < hits->size(); ++i) {
    statuses[full_indices[i]] = (*hits)[i];
  }
  VLOG(1) << "[Mooncake][BatchGet] keys=" << keys.size()
          << ", hits=" << std::count(hits->begin(), hits->end(), uint8_t{1});
  return statuses;
}

namespace {
folly::Expected<bool, std::string> classify_get(size_t expected,
                                                int64_t result) {
  if (result == static_cast<int>(mooncake::ErrorCode::OBJECT_NOT_FOUND)) {
    return false;
  }
  if (result < 0 || static_cast<size_t>(result) != expected) {
    return folly::makeUnexpected("Mooncake Get expected " +
                                 std::to_string(expected) +
                                 " bytes, returned " + std::to_string(result));
  }
  return true;
}
}  // namespace

StoreKeyHits MooncakeStoreBackend::get_statuses(
    const std::vector<size_t>& expected,
    const std::vector<int>& results) {
  if (results.size() != expected.size()) {
    return folly::makeUnexpected(
        std::string("Incomplete Mooncake Get response"));
  }
  std::vector<uint8_t> hits;
  hits.reserve(results.size());
  for (size_t i = 0; i < results.size(); ++i) {
    auto hit = classify_get(expected[i], results[i]);
    if (!hit.hasValue()) {
      return folly::makeUnexpected(std::move(hit).error());
    }
    hits.emplace_back(*hit);
  }
  return hits;
}

bool MooncakeStoreBackend::put_succeeded(int result) {
  return result == 0 ||
         result == static_cast<int>(mooncake::ErrorCode::OBJECT_ALREADY_EXISTS);
}

// A Store object concatenates all components. Their physical Host pages can
// have different owners (e.g. replicated index state alongside sharded KV).
folly::Expected<bool, std::string> MooncakeStoreBackend::get_components(
    const std::string& key,
    const StoreBuffer& buffer,
    std::span<const size_t> indices) {
  std::vector<void*> destinations;
  std::vector<std::vector<std::string>> keys;
  std::vector<std::vector<std::vector<size_t>>> destination_offsets;
  std::vector<std::vector<std::vector<size_t>>> source_offsets;
  std::vector<std::vector<std::vector<size_t>>> sizes;
  size_t offset = 0;
  auto owner = indices.begin();
  for (size_t i = 0; i < buffer.sizes.size(); ++i) {
    if (owner != indices.end() && *owner == i) {
      destinations.push_back(buffer.addresses[i]);
      keys.push_back({key});
      destination_offsets.push_back({{0}});
      source_offsets.push_back({{offset}});
      sizes.push_back({{buffer.sizes[i]}});
      ++owner;
    }
    offset += buffer.sizes[i];
  }
  std::vector<std::vector<std::vector<int64_t>>> result;
  try {
    result = client_ptr_->get_into_ranges(
        destinations, keys, destination_offsets, source_offsets, sizes);
  } catch (const std::exception& error) {
    return folly::makeUnexpected(std::string(error.what()));
  }
  if (result.size() != indices.size()) {
    return folly::makeUnexpected(
        std::string("Incomplete Mooncake range Get response"));
  }
  bool all_present = true;
  for (size_t i = 0; i < indices.size(); ++i) {
    if (result[i].size() != 1 || result[i][0].size() != 1) {
      return folly::makeUnexpected(
          std::string("Invalid Mooncake range Get response"));
    }
    auto hit = classify_get(buffer.sizes[indices[i]], result[i][0][0]);
    if (!hit.hasValue()) {
      return hit;
    }
    all_present &= *hit;
  }
  return all_present;
}

void MooncakeStoreBackend::unregister_ranges() {
  if (client_ptr_ == nullptr) {
    return;
  }
  for (auto range_it = registered_ranges_.rbegin();
       range_it != registered_ranges_.rend();
       ++range_it) {
    try {
      const int unregister_result =
          client_ptr_->unregister_buffer(range_it->address);
      if (unregister_result != 0) {
        LOG(WARNING) << "Failed to unregister Mooncake Host tensor: result="
                     << unregister_result;
      }
    } catch (const std::exception& error) {
      LOG(WARNING) << "Failed to unregister Mooncake Host tensor: "
                   << error.what();
    } catch (...) {
      LOG(WARNING) << "Failed to unregister Mooncake Host tensor unexpectedly.";
    }
  }
  registered_ranges_.clear();
}

}  // namespace xllm
