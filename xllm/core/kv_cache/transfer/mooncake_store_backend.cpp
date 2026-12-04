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

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace xllm {

std::string make_store_local_hostname(const std::string& configured,
                                      uint32_t worker_id) {
  constexpr uint32_t kDefaultPort = 12345;
  if (configured.empty()) {
    return "127.0.0.1:" + std::to_string(kDefaultPort + worker_id);
  }

  std::string host = configured;
  uint32_t port = kDefaultPort;
  size_t host_end = std::string::npos;
  size_t port_begin = std::string::npos;
  const size_t bracket_end = configured.find("]:");
  if (!configured.empty() && configured.front() == '[' &&
      bracket_end != std::string::npos) {
    host_end = bracket_end + 1;
    port_begin = bracket_end + 2;
  } else {
    const size_t last_colon = configured.rfind(':');
    const bool has_single_colon = last_colon != std::string::npos &&
                                  configured.find(':') == last_colon &&
                                  last_colon + 1 < configured.size();
    if (has_single_colon) {
      host_end = last_colon;
      port_begin = last_colon + 1;
    }
  }
  if (port_begin != std::string::npos) {
    const std::string port_text = configured.substr(port_begin);
    const bool numeric =
        std::all_of(port_text.begin(), port_text.end(), [](char character) {
          return character >= '0' && character <= '9';
        });
    if (numeric) {
      port = static_cast<uint32_t>(std::stoul(port_text));
      host = configured.substr(0, host_end);
    }
  }
  CHECK_LE(worker_id, 65535U);
  CHECK_LE(port, 65535U - worker_id)
      << "Mooncake local endpoint port exceeds 65535.";
  return host + ":" + std::to_string(port + worker_id);
}

MooncakeStoreBackend::~MooncakeStoreBackend() { unregister_ranges(); }

bool MooncakeStoreBackend::init(
    const MooncakeStoreBackendConfig& config,
    const std::vector<MooncakeRegisteredRange>& ranges) {
  const std::optional<std::vector<MooncakeRegisteredRange>> unique =
      unique_ranges(ranges);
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
    rep_config_.replica_num = config.replica_num;
    registered_ranges_.reserve(unique->size());
    for (const MooncakeRegisteredRange& range : *unique) {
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
    const std::vector<std::string>& keys,
    const std::vector<MooncakeMultiBuffer>& buffers) {
  std::vector<uint8_t> statuses(keys.size(), /*value=*/0);
  if (client_ptr_ == nullptr || keys.size() != buffers.size()) {
    LOG(ERROR) << "Invalid Mooncake multi-buffer Put request.";
    return statuses;
  }

  std::vector<std::vector<void*>> all_buffers;
  std::vector<std::vector<size_t>> all_sizes;
  all_buffers.reserve(buffers.size());
  all_sizes.reserve(buffers.size());
  for (const MooncakeMultiBuffer& buffer : buffers) {
    all_buffers.emplace_back(buffer.addresses);
    all_sizes.emplace_back(buffer.sizes);
  }

  try {
    const std::vector<int> results = client_ptr_->batch_put_from_multi_buffers(
        keys, all_buffers, all_sizes, rep_config_);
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

std::vector<int> MooncakeStoreBackend::exists(
    const std::vector<std::string>& keys) {
  return client_ptr_->batchIsExist(keys);
}

std::vector<uint8_t> MooncakeStoreBackend::batch_get(
    const std::vector<std::string>& keys,
    std::vector<MooncakeMultiBuffer> buffers) {
  std::vector<uint8_t> statuses(keys.size(), 0);
  if (client_ptr_ == nullptr || keys.size() != buffers.size()) {
    LOG(ERROR) << "Invalid Mooncake multi-buffer Get request.";
    return statuses;
  }
  constexpr size_t kMaxResult = std::numeric_limits<int32_t>::max();
  std::vector<std::string> read_keys;
  std::vector<std::vector<void*>> addresses;
  std::vector<std::vector<size_t>> sizes;
  std::vector<size_t> expected;
  std::vector<size_t> indices;
  read_keys.reserve(keys.size());
  addresses.reserve(keys.size());
  sizes.reserve(keys.size());
  expected.reserve(keys.size());
  indices.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto& buffer = buffers[i];
    if (buffer.addresses.size() != buffer.sizes.size()) {
      LOG(ERROR) << "Mooncake Get buffer and size counts differ.";
      continue;
    }
    size_t bytes = 0;
    for (const size_t size : buffer.sizes) {
      if (size > kMaxResult - bytes) {
        bytes = kMaxResult + 1;
        break;
      }
      bytes += size;
    }
    if (bytes > kMaxResult) {
      LOG(ERROR) << "Mooncake Get exceeds int32 result range.";
      continue;
    }
    indices.emplace_back(i);
    expected.emplace_back(bytes);
    read_keys.emplace_back(keys[i]);
    addresses.emplace_back(std::move(buffer.addresses));
    sizes.emplace_back(std::move(buffer.sizes));
  }

  if (read_keys.empty()) {
    return statuses;
  }
  try {
    const auto results = client_ptr_->batch_get_into_multi_buffers(
        read_keys, addresses, sizes, /*prefer_same_node=*/false);
    const auto hits = get_statuses(expected, results);
    for (size_t i = 0; i < hits.size(); ++i) {
      statuses[indices[i]] = hits[i];
    }
    VLOG(1) << "[Mooncake][BatchGet] keys=" << read_keys.size()
            << ", hits=" << std::count(hits.begin(), hits.end(), uint8_t{1});
  } catch (const std::exception& error) {
    LOG(ERROR) << "Mooncake Get failed: " << error.what();
  }
  return statuses;
}

std::optional<std::vector<MooncakeRegisteredRange>>
MooncakeStoreBackend::unique_ranges(
    const std::vector<MooncakeRegisteredRange>& ranges) {
  std::vector<MooncakeRegisteredRange> unique;
  unique.reserve(ranges.size());
  for (const MooncakeRegisteredRange& range : ranges) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(range.address);
    if (range.address == nullptr || range.bytes == 0 ||
        range.bytes > std::numeric_limits<uintptr_t>::max() - address) {
      return std::nullopt;
    }
    const auto same_address = std::find_if(
        unique.begin(),
        unique.end(),
        [address](const MooncakeRegisteredRange& item) {
          return reinterpret_cast<uintptr_t>(item.address) == address;
        });
    if (same_address == unique.end()) {
      unique.emplace_back(range);
    } else if (same_address->bytes != range.bytes) {
      return std::nullopt;
    }
  }

  std::vector<MooncakeRegisteredRange> ordered = unique;
  std::sort(ordered.begin(),
            ordered.end(),
            [](const MooncakeRegisteredRange& lhs,
               const MooncakeRegisteredRange& rhs) {
              return reinterpret_cast<uintptr_t>(lhs.address) <
                     reinterpret_cast<uintptr_t>(rhs.address);
            });
  for (size_t range_index = 1; range_index < ordered.size(); ++range_index) {
    const MooncakeRegisteredRange& previous = ordered[range_index - 1];
    const uintptr_t previous_end =
        reinterpret_cast<uintptr_t>(previous.address) + previous.bytes;
    if (reinterpret_cast<uintptr_t>(ordered[range_index].address) <
        previous_end) {
      return std::nullopt;
    }
  }
  return unique;
}

std::vector<uint8_t> MooncakeStoreBackend::get_statuses(
    const std::vector<size_t>& expected,
    const std::vector<int>& results) {
  std::vector<uint8_t> hits(expected.size(), 0);
  if (results.size() != expected.size()) {
    LOG(ERROR) << "Mooncake Get returned " << results.size() << " results for "
               << expected.size() << " keys";
  }
  for (size_t i = 0; i < std::min(results.size(), expected.size()); ++i) {
    hits[i] = results[i] >= 0 && static_cast<size_t>(results[i]) == expected[i];
  }
  return hits;
}

bool MooncakeStoreBackend::put_succeeded(int result) {
  return result == 0 ||
         result == static_cast<int>(mooncake::ErrorCode::OBJECT_ALREADY_EXISTS);
}

// A Store object concatenates all components. Their physical Host pages can
// have different owners (e.g. replicated index state alongside sharded KV).
bool MooncakeStoreBackend::get_components(const std::string& key,
                                          const MooncakeMultiBuffer& buffer,
                                          const std::vector<size_t>& indices) {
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
  const auto result = client_ptr_->get_into_ranges(
      destinations, keys, destination_offsets, source_offsets, sizes);
  if (result.size() != indices.size()) return false;
  for (size_t i = 0; i < indices.size(); ++i) {
    if (result[i].size() != 1 || result[i][0].size() != 1 ||
        result[i][0][0] != static_cast<int64_t>(buffer.sizes[indices[i]])) {
      return false;
    }
  }
  return true;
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
