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

#include "core/kv_cache/transfer/host_transfer/transfer.h"

#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <utility>

#if defined(USE_NPU)
#include "core/kv_cache/transfer/host_transfer/fabric_transfer.h"
#endif

#include "core/kv_cache/transfer/host_transfer/basic_transfer.h"
#include "core/kv_cache/transfer/host_transfer/compact_transfer.h"
#include "platform/batch_memcpy.h"
#include "platform/layer_synchronizer.h"
#include "platform/platform.h"

namespace xllm {
namespace {

using BlockKey = std::pair<int32_t, int64_t>;

class BlockKeyHash final {
 public:
  size_t operator()(const BlockKey& key) const {
    const size_t group_hash = std::hash<int32_t>{}(key.first);
    const size_t block_hash = std::hash<int64_t>{}(key.second);
    return group_hash ^
           (block_hash + 0x9e3779b9U + (group_hash << 6U) + (group_hash >> 2U));
  }
};

}  // namespace

HostKVTransfer::HostKVTransfer(HostKVLayout layout)
    : layout_(std::move(layout)) {}

HostKVLoadHandle HostKVTransfer::prepare_load(const HostKVRequest& request) {
  const uint32_t event_count =
      load_event_count() + !request.draft_mappings.empty();
  return {create_layer_synchronizer(event_count)};
}

bool HostKVTransfer::load(const HostKVRequest& request,
                          const HostKVLoadHandle& handle) {
  if (!handle.synchronizer) {
    LOG(ERROR) << "Host KV load requires a synchronizer.";
    return false;
  }
  if (handle.synchronizer->size() !=
      load_event_count() + !request.draft_mappings.empty()) {
    LOG(ERROR) << "Host KV load handle does not match the transfer strategy.";
    handle.synchronizer->abort();
    return false;
  }
  const bool success =
      valid_request(request, /*is_load=*/true) && load_impl(request, handle);
  if (!success) {
    handle.synchronizer->abort();
  }
  return success;
}

#if defined(USE_NPU)
std::shared_ptr<FabricPrefillWriteback> HostKVTransfer::start_prefill_writeback(
    const HostKVRequest&,
    const Stream&,
    std::shared_ptr<NPULayerEventRecorder>) {
  LOG(FATAL) << "Prefill writeback requires Fabric Host storage";
  return nullptr;
}

std::shared_ptr<StreamEvent> HostKVTransfer::record_writeback_completion() {
  LOG(FATAL) << "Prefill writeback requires Fabric Host storage";
  return nullptr;
}
#endif

bool HostKVTransfer::offload(const HostKVRequest& request) {
  if (!valid_request(request, /*is_load=*/false)) {
    return false;
  }
  return offload_impl(request);
}

bool HostKVTransfer::valid_request(const HostKVRequest& request,
                                   bool is_load) const {
  if (request.target_mappings.empty() && request.draft_mappings.empty()) {
    LOG(ERROR) << "Host KV request must not be empty.";
    return false;
  }

  std::unordered_set<BlockKey, BlockKeyHash> destinations;
  destinations.reserve(request.target_mappings.size() +
                       request.draft_mappings.size());
  const auto validate_mappings =
      [this, is_load, &destinations](
          const std::vector<HostKVMapping>& mappings) {
        for (const HostKVMapping& mapping : mappings) {
          if (!layout_.contains_mapping(mapping)) {
            LOG(ERROR) << "Host KV request contains an unknown group or block.";
            return false;
          }

          const int64_t destination =
              is_load ? mapping.device_block_id : mapping.host_block_id;
          if (!destinations.emplace(mapping.group_id, destination).second) {
            LOG(ERROR) << "Host KV request contains a duplicate destination.";
            return false;
          }
        }
        return true;
      };
  return validate_mappings(request.target_mappings) &&
         validate_mappings(request.draft_mappings);
}

std::unique_ptr<HostKVTransfer> create_host_kv_transfer(
    HostKVLayout layout,
    const Device& device,
    const Stream& compute_stream,
    const HostKVTransferConfig& config) {
#if defined(USE_NPU)
  if (config.fabric_allocator) {
    return create_fabric_host_kv_transfer(std::move(layout),
                                          device,
                                          compute_stream,
                                          config.layer_copy_batches,
                                          *config.fabric_allocator);
  }
#endif
  if (config.mode == HostKVTransferMode::AUTO &&
      Platform::supports_compact_host_kv_transfer()) {
    return std::make_unique<CompactHostKVTransfer>(std::move(layout),
                                                   device,
                                                   compute_stream,
                                                   config.layer_copy_batches,
                                                   /*batch_memcpy=*/nullptr,
                                                   CompactTransferConfig{});
  }
  return std::make_unique<BasicHostKVTransfer>(std::move(layout),
                                               device,
                                               compute_stream,
                                               config.layer_copy_batches,
                                               /*batch_memcpy=*/nullptr);
}

}  // namespace xllm
