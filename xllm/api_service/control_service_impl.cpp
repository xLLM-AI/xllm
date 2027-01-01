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

#include "api_service/control_service_impl.h"

#include <algorithm>
#include <filesystem>
#include <utility>

#include "api_service/stream_output_parser.h"
#include "core/common/options.h"
#include "core/distributed_runtime/master.h"
#include "core/distributed_runtime/master_manager.h"
#include "core/framework/model/model_path.h"
#include "core/framework/model_loader/hf_model_config.h"

namespace xllm {

Status ControlServiceImpl::fork_master(const proto::MasterInfos& request) {
  const auto& primary = master_manager_.primary_master().options();
  constexpr int32_t kDefaultGroupSize = 1;
  const int32_t nnodes = std::max(kDefaultGroupSize, request.nnodes());
  const int32_t dp = std::max(kDefaultGroupSize, request.dp_size());
  const int64_t parallel_group_size =
      std::max(primary.cp_size(), primary.layerwise_split_size());
  if (nnodes > primary.nnodes() || dp > primary.dp_size() ||
      primary.node_rank() >= nnodes ||
      nnodes % (dp * parallel_group_size) != 0) {
    return {StatusCode::INVALID_ARGUMENT,
            "Invalid fork parallel configuration"};
  }
  const std::filesystem::path model_path =
      std::filesystem::path(request.model_path()).lexically_normal();
  std::error_code error;
  if (model_path == model_path.root_path() ||
      !std::filesystem::exists(request.model_path(), error)) {
    return {StatusCode::INVALID_ARGUMENT,
            "Failed to parse fork master request"};
  }

  const auto model =
      resolve_checkpoint_model(model_path, !primary.multimodal());
  if (model.model_type.empty()) {
    return {StatusCode::INVALID_ARGUMENT, "Missing fork model configuration"};
  }
  if (model.multimodal && !primary.uses_python_model()) {
    return {StatusCode::UNKNOWN, "Cannot fork native multimodal weights"};
  }
  Options options = primary;
  options.multimodal(model.multimodal);
  if (!resolve_model_parsers(model.model_type, options)) {
    return {StatusCode::INVALID_ARGUMENT, "Unsupported fork model parser"};
  }
  options.model_id(util::get_model_name(model_path)).nnodes(nnodes).dp_size(dp);
  options.master_node_addr() = request.master_node_addr();
  options.model_path() = request.model_path();
  options.master_status() = MasterStatus(request.master_status());
  return master_manager_.fork_master(std::move(options));
}

Status ControlServiceImpl::sleep(const proto::MasterInfos& request) {
  return master_manager_.sleep(request.model_id(),
                               MasterStatus(request.master_status()));
}

Status ControlServiceImpl::wakeup(const proto::MasterInfos& request) {
  if (request.remote_addrs().empty()) {
    return master_manager_.wakeup(request.model_id(), WakeupOptions{});
  }
  WakeupOptions options;
  options.remote_addrs.assign(request.remote_addrs().begin(),
                              request.remote_addrs().end());
  options.src_weight_segments.reserve(request.src_weight_segments_size());
  for (const auto& segment_list : request.src_weight_segments()) {
    auto& segments = options.src_weight_segments.emplace_back();
    segments.reserve(segment_list.segments_size());
    for (const auto& segment : segment_list.segments()) {
      segments.emplace_back(segment.offset(), segment.size());
    }
  }
  return master_manager_.wakeup(request.model_id(), std::move(options));
}

Status ControlServiceImpl::link_p2p(const proto::P2PLinkRequest& request) {
  return master_manager_.link_p2p(
      request.model_id(),
      {request.remote_addrs().begin(), request.remote_addrs().end()});
}

Status ControlServiceImpl::unlink_p2p(const proto::P2PLinkRequest& request) {
  return master_manager_.unlink_p2p(
      request.model_id(),
      {request.remote_addrs().begin(), request.remote_addrs().end()});
}

}  // namespace xllm
