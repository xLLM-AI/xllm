/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "api_service/generation_master.h"
#include "api_service/stream_call.h"
#include "chat.pb.h"
#include "multimodal.pb.h"

namespace xllm {

class MasterManager;

using ChatCall = StreamCall<proto::ChatRequest, proto::ChatResponse>;
using MMChatCall = StreamCall<proto::MMChatRequest, proto::ChatResponse>;

class ChatServiceImpl final {
 public:
  explicit ChatServiceImpl(std::shared_ptr<MasterManager> master_manager);

  std::optional<GenerationMaster> get_model_master(
      const std::string& model) const;
  void process_http(std::shared_ptr<ChatCall> call,
                    GenerationMaster master,
                    std::string_view raw_body = {});
  void process_http(std::shared_ptr<MMChatCall> call,
                    std::shared_ptr<VLMMaster> master);
  void process_async_rpc_impl(const proto::ChatRequest* request);

 private:
  void process_request_from_service(const proto::ChatRequest& request,
                                    std::optional<GenerationMaster> master,
                                    const std::string& x_request_id = "",
                                    const std::string& x_request_time = "");

  std::shared_ptr<MasterManager> master_manager_;
};

}  // namespace xllm
