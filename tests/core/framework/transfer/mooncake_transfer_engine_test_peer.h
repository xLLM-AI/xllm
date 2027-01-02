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

#pragma once

#include <memory>
#include <utility>

#include "core/framework/transfer/mooncake_transfer_engine.h"

namespace xllm {

class MooncakeTransferEngineTestPeer final {
 public:
  static void set_engine(std::unique_ptr<TransferEngine> engine) {
    MooncakeTransferEngineCore::get_instance().engine_ = std::move(engine);
  }

  static bool start_loopback(TransferEngine& engine) {
    return engine.init("P2PHANDSHAKE", "127.0.0.1:0", "", 0, "tcp") == 0 &&
           engine.installTransport("tcp", nullptr) != nullptr;
  }
};

}  // namespace xllm
