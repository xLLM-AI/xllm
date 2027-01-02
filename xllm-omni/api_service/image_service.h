/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <brpc/controller.h>

#include <memory>
#include <string>

#include "xllm/core/util/threadpool.h"

namespace xllm_omni {

class DiTMaster;

class ImageService final {
 public:
  ImageService(DiTMaster* master, std::string model);
  void process(brpc::Controller* ctrl, google::protobuf::Closure* done);
  void prepare_for_shutdown();

 private:
  void submit(brpc::Controller* ctrl,
              google::protobuf::Closure* done,
              bool sync,
              bool edit);
  class Store;
  DiTMaster* master_;
  std::string model_;
  std::shared_ptr<Store> store_;
  xllm::ThreadPool edits_{2};
};

}  // namespace xllm_omni
