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

#pragma once

#include <string>
#include <vector>

#include "core/common/message.h"
#include "core/common/types.h"
#include "mm_input.h"

namespace xllm {

struct MMInputItem;
struct MMPayload;
struct MMInput;

class MMHandlerBase {
 public:
  explicit MMHandlerBase(bool offline = false) : offline_(offline) {}
  virtual ~MMHandlerBase() = default;

  MMErrCode process(const MMContent& content,
                    MMInputItem& input,
                    MMPayload& payload);

  virtual MMErrCode load(const MMContent& content,
                         MMInputItem& input,
                         MMPayload& payload) = 0;

  virtual MMErrCode decode(const MMContent& content, MMInputItem& input) = 0;

 protected:
  MMErrCode load_from_dataurl(const std::string& url,
                              std::string& data,
                              MMPayload& payload);

  MMErrCode load_from_local(const std::string& url, std::string& data);

  MMErrCode load_from_http(
      const std::string& url,
      std::string& data,
      const std::unordered_map<std::string, std::string>& headers = {});

 protected:
  const bool offline_;
  std::string httpurl_prefix_{"http"};
};

class ImageHandler : public MMHandlerBase {
 public:
  using MMHandlerBase::MMHandlerBase;
  ~ImageHandler() = default;

  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 MMPayload& payload) override;
  MMErrCode decode(const MMContent& content, MMInputItem& input) override;

 private:
  std::string dataurl_prefix_{"data:image"};
};

class VideoHandler : public MMHandlerBase {
 public:
  explicit VideoHandler(bool offline = false,
                        const VideoFrameSampler* sampler = nullptr)
      : MMHandlerBase(offline), sampler_(sampler) {}

  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 MMPayload& payload) override;
  MMErrCode decode(const MMContent& content, MMInputItem& input) override;

 private:
  const VideoFrameSampler* sampler_;
  std::string dataurl_prefix_{"data:video"};
};

class AudioHandler : public MMHandlerBase {
 public:
  using MMHandlerBase::MMHandlerBase;
  ~AudioHandler() = default;

  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 MMPayload& payload) override;
  MMErrCode decode(const MMContent& content, MMInputItem& input) override;

 private:
  std::string dataurl_prefix_{"data:audio"};
};

class MMHandlerSet {
 public:
  explicit MMHandlerSet(bool offline,
                        const VideoFrameSampler* sampler = nullptr);
  ~MMHandlerSet();

  MMErrCode process(const std::string& type,
                    const MMContent& content,
                    MMInputItem& input,
                    MMPayload& payload);

 private:
  std::unordered_map<std::string, std::unique_ptr<MMHandlerBase>> handlers_;
};

}  // namespace xllm
