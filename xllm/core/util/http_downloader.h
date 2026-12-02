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
#include <unordered_map>

namespace xllm {

using MediaHeaders = std::unordered_map<std::string, std::string>;
using MediaOriginHeaders = std::unordered_map<std::string, MediaHeaders>;

// A null origin policy is reserved for offline callers.
bool download_media(const std::string& url,
                    std::string& data,
                    const MediaHeaders& request_headers,
                    const MediaOriginHeaders* allowed_origins,
                    const MediaHeaders& offline_headers);

// Parse a JSON string of headers into a key-value map.
// Returns empty map on empty input or parse failure.
// Exposed for testing.
std::unordered_map<std::string, std::string> parse_headers_json(
    const std::string& raw);

}  // namespace xllm
