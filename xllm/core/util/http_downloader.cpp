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

#include "core/util/http_downloader.h"

#include <curl/curl.h>
#include <glog/logging.h>
#include <strings.h>

#include <algorithm>
#include <memory>
#include <nlohmann/json.hpp>

namespace xllm {

std::unordered_map<std::string, std::string> parse_headers_json(
    const std::string& raw) {
  std::unordered_map<std::string, std::string> result;
  if (raw.empty()) {
    return result;
  }

  try {
    auto j = nlohmann::json::parse(raw);
    for (auto& [k, v] : j.items()) {
      result[k] = v.get<std::string>();
    }
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to parse HTTP headers JSON: " << e.what();
  }
  return result;
}

namespace {
std::string url_part(CURLU* url, CURLUPart part, uint32_t flags = 0) {
  char* value = nullptr;
  if (curl_url_get(url, part, &value, flags) != CURLUE_OK) {
    return {};
  }
  std::unique_ptr<char, decltype(&curl_free)> owner(value, curl_free);
  return owner.get();
}

size_t append_media(char* data, size_t size, size_t count, void* output) {
  static_cast<std::string*>(output)->append(data, size * count);
  return size * count;
}
}  // namespace

bool download_media(const std::string& url,
                    std::string& data,
                    const MediaHeaders& request_headers,
                    const MediaOriginHeaders* allowed_origins,
                    const MediaHeaders& offline_headers) {
  std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> parsed(curl_url(),
                                                             curl_url_cleanup);
  if (!parsed || url.find('\0') != std::string::npos ||
      curl_url_set(
          parsed.get(), CURLUPART_URL, url.c_str(), CURLU_DISALLOW_USER) !=
          CURLUE_OK) {
    return false;
  }
  const std::string scheme = url_part(parsed.get(), CURLUPART_SCHEME);
  if (scheme != "http" || !url_part(parsed.get(), CURLUPART_ZONEID).empty()) {
    return false;
  }
  std::string origin = scheme + "://" + url_part(parsed.get(), CURLUPART_HOST);
  const std::string port =
      url_part(parsed.get(), CURLUPART_PORT, CURLU_NO_DEFAULT_PORT);
  if (!port.empty()) {
    origin += ":" + port;
  }
  const MediaHeaders* defaults = &offline_headers;
  if (allowed_origins) {
    const auto found = allowed_origins->find(origin);
    if (found == allowed_origins->end()) {
      return false;
    }
    defaults = &found->second;
  }
  MediaHeaders headers = *defaults;
  for (const auto& [name, value] : request_headers) {
    // Online callers can override only headers approved for this origin.
    if (allowed_origins) {
      const auto match = std::find_if(
          headers.begin(),
          headers.end(),
          [&name = name](const auto& configured) {
            return configured.first.size() == name.size() &&
                   strcasecmp(configured.first.c_str(), name.c_str()) == 0;
          });
      if (match == headers.end()) {
        return false;
      }
      match->second = value;
    } else {
      headers[name] = value;
    }
  }
  std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> list(
      nullptr, curl_slist_free_all);
  for (const auto& [name, value] : headers) {
    if (name.empty() ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTU"
                               "VWXYZ0123456789-_") != std::string::npos ||
        value.find_first_of("\r\n\0", 0, 3) != std::string::npos ||
        strcasecmp(name.c_str(), "Host") == 0) {
      return false;
    }
    auto* next = curl_slist_append(list.get(), (name + ": " + value).c_str());
    if (!next) {
      return false;
    }
    list.release();
    list.reset(next);
  }
  std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> client(curl_easy_init(),
                                                             curl_easy_cleanup);
  if (!client) {
    return false;
  }
  std::string result;
  if (curl_easy_setopt(client.get(), CURLOPT_CURLU, parsed.get()) != CURLE_OK ||
      curl_easy_setopt(client.get(), CURLOPT_PROXY, "") != CURLE_OK ||
      curl_easy_setopt(client.get(), CURLOPT_FOLLOWLOCATION, 0L) != CURLE_OK ||
      curl_easy_setopt(client.get(), CURLOPT_NOSIGNAL, 1L) != CURLE_OK ||
      curl_easy_setopt(client.get(), CURLOPT_TIMEOUT_MS, 2000L) != CURLE_OK ||
      curl_easy_setopt(client.get(), CURLOPT_HTTPHEADER, list.get()) !=
          CURLE_OK ||
      curl_easy_setopt(client.get(), CURLOPT_WRITEFUNCTION, append_media) !=
          CURLE_OK ||
      curl_easy_setopt(client.get(), CURLOPT_WRITEDATA, &result) != CURLE_OK) {
    return false;
  }
  long status = 0;
  if (curl_easy_perform(client.get()) != CURLE_OK ||
      curl_easy_getinfo(client.get(), CURLINFO_RESPONSE_CODE, &status) !=
          CURLE_OK ||
      status != 200) {
    return false;
  }
  data = std::move(result);
  return true;
}

}  // namespace xllm
