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

#include <brpc/server.h>
#include <butil/endpoint.h>
#include <butil/fd_guard.h>
#include <gtest/gtest.h>
#include <poll.h>

namespace xllm {

// ============================================================
// parse_headers_json tests (pure function, no caching)
// ============================================================

TEST(ParseHeadersJsonTest, EmptyStringReturnsEmptyMap) {
  auto result = parse_headers_json("");
  EXPECT_TRUE(result.empty());
}

TEST(ParseHeadersJsonTest, ValidJsonParsesCorrectly) {
  auto result = parse_headers_json(
      R"({"Authorization":"Bearer token123","Referer":"https://example.com"})");
  EXPECT_EQ(2, result.size());
  EXPECT_EQ("Bearer token123", result["Authorization"]);
  EXPECT_EQ("https://example.com", result["Referer"]);
}

TEST(ParseHeadersJsonTest, SingleHeader) {
  auto result = parse_headers_json(R"({"X-Custom":"value"})");
  EXPECT_EQ(1, result.size());
  EXPECT_EQ("value", result["X-Custom"]);
}

TEST(ParseHeadersJsonTest, InvalidJsonReturnsEmptyMap) {
  auto result = parse_headers_json("not-valid-json");
  EXPECT_TRUE(result.empty());
}

TEST(ParseHeadersJsonTest, EmptyJsonObject) {
  auto result = parse_headers_json("{}");
  EXPECT_TRUE(result.empty());
}

TEST(ParseHeadersJsonTest, HeaderValueWithSpecialChars) {
  auto result = parse_headers_json(
      R"({"Authorization":"Bearer eyJhbGciOiJIUzI1NiJ9.abc.xyz"})");
  EXPECT_EQ(1, result.size());
  EXPECT_EQ("Bearer eyJhbGciOiJIUzI1NiJ9.abc.xyz", result["Authorization"]);
}

TEST(ParseHeadersJsonTest, MultipleCustomHeaders) {
  auto result = parse_headers_json(
      R"({"X-Key-1":"val1","X-Key-2":"val2","X-Key-3":"val3"})");
  EXPECT_EQ(3, result.size());
  EXPECT_EQ("val1", result["X-Key-1"]);
  EXPECT_EQ("val2", result["X-Key-2"]);
  EXPECT_EQ("val3", result["X-Key-3"]);
}

TEST(MediaDownloadTest, FetchesOnlyFromTheConfiguredOrigin) {
  brpc::Server server;
  server.set_version("media response");
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const std::string origin =
      "http://" +
      std::string(butil::endpoint2str(server.listen_address()).c_str());
  const std::string url = origin + "/version";
  const MediaOriginHeaders allowed = {{origin, {{"Accept", "text/plain"}}}};
  std::string data;
  ASSERT_TRUE(download_media(url, data, {}, &allowed, {}));
  EXPECT_EQ(data, "media response");
  EXPECT_TRUE(
      download_media(url, data, {{"accept", "text/plain"}}, &allowed, {}));
  EXPECT_FALSE(download_media(url, data, {{"X-Extra", "value"}}, &allowed, {}));

  const MediaOriginHeaders other = {{"http://media.example.org", {}}};
  EXPECT_FALSE(download_media(url, data, {}, &other, {}));
}

TEST(MediaDownloadTest, RejectsHttpsBeforeConnecting) {
  butil::EndPoint endpoint;
  ASSERT_EQ(butil::str2endpoint("127.0.0.1:0", &endpoint), 0);
  butil::fd_guard listener(butil::tcp_listen(endpoint));
  ASSERT_GE(listener, 0);
  ASSERT_EQ(butil::get_local_side(listener, &endpoint), 0);

  const std::string origin =
      "https://" + std::string(butil::endpoint2str(endpoint).c_str());
  const MediaOriginHeaders allowed = {{origin, {}}};
  const std::string url = origin + "/image.png";
  std::string data;
  EXPECT_FALSE(download_media(url, data, {}, &allowed, {}));
  EXPECT_FALSE(download_media(url, data, {}, /*allowed_origins=*/nullptr, {}));

  pollfd pending{listener, POLLIN, 0};
  EXPECT_EQ(poll(&pending, 1, /*timeout=*/0), 0);
}

}  // namespace xllm
