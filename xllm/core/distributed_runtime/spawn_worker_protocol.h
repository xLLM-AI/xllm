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

#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>

namespace xllm::spawn_worker_protocol {

inline constexpr int32_t kTaskTypeArgumentIndex = 11;
inline constexpr int32_t kMultimodalArgumentIndex = kTaskTypeArgumentIndex + 1;
inline constexpr int32_t kCpSizeArgumentIndex = 27;
inline constexpr int32_t kEpSizeArgumentIndex = kCpSizeArgumentIndex + 1;
inline constexpr int32_t kInstanceRoleArgumentIndex = kEpSizeArgumentIndex + 1;
inline constexpr int32_t kIndexerCacheDtypeArgumentIndex =
    kInstanceRoleArgumentIndex + 1;
inline constexpr int32_t kEnableMtpDraftBodyTp1ArgumentIndex =
    kIndexerCacheDtypeArgumentIndex + 1;
inline constexpr int32_t kEnableProbabilisticDraftArgumentIndex =
    kEnableMtpDraftBodyTp1ArgumentIndex + 1;
inline constexpr int32_t kKvSplitSizeArgumentIndex =
    kEnableProbabilisticDraftArgumentIndex + 1;
inline constexpr int32_t kModelImplArgumentIndex =
    kKvSplitSizeArgumentIndex + 1;
inline constexpr int32_t kExtensionImplArgumentIndex =
    kModelImplArgumentIndex + 1;
inline constexpr int32_t kEnableEplbArgumentIndex =
    kExtensionImplArgumentIndex + 1;
inline constexpr int32_t kRedundantExpertsNumArgumentIndex =
    kEnableEplbArgumentIndex + 1;
inline constexpr int32_t kUseDecodeOnlyLoadArgumentIndex =
    kRedundantExpertsNumArgumentIndex + 1;
inline constexpr int32_t kPrefillChunkArgumentIndex =
    kUseDecodeOnlyLoadArgumentIndex + 1;
inline constexpr int32_t kEnableChunkedPrefillArgumentIndex =
    kPrefillChunkArgumentIndex + 1;
inline constexpr int32_t kEnableDpFairTokenBudgetArgumentIndex =
    kEnableChunkedPrefillArgumentIndex + 1;
inline constexpr int32_t kEnableGraphDoubleBufferArgumentIndex =
    kEnableDpFairTokenBudgetArgumentIndex + 1;
inline constexpr int32_t kAclGraphDecodeBatchSizeLimitArgumentIndex =
    kEnableGraphDoubleBufferArgumentIndex + 1;
inline constexpr int32_t kLayerwiseSplitSizeArgumentIndex =
    kAclGraphDecodeBatchSizeLimitArgumentIndex + 1;
inline constexpr int32_t kEnableMmEncoderDpArgumentIndex =
    kLayerwiseSplitSizeArgumentIndex + 1;
inline constexpr int32_t kEnableGraphVmmPoolArgumentIndex =
    kEnableMmEncoderDpArgumentIndex + 1;
inline constexpr int32_t kEnablePrefixCacheArgumentIndex =
    kEnableGraphVmmPoolArgumentIndex + 1;
inline constexpr int32_t kEnableFiaDecodeArgumentIndex =
    kEnablePrefixCacheArgumentIndex + 1;
inline constexpr int32_t kProfileBackendArgumentIndex =
    kEnableFiaDecodeArgumentIndex + 1;
inline constexpr int32_t kProfileDirectoryArgumentIndex =
    kProfileBackendArgumentIndex + 1;
inline constexpr int32_t kEnableTorchCompileArgumentIndex =
    kProfileDirectoryArgumentIndex + 1;
inline constexpr int32_t kEnableDsaMultiStreamArgumentIndex =
    kEnableTorchCompileArgumentIndex + 1;
inline constexpr int32_t kEnableAttnDpWeightShardingArgumentIndex =
    kEnableDsaMultiStreamArgumentIndex + 1;
inline constexpr int32_t kEnableReturnMmFullEmbeddingsArgumentIndex =
    kEnableAttnDpWeightShardingArgumentIndex + 1;
inline constexpr int32_t kKvCacheDtypeArgumentIndex =
    kEnableReturnMmFullEmbeddingsArgumentIndex + 1;
inline constexpr int32_t kDisableGraphWarmupArgumentIndex =
    kKvCacheDtypeArgumentIndex + 1;
inline constexpr int32_t kArgumentCount = kDisableGraphWarmupArgumentIndex + 1;

inline std::optional<bool> parse_bool(std::string_view text) {
  if (text != "0" && text != "1") {
    return std::nullopt;
  }
  return text == "1";
}

inline std::optional<int32_t> parse_int32(std::string_view text) {
  int32_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

}  // namespace xllm::spawn_worker_protocol
