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

#include <absl/functional/function_ref.h>
#include <torch/types.h>

#include <cstddef>
#include <optional>
#include <span>
#include <unordered_set>
#include <vector>

#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_input.h"

namespace xllm {

class MMInputGather {
 public:
  explicit MMInputGather(const MMInput& inputs);
  MMData finish(MMItemVec& image_items,
                MMItemVec& video_items,
                MMItemVec& audio_items);

  std::vector<torch::Tensor> images_;
  std::vector<torch::Tensor> videos_;
  std::vector<torch::Tensor> audios_;
  std::vector<VideoMetadata> video_metadata_;
  std::vector<AudioMetadata> audio_metadata_;

 private:
  enum class ItemSource { IMAGE, IMAGE_EMBEDDING, VIDEO, AUDIO };
  const MMInput& inputs_;
  std::vector<ItemSource> item_sources_;
  std::vector<MMDataItem> image_embedding_items_;
};

class CollectItemTensorVisitor final : public MMData::IItemVisitor {
 public:
  explicit CollectItemTensorVisitor(
      MMBatchData::TensorGroups& data,
      const std::unordered_set<MMKey>& black_keys = {})
      : datas_(data), black_keys_(black_keys) {}

  void visit(MMDataItem& item) override;
  void visit(const MMKey& key, const MMValue& value) override;

 private:
  MMBatchData::TensorGroups& datas_;

  std::unordered_set<MMKey> black_keys_;
};

class UpdateMMItemScheduleStateVisitor : public MMDataItem::IVisitor {
 public:
  UpdateMMItemScheduleStateVisitor(int32_t computed_token_num,
                                   int32_t q_seq_len,
                                   int32_t seq_idx)
      : computed_token_num_(computed_token_num),
        q_seq_len_(q_seq_len),
        seq_idx_(seq_idx) {}

  void visit(MMDataItem& item) override;

 public:
  std::vector<MMDataItem> mm_data_items_;
  uint32_t scheduled_type_ = MMType::NONE;
  int32_t computed_token_num_;
  int32_t q_seq_len_;
  int32_t seq_idx_;
};

class EncoderCache;

void prepare_mm_embeddings(MMBatchData& mm_data,
                           const torch::Device& device,
                           std::span<const int32_t> context_lens,
                           std::span<const int32_t> q_cu_seq_lens,
                           EncoderCache* cache,
                           absl::FunctionRef<MMDict(MMBatchData&)> encode);

}  // namespace xllm
