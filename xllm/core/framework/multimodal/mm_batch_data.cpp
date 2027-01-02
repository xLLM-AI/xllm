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

#include "core/framework/multimodal/mm_batch_data.h"

#include <glog/logging.h>

#include <mutex>

#include "core/framework/multimodal/mm_visitor.h"
#include "core/util/tensor_helper.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

const torch::Tensor* find_tensor(const MMDict& data, const MMKey& key) {
  const auto it = data.find(key);
  return it == data.end() ? nullptr : &std::get<torch::Tensor>(it->second);
}

void aggregate_tensors(MMBatchData::TensorGroups& groups, MMDict& data) {
  for (auto& [key, tensors] : groups) {
    if (tensors.size() == 1 && tensors.front().defined() &&
        tensors.front().dim() > 0) {
      data[key] = tensors.front().contiguous();
      continue;
    }
    torch::Tensor gathered;
    if (safe_concat(tensors, gathered)) {
      data[key] = std::move(gathered);
    } else {
      data[key] = std::move(tensors);
    }
  }
}

}  // namespace

class MMBatchData::TensorAggregation final {
 public:
  explicit TensorAggregation(TensorGroups tensors)
      : tensors_(std::move(tensors)) {}

  const MMDict& data() {
    // Batch copies can be read by independent worker dispatches.
    std::call_once(materialized_, [this] {
      aggregate_tensors(tensors_, data_);
      tensors_.clear();
    });
    return data_;
  }

 private:
  std::once_flag materialized_;
  TensorGroups tensors_;
  MMDict data_;
};

MMBatchData::MMBatchData(std::vector<MMData> data) {
  this->batch(std::move(data));
}

MMDict MMBatchData::encode_visual_inputs(VisualEncoder encode,
                                         bool include_video,
                                         bool include_image) const {
  if (!valid()) {
    return {};
  }
  const auto& inputs = data();
  const auto grid_for = [&inputs](const torch::Tensor* pixels,
                                  const MMKey& key) -> const torch::Tensor* {
    if (!pixels || !pixels->defined()) {
      return nullptr;
    }
    const auto* grid = find_tensor(inputs, key);
    CHECK(grid && grid->defined()) << "Missing encoder grid: " << key;
    return grid;
  };
  const auto* image =
      include_image ? find_tensor(inputs, /*key=*/"pixel_values") : nullptr;
  const auto* image_grid = grid_for(image, /*key=*/"image_grid_thw");
  const auto* video = include_video
                          ? find_tensor(inputs, /*key=*/"pixel_values_videos")
                          : nullptr;
  const auto* video_grid = grid_for(video, /*key=*/"video_grid_thw");

  MMDict encoded;
  if (image_grid) {
    encoded.emplace(get_embedding_key(/*type=*/MMType::IMAGE),
                    encode(/*type=*/MMType::IMAGE, *image, *image_grid));
  }
  if (video_grid) {
    encoded.emplace(get_embedding_key(/*type=*/MMType::VIDEO),
                    encode(/*type=*/MMType::VIDEO, *video, *video_grid));
  }
  return encoded;
}

MultimodalEmbeddings MMBatchData::merge_visual_embeddings(
    torch::Tensor inputs_embeds,
    size_t num_deep_stacks) const {
  if (!valid()) {
    return {std::move(inputs_embeds), {}};
  }

  std::vector<torch::Tensor> deep_stacks;
  deep_stacks.reserve(num_deep_stacks);
  for (size_t layer = 0; layer < num_deep_stacks; ++layer) {
    deep_stacks.emplace_back(torch::zeros_like(inputs_embeds));
  }
  std::vector<int64_t> embedding_split_sizes;
  if (num_deep_stacks != 0) {
    embedding_split_sizes.assign(num_deep_stacks + 1,
                                 inputs_embeds.size(/*dim=*/-1));
  }
  const auto& inputs = data();
  const auto merge = [&](const MMKey& embedding_key, const MMKey& mask_key) {
    const auto* embedding = find_tensor(inputs, embedding_key);
    if (!embedding) {
      return;
    }
    const auto* mask = find_tensor(inputs, mask_key);
    if (!mask) {
      return;
    }
    if (num_deep_stacks == 0) {
      inputs_embeds.index_put_({*mask}, *embedding);
      return;
    }
    const auto slices =
        embedding->split_with_sizes(embedding_split_sizes, /*dim=*/-1);
    inputs_embeds.index_put_({*mask}, slices.front());
    for (size_t layer = 0; layer < num_deep_stacks; ++layer) {
      deep_stacks[layer].index_put_({*mask}, slices[layer + 1]);
    }
  };
  for (const auto& modality : kEncoderModalities) {
    if (modality.type_ != MMType::AUDIO) {
      merge(get_embedding_key(modality.type_), modality.mask_key_);
    }
  }
  return {std::move(inputs_embeds), std::move(deep_stacks)};
}

namespace {
void move_dict_to_device(MMDict& dict, const torch::Device& device) {
  for (auto& [key, value] : dict) {
    if (auto* tensor = std::get_if<torch::Tensor>(&value)) {
      *tensor = safe_to(*tensor, device, /*non_blocking=*/true);
    } else {
      for (auto& tensor : std::get<std::vector<torch::Tensor>>(value)) {
        tensor = safe_to(tensor, device, /*non_blocking=*/true);
      }
    }
  }
}
}  // namespace

void MMBatchData::to(const torch::Device& device) {
  if (!aggregation_) {
    move_dict_to_device(data_, device);
  }

  // Item-backed dictionaries are derived again after moving their sources.
  for (auto& mm_data : mm_datas_) {
    if (mm_data.hold<MMItemVec>()) {
      for (auto& item : mm_data.items<MMItemVec>()) {
        move_dict_to_device(item.mutable_data(), device);
      }
    } else {
      move_dict_to_device(mm_data.items<MMDict>(), device);
    }
  }
  if (aggregation_) {
    batch(std::move(mm_datas_));
  }
}

MMBatchData MMBatchData::copy_to(const torch::Device& device) const {
  MMBatchData new_mm_data = *this;
  new_mm_data.to(device);
  return new_mm_data;
}

void MMBatchData::batch(std::vector<MMData> mm_datas) {
  mm_datas_ = std::move(mm_datas);
  TensorGroups tensors;
  CollectItemTensorVisitor visitor(tensors);
  type_ = MMType::NONE;
  for (auto& data : mm_datas_) {
    type_ |= data.type();
    data.foreach (visitor);
  }

  data_.clear();
  aggregation_ = std::make_shared<TensorAggregation>(std::move(tensors));
}

const MMDict& MMBatchData::data() const {
  return aggregation_ ? aggregation_->data() : data_;
}

std::optional<torch::Tensor> MMBatchData::get(const MMKey& key) const {
  if (!valid()) {
    return std::nullopt;
  }
  if (const auto* tensor = find_tensor(data(), key)) {
    return *tensor;
  }
  return std::nullopt;
}

void MMBatchData::replace(MMDict data) {
  aggregation_.reset();
  data_ = std::move(data);
}

void MMBatchData::replace_tensors(TensorGroups tensors) {
  MMDict data;
  aggregate_tensors(tensors, data);
  replace(std::move(data));
}

}  // namespace xllm
