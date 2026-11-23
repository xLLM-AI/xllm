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

#include "core/framework/multimodal/mm_data_item.h"

#include <utility>

namespace xllm {

MMDataItem::MMDataItem(MMType type) : type_(type) {}

MMDataItem::MMDataItem(MMType type, MMDict data)
    : type_(type), data_(std::move(data)) {}

MMDataItem::MMDataItem(MMType type, MMDict data, MMMetadata metadata)
    : type_(type), data_(std::move(data)), metadata_(std::move(metadata)) {}

bool MMDataItem::is_embedded() const {
  return (type_ == MMType::IMAGE || type_ == MMType::VIDEO ||
          type_ == MMType::AUDIO) &&
         data_.contains(get_embedding_key(type_));
}

std::optional<torch::Tensor> MMDataItem::get(const MMKey& key) const {
  if (!valid()) {
    return std::nullopt;
  }

  const auto found = data_.find(key);
  if (found == data_.end()) {
    return std::nullopt;
  }
  return std::get<torch::Tensor>(found->second);
}

void MMDataItem::add(MMKey key, torch::Tensor value) {
  data_.try_emplace(std::move(key), std::move(value));
}

void append_mm_tensors(const MMValue& value,
                       std::vector<torch::Tensor>& tensors) {
  if (const auto* tensor = std::get_if<torch::Tensor>(&value)) {
    tensors.push_back(*tensor);
  } else if (const auto* list =
                 std::get_if<std::vector<torch::Tensor>>(&value)) {
    tensors.insert(tensors.end(), list->begin(), list->end());
  }
}

void MMDataItem::get(const MMKey& key, std::vector<torch::Tensor>& vec) const {
  if (!valid()) {
    return;
  }

  if (const auto found = data_.find(key); found != data_.end()) {
    append_mm_tensors(found->second, vec);
  }
}

}  // namespace xllm
