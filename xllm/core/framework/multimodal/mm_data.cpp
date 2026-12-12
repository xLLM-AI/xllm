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

#include "mm_data.h"

#include "core/util/tensor_helper.h"

namespace xllm {

MMData::MMData(uint32_t type, MMItemVec items)
    : type_(type), items_(std::move(items)) {}

MMData::MMData(uint32_t type, MMDict items)
    : type_(type), items_(std::move(items)) {}

size_t MMData::size() const {
  if (!valid()) return 0;

  return std::visit([](const auto& items) { return items.size(); }, items_);
}

MMDataItem& MMData::add(MMType type) {
  auto& item = items<MMItemVec>().emplace_back(type);
  type_ |= type;
  return item;
}

void MMData::get(const MMKey& key, std::vector<torch::Tensor>& vec) const {
  if (!valid()) return;

  if (const auto* dict = std::get_if<MMDict>(&items_)) {
    if (const auto found = dict->find(key); found != dict->end()) {
      append_mm_tensors(found->second, vec);
    }
  } else if (const auto* items = std::get_if<MMItemVec>(&items_)) {
    for (const auto& item : *items) {
      item.get(key, vec);
    }
  }
}

bool MMData::foreach (MMDataItem::IVisitor& v) {
  auto* items = std::get_if<MMItemVec>(&items_);
  if (!valid() || !items) {
    return false;
  }
  for (auto& item : *items) {
    v.visit(item);
  }
  return true;
}

void MMData::foreach (IItemVisitor& v) {
  if (hold<MMItemVec>()) {
    foreach (static_cast<MMDataItem::IVisitor&>(v));
    return;
  }
  if (!valid()) {
    return;
  }
  for (const auto& [key, value] : items<MMDict>()) {
    v.visit(key, value);
  }
}

}  // namespace xllm
