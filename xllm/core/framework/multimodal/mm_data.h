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

#include <torch/types.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "core/util/tensor_helper.h"
#include "mm_data_item.h"
#include "mm_type.h"

namespace xllm {

using MMItemVec = std::vector<MMDataItem>;

class MMData {
 public:
  class IItemVisitor : public MMDataItem::IVisitor {
   public:
    using MMDataItem::IVisitor::visit;
    virtual void visit(const MMKey& key, const MMValue& value) = 0;
  };

  using MMItems = std::variant<MMItemVec, MMDict>;

 public:
  MMData() = default;
  MMData(uint32_t type, MMItemVec items);
  MMData(uint32_t type, MMDict items);

  bool has(uint32_t type) const { return (type & type_) != 0; }
  bool valid() const { return type_ != MMType::NONE; }
  bool spans_only() const { return spans_only_; }
  void mark_spans_only() { spans_only_ = true; }
  bool empty() const { return size() == 0; }

  uint32_t type() const { return type_; }
  size_t size() const;

  MMDataItem& add(MMType type);

  void get(const MMKey& key, std::vector<torch::Tensor>& items) const;

  template <typename T>
  std::optional<T> get(const MMKey& key) const {
    if (!valid()) return std::nullopt;

    if (const auto* dict = std::get_if<MMDict>(&items_)) {
      const auto it = dict->find(key);
      return it == dict->end() ? std::nullopt
                               : std::optional<T>(std::get<T>(it->second));
    }

    std::vector<torch::Tensor> tensors;
    for (const auto& item : items<MMItemVec>()) {
      item.get(key, tensors);
    }
    if (tensors.empty()) {
      return std::nullopt;
    }

    torch::Tensor merged;
    if (!safe_concat(tensors, merged)) {
      return std::get<T>(MMValue(std::move(tensors)));
    }
    if constexpr (std::is_same_v<T, torch::Tensor>) {
      return merged;
    } else {
      return T{std::move(merged)};
    }
  }

  template <typename T>
  const T& items() const {
    return std::get<T>(items_);
  }

  template <typename T>
  T& items() {
    return std::get<T>(items_);
  }

  template <typename T>
  bool hold() const {
    return std::holds_alternative<T>(items_);
  }

  template <typename T>
  void get_metadata(MMType type, std::vector<T>& metadatas) const {
    if (!valid()) return;

    if (!hold<MMItemVec>()) return;

    const auto& item_vec = items<MMItemVec>();
    for (const auto& item : item_vec) {
      if (item.type() != type) continue;

      if (auto res = item.template get_metadata<T>()) {
        metadatas.push_back(res.value());
      }
    }
  }

  bool foreach (MMDataItem::IVisitor& v);

  void foreach (IItemVisitor& v);

 private:
  uint32_t type_ = MMType::NONE;
  MMItems items_;
  bool spans_only_ = false;
};

}  // namespace xllm
