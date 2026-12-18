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

#include <algorithm>
#include <cstddef>
#include <optional>

#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/platform/platform.h"

namespace xllm {
namespace {

std::vector<bool> layer_mask(const std::vector<int32_t>& ids, size_t count) {
  std::vector<bool> mask(count, false);
  for (const int32_t id : ids) {
    mask[id] = true;
  }
  return mask;
}

}  // namespace

ModelCacheLayout::LayerCacheTable::LayerCacheTable(
    const ModelArgs& args,
    CacheNamespace cache_namespace,
    int32_t layerwise_split_size)
    : split_size_(cache_namespace == CacheNamespace::MAIN ? layerwise_split_size
                                                          : 1) {
  // The loader supplies the validated, active model layers.
  layers_.resize(static_cast<size_t>(args.n_layers()));
  if (layers_.empty()) {
    return;
  }
  const bool grouped = is_deepseek_v4_family(args.model_type());
  full_layers_.reserve(layers_.size());
  linear_layers_.reserve(layers_.size());
  for (int32_t id = 0; id < args.n_layers(); ++id) {
    if (is_linear_attention_layer(args, id)) {
      linear_layers_.emplace_back(id);
      continue;
    }
    full_layers_.emplace_back(id);
    if (!grouped) {
      layers_[id].kv_source = id;
    }
    if (split_size_ > 1) {
      layers_[id].owner_rank = id % split_size_;
    }
  }
  if (grouped) {
    assign_history(args);
  } else if (args.index_n_heads() > 0) {
    assign_indexers(args);
  }
  indexer_layers_.reserve(full_layers_.size());
  for (const int32_t id : full_layers_) {
    if (layers_[id].owns_index) {
      indexer_layers_.emplace_back(id);
    }
  }
}

void ModelCacheLayout::LayerCacheTable::assign_indexers(const ModelArgs& args) {
  const auto& enabled = args.indexer_enabled_layers();
  const bool can_elide = Platform::supports_dsa_indexer_cache_elision();
  std::optional<int32_t> producer;
  for (const int32_t id : full_layers_) {
    LayerCacheLayout& current = layers_[id];
    // An absent sparse indexer is a dense layer, not a top-k consumer.
    if (!enabled.empty() && !enabled[id]) {
      current.owns_index = !can_elide;
      continue;
    }
    const bool reuse = is_shared_indexer_layer(args, id);
    if (!reuse) {
      producer = id;
    }
    current.topk_source = producer;
    current.owns_index = !can_elide || !reuse;
  }
}

void ModelCacheLayout::LayerCacheTable::assign_history(const ModelArgs& args) {
  const auto& ratios = args.compress_ratios();
  const bool v41 = is_deepseek_v41_family(args.model_type());
  if (v41) {
    // Marking by ID handles repeated and unordered source lists without
    // changing the checkpoint metadata retained for draft adaptation.
    for (const int32_t id : args.kv_source_layer_ids()) {
      layers_[id].kv_source = id;
    }
    const auto& sources = args.index_source_layer_ids().empty()
                              ? args.kv_source_layer_ids()
                              : args.index_source_layer_ids();
    for (const int32_t id : sources) {
      layers_[id].topk_source = id;
    }
  }

  std::optional<int32_t> kv;
  std::optional<int32_t> topk;
  for (const int32_t id : full_layers_) {
    LayerCacheLayout& current = layers_[id];
    const int32_t ratio = ratios[id];
    // Reused layers participate in checkpoints, appended draft layers do not.
    if (ratio > 1) {
      prefix_checkpoint_ratio_ = std::max(prefix_checkpoint_ratio_, ratio);
    }
    if (!v41) {
      if (ratio == 4 || ratio == 128) {
        current.kv_source = id;
        current.history_ratio = ratio;
        if (ratio == 4) {
          current.topk_source = id;
          current.owns_index = true;
        }
      }
      continue;
    }
    if (current.kv_source) {
      kv = id;
      current.history_ratio = ratio;
      current.owns_index = true;
    }
    if (current.topk_source) {
      // SWA-only layers produce no top-k even when listed as index sources.
      if (ratio <= 0) {
        current.topk_source.reset();
        continue;
      }
      topk = id;
      current.reindex = !current.owns_index;
    }
    if (ratio > 0 && kv) {
      current.kv_source = kv;
      current.topk_source = topk;
    }
  }
}

std::vector<bool> ModelCacheLayout::layer_mask_for_rank(int32_t rank) const {
  if (layerwise_split_size() <= 1) {
    return {};
  }
  const int32_t local_rank = rank % layerwise_split_size();
  std::vector<bool> owned(num_layers(), true);
  for (const int32_t id : full_layers()) {
    owned[id] = layer(id).owner_rank == local_rank;
  }
  return owned;
}

std::vector<bool> ModelCacheLayout::full_layer_mask() const {
  return linear_layers().empty() ? std::vector<bool>{}
                                 : layer_mask(full_layers(), num_layers());
}

std::vector<bool> ModelCacheLayout::indexer_layer_mask() const {
  return layer_mask(indexer_layers(), num_layers());
}

std::vector<int32_t> ModelCacheLayout::history_ratios() const {
  std::vector<int32_t> ratios;
  ratios.reserve(num_layers());
  for (int32_t id = 0; id < num_layers(); ++id) {
    ratios.emplace_back(layer(id).history_ratio);
  }
  return ratios;
}

}  // namespace xllm
