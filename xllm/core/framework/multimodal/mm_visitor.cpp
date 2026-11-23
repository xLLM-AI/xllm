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

#include "core/framework/multimodal/mm_visitor.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <utility>

#include "common/metrics.h"
#include "core/framework/encoder_cache/encoder_cache.h"

namespace xllm {

namespace {

struct EncoderModality {
  const MMType::Value type_;
  const char* const mask_key_;
};

constexpr std::array kEncoderModalities{
    EncoderModality{MMType::IMAGE, "image|mask"},
    EncoderModality{MMType::VIDEO, "video|mask"},
    EncoderModality{MMType::AUDIO, "audio|mask"},
};

size_t modality_index(MMType type) {
  const auto it = std::ranges::find(kEncoderModalities,
                                    static_cast<MMType::Value>(type),
                                    &EncoderModality::type_);
  CHECK(it != kEncoderModalities.end())
      << "Unsupported encoder modality " << type;
  return it - kEncoderModalities.begin();
}

struct EncoderInputSize {
  size_t item_count_ = 0;
  int64_t token_count_ = 0;
};

using EncoderInputSizes =
    std::array<EncoderInputSize, kEncoderModalities.size()>;

class EncoderInputGatherVisitor final : public MMDataItem::IVisitor {
 public:
  EncoderInputGatherVisitor(size_t num_sequences, EncoderCache* cache)
      : num_sequences_(num_sequences), cache_(cache) {}

  void visit(MMDataItem& item) override;
  EncoderInputSizes input_sizes_;
  MMBatchData::TensorGroups tensors_;

 private:
  size_t num_sequences_;
  EncoderCache* cache_;
  CollectItemTensorVisitor collect_{tensors_};
};

class EncoderOutputScatterVisitor final : public MMDataItem::IVisitor {
 public:
  EncoderOutputScatterVisitor(const MMDict& data,
                              const EncoderInputSizes& input_sizes,
                              EncoderCache* cache);

  void visit(MMDataItem& item) override;

 private:
  struct Output {
    const torch::Tensor* packed_ = nullptr;
    const std::vector<torch::Tensor>* items_ = nullptr;
    int64_t offset_ = 0;
  };
  std::array<Output, kEncoderModalities.size()> outputs_;
  EncoderCache* cache_;
};

class EncoderEmbeddingGatherVisitor final : public MMDataItem::IVisitor {
 public:
  EncoderEmbeddingGatherVisitor(const std::vector<int32_t>& context_lens,
                                const std::vector<int32_t>& scheduled_lens);
  void visit(MMDataItem& item) override;
  void gather(MMBatchData& mm_data, const torch::Device& device);

 private:
  const std::vector<int32_t>& per_seq_context_lens_;
  std::vector<int32_t> per_seq_scheduled_offsets_;
  struct ScheduledModality {
    torch::Tensor mask_;
    std::vector<torch::Tensor> embeddings_;
  };
  std::array<ScheduledModality, kEncoderModalities.size()>
      scheduled_modalities_;
};

}  // namespace

MMInputGather::MMInputGather(const MMInput& inputs) : inputs_(inputs) {
  for (const auto& item : inputs.items()) {
    if (item.has_type(/*type_=*/MMType::IMAGE)) {
      if (item.is_embedding()) {
        item_sources_.push_back(/*value=*/ItemSource::IMAGE_EMBEDDING);
        MMDict data{{"image|embedding", item.embedding.embedding}};
        for (const auto& [key, value] : item.embedding.metadata) {
          data[key] = value;
        }
        image_embedding_items_.emplace_back(/*type=*/MMType::IMAGE,
                                            std::move(data));
      } else {
        item_sources_.push_back(/*value=*/ItemSource::IMAGE);
        images_.push_back(item.decode_image);
      }
    }
    if (item.has_type(/*type_=*/MMType::VIDEO)) {
      item_sources_.push_back(/*value=*/ItemSource::VIDEO);
      videos_.push_back(item.decode_video);
      video_metadata_.push_back(item.video_meta);
    }
    if (item.has_type(/*type_=*/MMType::AUDIO)) {
      item_sources_.push_back(/*value=*/ItemSource::AUDIO);
      audios_.push_back(item.decode_audio);
      audio_metadata_.push_back(item.audio_meta);
    }
  }
}

MMData MMInputGather::finish(MMItemVec& image_items,
                             MMItemVec& video_items,
                             MMItemVec& audio_items) {
  CHECK_EQ(item_sources_.size(), inputs_.size());
  struct ProcessedItems {
    MMItemVec& items_;
    size_t next_item_index_ = 0;
  };
  std::array sources{
      ProcessedItems{image_items},
      ProcessedItems{image_embedding_items_},
      ProcessedItems{video_items},
      ProcessedItems{audio_items},
  };
  uint32_t type = MMType::NONE;
  MMItemVec output_items;
  output_items.reserve(item_sources_.size());
  for (size_t index = 0; index < item_sources_.size(); ++index) {
    auto& processed = sources[static_cast<size_t>(item_sources_[index])];
    auto& item = processed.items_[processed.next_item_index_++];
    if (const auto& key = inputs_.items()[index].hash_key) {
      item.mutable_state().mutable_schedule_data().key = *key;
    }
    type |= item.type();
    output_items.emplace_back(std::move(item));
  }
  return MMData(type, std::move(output_items));
}

void CollectItemTensorVisitor::visit(MMDataItem& item) {
  for (const auto& [key, value] : item.data()) {
    visit(key, value);
  }
}

void CollectItemTensorVisitor::visit(const MMKey& key, const MMValue& value) {
  if (!black_keys_.contains(key)) {
    append_mm_tensors(value, datas_[key]);
  }
}

void EncoderInputGatherVisitor::visit(MMDataItem& item) {
  const auto& state = item.state();
  CHECK(static_cast<size_t>(state.seq_index()) < num_sequences_)
      << "invalid multimodal sequence index: " << state.seq_index();
  CHECK(state.mm_token_mask().defined())
      << "multimodal item without an mm_token_mask";
  if (item.is_embedded()) {
    return;
  }
  if (cache_ != nullptr) {
    const auto cached = cache_->lookup(state.schedule_data().key);
    HISTOGRAM_OBSERVE(encoder_cache_hit_rate, cached.has_value() ? 100 : 0);
    if (cached) {
      item.add(get_embedding_key(item.type()), *cached);
      return;
    }
  }

  auto& input_size = input_sizes_[modality_index(item.type())];
  ++input_size.item_count_;
  input_size.token_count_ += state.mm_token_num();
  collect_.visit(item);
}

EncoderOutputScatterVisitor::EncoderOutputScatterVisitor(
    const MMDict& data,
    const EncoderInputSizes& input_sizes,
    EncoderCache* cache)
    : cache_(cache) {
  size_t known_outputs = 0;
  for (size_t i = 0; i < kEncoderModalities.size(); ++i) {
    const auto type = kEncoderModalities[i].type_;
    const auto key = get_embedding_key(type);
    const auto& expected = input_sizes[i];
    const auto it = data.find(key);
    if (it == data.end()) {
      CHECK_EQ(expected.item_count_, 0) << "Missing encoder output for " << key;
      continue;
    }
    ++known_outputs;
    auto& output = outputs_[i];
    output.packed_ = std::get_if<torch::Tensor>(&it->second);
    if (output.packed_) {
      if (type == MMType::AUDIO && expected.item_count_ != 0) {
        CHECK(output.packed_->defined() && output.packed_->dim() == 2)
            << "Audio encoder output must be a matrix";
      }
      CHECK_EQ(output.packed_->size(/*dim=*/0), expected.token_count_)
          << "Unexpected encoder token count for " << key;
    } else {
      output.items_ = &std::get<std::vector<torch::Tensor>>(it->second);
      CHECK_EQ(output.items_->size(), expected.item_count_)
          << "Unexpected encoder output count for " << key;
    }
  }
  CHECK_EQ(known_outputs, data.size()) << "Unexpected encoder output key";
}

void EncoderOutputScatterVisitor::visit(MMDataItem& item) {
  if (item.is_embedded()) {
    return;
  }

  const auto type = item.type();
  auto& output = outputs_[modality_index(type)];
  torch::Tensor packed_view;
  const torch::Tensor* embedding;
  if (output.packed_) {
    const int64_t token_count = item.state().mm_token_num();
    packed_view =
        output.packed_->narrow(/*dim=*/0, output.offset_, token_count);
    output.offset_ += token_count;
    embedding = &packed_view;
  } else {
    embedding = &(*output.items_)[output.offset_++];
    if (type == MMType::AUDIO) {
      CHECK(embedding->defined() && embedding->dim() == 2)
          << "Audio encoder output must be a matrix";
      CHECK_EQ(embedding->size(/*dim=*/0), item.state().mm_token_num())
          << "audio encoder row count differs from mm_token_num";
    }
  }
  item.add(get_embedding_key(type), *embedding);
  if (cache_ != nullptr) {
    cache_->insert(item.state().schedule_data().key, *embedding);
  }
}

EncoderEmbeddingGatherVisitor::EncoderEmbeddingGatherVisitor(
    const std::vector<int32_t>& context_lens,
    const std::vector<int32_t>& scheduled_lens)
    : per_seq_context_lens_(context_lens),
      per_seq_scheduled_offsets_(scheduled_lens.size() + 1) {
  CHECK_EQ(context_lens.size(), scheduled_lens.size());
  for (size_t i = 0; i < scheduled_lens.size(); ++i) {
    CHECK_GE(context_lens[i], scheduled_lens[i])
        << "kv length below q length for seq " << i;
    per_seq_scheduled_offsets_[i + 1] =
        per_seq_scheduled_offsets_[i] + scheduled_lens[i];
  }
}

void EncoderEmbeddingGatherVisitor::visit(MMDataItem& item) {
  const auto& state = item.state();

  const int32_t seq_index = state.seq_index();
  const auto& token_pos = state.token_pos();
  const auto& schedule = state.schedule_data();
  const int32_t start_pos = schedule.start_pos;
  const int32_t end_pos = schedule.end_pos;
  const int32_t req_start_idx = per_seq_scheduled_offsets_[seq_index];
  const int32_t req_end_idx = per_seq_scheduled_offsets_[seq_index + 1];
  const int32_t computed_tokens_num =
      per_seq_context_lens_[seq_index] - (req_end_idx - req_start_idx);
  int32_t req_start_pos =
      req_start_idx + token_pos.offset - computed_tokens_num + start_pos;
  int32_t req_end_pos = req_start_pos + (end_pos - start_pos);
  CHECK_GE(req_start_pos, req_start_idx)
      << "multimodal scatter range starts before its sequence window";
  CHECK_LE(req_end_pos, req_end_idx)
      << "multimodal scatter range ends past its sequence window";

  const std::string key = get_embedding_key(item.type());
  const auto embedding = item.get(key);
  CHECK(embedding.has_value()) << "embedding not found for key: " << key;
  const auto& mask = state.mm_token_mask();
  int32_t emb_start = 0;
  int32_t emb_end = state.mm_token_num();
  const bool reaches_end = end_pos == mask.numel();
  if (start_pos != 0 || !reaches_end) {
    const auto host_mask = mask.to(/*device=*/torch::kCPU);
    if (start_pos != 0) {
      emb_start = host_mask.slice(/*dim=*/0, /*start=*/0, /*end=*/start_pos)
                      .sum()
                      .item<int32_t>();
    }
    if (!reaches_end) {
      emb_end = emb_start +
                host_mask.slice(/*dim=*/0, /*start=*/start_pos, /*end=*/end_pos)
                    .sum()
                    .item<int32_t>();
    }
  }
  auto& scheduled = scheduled_modalities_[modality_index(item.type())];
  scheduled.mask_.slice(
      /*dim=*/0, /*start=*/req_start_pos, /*end=*/req_end_pos) =
      mask.slice(/*dim=*/0, /*start=*/start_pos, /*end=*/end_pos);
  scheduled.embeddings_.push_back(
      embedding->slice(/*dim=*/0, /*start=*/emb_start, /*end=*/emb_end));
}

void EncoderEmbeddingGatherVisitor::gather(MMBatchData& mm_data,
                                           const torch::Device& device) {
  const auto mm_type = mm_data.type();
  const auto mask_options =
      torch::TensorOptions().dtype(/*dtype=*/torch::kBool).device(device);
  for (size_t i = 0; i < kEncoderModalities.size(); ++i) {
    if (mm_type & kEncoderModalities[i].type_) {
      scheduled_modalities_[i].mask_ =
          torch::zeros({per_seq_scheduled_offsets_.back()}, mask_options);
    }
  }
  mm_data.foreach (*this);
  MMDict data;
  for (size_t i = 0; i < scheduled_modalities_.size(); ++i) {
    auto& scheduled = scheduled_modalities_[i];
    const auto& modality = kEncoderModalities[i];
    if (scheduled.mask_.defined()) {
      data[modality.mask_key_] = std::move(scheduled.mask_);
    }
    if (scheduled.embeddings_.empty()) {
      continue;
    }
    const auto key = get_embedding_key(modality.type_);
    if (scheduled.embeddings_.size() == 1) {
      data[key] = scheduled.embeddings_.front().contiguous();
      continue;
    }
    torch::Tensor embedding;
    CHECK(safe_concat(scheduled.embeddings_, embedding))
        << "Failed to gather " << key;
    data[key] = std::move(embedding);
  }
  mm_data.replace(std::move(data));
}

void UpdateMMItemScheduleStateVisitor::visit(MMDataItem& item) {
  auto& schedule_data = item.mutable_state().mutable_schedule_data();
  auto& token_pos = item.state().token_pos();
  int32_t mm_end_idx = token_pos.offset + token_pos.length - 1;
  if (mm_end_idx < computed_token_num_) {
    return;
  }
  if (token_pos.offset >= computed_token_num_ + q_seq_len_) {
    return;
  }
  schedule_data.start_pos = std::max(computed_token_num_ - token_pos.offset, 0);
  schedule_data.end_pos = std::min(
      computed_token_num_ - token_pos.offset + q_seq_len_, token_pos.length);
  item.mutable_state().mutable_seq_index() = seq_idx_;
  scheduled_type_ |= item.type();
  mm_data_items_.push_back(item);
}

void prepare_mm_embeddings(MMBatchData& mm_data,
                           const torch::Device& device,
                           const std::vector<int32_t>& context_lens,
                           const std::vector<int32_t>& scheduled_lens,
                           EncoderCache* cache,
                           absl::FunctionRef<MMDict(MMBatchData&)> encode) {
  EncoderEmbeddingGatherVisitor embeddings(context_lens, scheduled_lens);
  EncoderInputGatherVisitor gather(context_lens.size(), cache);
  CHECK(mm_data.foreach (gather));
  if (std::ranges::any_of(gather.input_sizes_,
                          &EncoderInputSize::item_count_)) {
    mm_data.replace_tensors(std::move(gather.tensors_));
    const auto encoded = encode(mm_data);
    EncoderOutputScatterVisitor scatter(encoded, gather.input_sizes_, cache);
    mm_data.foreach (scatter);
  }

  embeddings.gather(mm_data, device);
}

}  // namespace xllm
