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

#include <glog/logging.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/tokenizer/tokenizer_args.h"
#include "processors/audio_processor.h"
#include "processors/image_processor.h"
#include "processors/multimodal_processor.h"
#include "processors/prompt_processor.h"
#include "processors/video_processor.h"

namespace xllm {

class ModelArgs;
class Tokenizer;

class MultimodalProcessorPipeline : public MultimodalProcessorBase {
 public:
  ~MultimodalProcessorPipeline() override;

 protected:
  MultimodalProcessorPipeline(std::shared_ptr<Tokenizer> tokenizer,
                              const TokenizerArgs& tokenizer_args,
                              int32_t max_sequence_length);

  bool tokenize(const std::string& prompt,
                std::vector<int32_t>& token_ids,
                bool add_special_tokens) const;

  std::vector<bool> tokenize_batch(const std::vector<std::string>& prompts,
                                   std::vector<std::vector<int32_t>>& token_ids,
                                   bool add_special_tokens) const;

  void assign_mm_hash_keys(const MMInput& mm_input, MMData& mm_data) const;

  void pad_to_max_length(std::vector<int32_t>& token_ids) const;

 private:
  std::shared_ptr<Tokenizer> tokenizer_;
  TokenizerArgs tokenizer_args_;
  int32_t max_sequence_length_ = 0;
};

template <typename PromptProcessor,
          typename ImageProcessor = ImageNoneProcessor,
          typename VideoProcessor = VideoNoneProcessor,
          typename AudioProcessor = AudioNoneProcessor>
class MultimodalProcessor final : public MultimodalProcessorPipeline {
 public:
  bool supports_multimodal() const override {
    return !std::is_same_v<ImageProcessor, ImageNoneProcessor> ||
           !std::is_same_v<VideoProcessor, VideoNoneProcessor> ||
           !std::is_same_v<AudioProcessor, AudioNoneProcessor>;
  }

  MultimodalProcessor(const ModelArgs& model_args,
                      std::shared_ptr<Tokenizer> tokenizer,
                      const TokenizerArgs& tokenizer_args,
                      int32_t max_sequence_length = 0,
                      std::optional<std::string> model_path = std::nullopt)
      : MultimodalProcessorPipeline(std::move(tokenizer),
                                    tokenizer_args,
                                    max_sequence_length),
        image_processor_(
            create_image_processor(model_args, std::move(model_path))),
        video_processor_(std::make_unique<VideoProcessor>(model_args)),
        audio_processor_(std::make_unique<AudioProcessor>(model_args)),
        prompt_processor_(std::make_unique<PromptProcessor>(model_args)) {}

  ~MultimodalProcessor() override = default;

  const VideoFrameSampler* video_frame_sampler() const override {
    return video_processor_.get();
  }

  bool process_prompt(std::string& prompt,
                      MMData& mm_data,
                      std::vector<int32_t>& token_ids,
                      bool add_special_tokens = true) override {
    if (!prompt_processor_->process(prompt, mm_data)) {
      return false;
    }
    if (!tokenize(prompt, token_ids, add_special_tokens)) {
      return false;
    }
    return prompt_processor_->find_mm_spans(token_ids, mm_data);
  }

  bool process_prompt_tokens(MMData& mm_data,
                             std::vector<int32_t>& token_ids) override {
    pad_to_max_length(token_ids);
    return mm_data.empty() ||
           prompt_processor_->find_mm_spans(token_ids, mm_data);
  }

  std::vector<bool> process_prompts(
      std::vector<std::string>& prompts,
      std::vector<MMData>& mm_data,
      std::vector<std::vector<int32_t>>& token_ids,
      bool add_special_tokens = true) override {
    CHECK_EQ(prompts.size(), mm_data.size());
    token_ids.clear();
    token_ids.resize(prompts.size());
    std::vector<bool> processed(prompts.size(), false);
    std::vector<std::string> texts;
    std::vector<size_t> indices;
    texts.reserve(prompts.size());
    indices.reserve(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
      if (!prompt_processor_->process(prompts[i], mm_data[i])) {
        continue;
      }
      texts.emplace_back(std::move(prompts[i]));
      indices.emplace_back(i);
    }

    std::vector<std::vector<int32_t>> tokens;
    const std::vector<bool> encoded =
        tokenize_batch(texts, tokens, add_special_tokens);
    for (size_t j = 0; j < indices.size(); ++j) {
      const size_t i = indices[j];
      prompts[i] = std::move(texts[j]);
      token_ids[i] = std::move(tokens[j]);
      processed[i] = encoded[j] &&
                     prompt_processor_->find_mm_spans(token_ids[i], mm_data[i]);
    }
    return processed;
  }

  bool process_multimodal(const MMInput& inputs, MMData& data) const override {
    MMInputGatherVisitor gather;
    inputs.foreach (gather);

    std::vector<MMDataItem> image_items;
    if (!gather.images_.empty() &&
        !process_images(gather.images_, image_items)) {
      LOG(ERROR) << "Process image failed.";
      return false;
    }

    std::vector<MMDataItem> video_items;
    if (!gather.videos_.empty() &&
        !process_videos(gather.videos_, gather.video_metadata_, video_items)) {
      LOG(ERROR) << "Process video failed.";
      return false;
    }

    std::vector<MMDataItem> audio_items;
    if (!gather.audios_.empty() &&
        !process_audios(gather.audios_, gather.audio_metadata_, audio_items)) {
      LOG(ERROR) << "Process audio failed.";
      return false;
    }

    MMItemVec output_items =
        gather.finish(image_items, video_items, audio_items);
    data.set(gather.data_type_, std::move(output_items));

    assign_mm_hash_keys(inputs, data);
    return true;
  }

 private:
  struct ImageBatchBucket {
    std::vector<size_t> indices;
    std::vector<torch::Tensor> images;
  };

  auto group_images_by_shape(const std::vector<torch::Tensor>& images) const {
    using ImageShape = std::array<int64_t, 3>;
    std::map<ImageShape, ImageBatchBucket> buckets;
    const size_t image_size = images.size();
    for (size_t index = 0; index < image_size; ++index) {
      const torch::Tensor& image = images[index];
      const auto sizes = image.sizes();
      ImageShape shape = {sizes[0], sizes[1], sizes[2]};
      ImageBatchBucket& bucket = buckets[shape];
      bucket.indices.push_back(index);
      bucket.images.push_back(image);
    }
    return buckets;
  }

  bool process_images(const std::vector<torch::Tensor>& images,
                      std::vector<MMDataItem>& output_items) const {
    output_items.clear();
    output_items.assign(images.size(), MMDataItem(MMType::NONE));
    const auto image_buckets = group_images_by_shape(images);
    for (const auto& image_bucket : image_buckets) {
      const ImageBatchBucket& bucket = image_bucket.second;
      std::vector<MMDataItem> batch_items;
      if (!image_processor_->process(bucket.images, batch_items)) {
        LOG(ERROR)
            << "Failed to process image batch. The shape(channels, height, "
               "width) is: "
            << bucket.images[0].sizes();
        return false;
      }
      CHECK(batch_items.size() == bucket.indices.size())
          << "image processor returned mismatched batch result count.";
      const size_t bucket_size = bucket.indices.size();
      for (size_t index = 0; index < bucket_size; ++index) {
        const size_t output_index = bucket.indices[index];
        output_items[output_index] = std::move(batch_items[index]);
      }
    }
    return true;
  }

  bool process_videos(const std::vector<torch::Tensor>& videos,
                      const std::vector<VideoMetadata>& video_metadata,
                      std::vector<MMDataItem>& output_items) const {
    output_items.clear();
    output_items.reserve(videos.size());
    const size_t video_size = videos.size();
    for (size_t index = 0; index < video_size; ++index) {
      MMDataItem item(MMType::VIDEO);
      if (!video_processor_->process(
              videos[index], video_metadata[index], item)) {
        LOG(ERROR) << "Failed to process video. The shape(num_frames, "
                      "channels, height, width) is: "
                   << videos[index].sizes();
        return false;
      }
      output_items.push_back(std::move(item));
    }
    return true;
  }

  bool process_audios(const std::vector<torch::Tensor>& audios,
                      const std::vector<AudioMetadata>& audio_metadata,
                      std::vector<MMDataItem>& output_items) const {
    output_items.clear();
    output_items.reserve(audios.size());
    const size_t audio_size = audios.size();
    for (size_t index = 0; index < audio_size; ++index) {
      MMDataItem item(MMType::AUDIO);
      if (!audio_processor_->process(
              audios[index], audio_metadata[index], item)) {
        return false;
      }
      output_items.push_back(std::move(item));
    }
    return true;
  }

  static std::unique_ptr<ImageProcessor> create_image_processor(
      const ModelArgs& model_args,
      std::optional<std::string> model_path) {
    if constexpr (std::is_constructible_v<ImageProcessor,
                                          const ModelArgs&,
                                          std::string>) {
      if (model_path.has_value()) {
        return std::make_unique<ImageProcessor>(model_args,
                                                std::move(*model_path));
      }
    }
    return std::make_unique<ImageProcessor>(model_args);
  }

  std::unique_ptr<ImageProcessor> image_processor_;
  std::unique_ptr<VideoProcessor> video_processor_;
  std::unique_ptr<AudioProcessor> audio_processor_;
  std::unique_ptr<PromptProcessor> prompt_processor_;
};

}  // namespace xllm
