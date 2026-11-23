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

#include "core/framework/multimodal/mposition.h"

#include <glog/logging.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace xllm {
namespace {

torch::Tensor get_mm_tensor(const MMData& mm_data, const std::string& key) {
  return mm_data.get<torch::Tensor>(key).value_or(torch::Tensor());
}

}  // namespace

torch::Tensor build_mrope_positions(const torch::Tensor& input_ids,
                                    const torch::Tensor& attention_mask,
                                    const torch::Tensor& image_grid_thw,
                                    int64_t spatial_merge_size,
                                    const ModelArgs& model_args) {
  CHECK_GT(spatial_merge_size, 0);
  CHECK_EQ(input_ids.dim(), 2);
  CHECK(attention_mask.sizes() == input_ids.sizes());
  const int64_t batch_size = input_ids.size(/*dim=*/0);
  const int64_t seq_len = input_ids.size(/*dim=*/1);
  const int64_t num_image_grids =
      image_grid_thw.defined() ? image_grid_thw.size(/*dim=*/0) : 0;
  const int32_t image_token_id = model_args.image_token_id();
  const int32_t vision_start_token_id = model_args.vision_start_token_id();
  const auto long_opts = torch::TensorOptions()
                             .dtype(/*dtype=*/torch::kLong)
                             .device(/*device=*/torch::kCPU);
  const auto ids = input_ids.to(/*device=*/torch::kCPU, /*dtype=*/torch::kLong);
  const auto mask =
      attention_mask.to(/*device=*/torch::kCPU, /*dtype=*/torch::kBool);
  const auto grids =
      num_image_grids > 0 ? image_grid_thw.to(long_opts) : torch::Tensor();
  auto position_ids = torch::ones({3, batch_size, seq_len}, long_opts);
  auto positions = position_ids.accessor<int64_t, 3>();
  const auto token_ids = ids.accessor<int64_t, 2>();

  int64_t global_image_index = 0;
  for (int64_t b = 0; b < batch_size; ++b) {
    const auto columns = mask[b].nonzero();
    const auto* column = columns.const_data_ptr<int64_t>();
    const auto tokens = token_ids[b];
    const int64_t token_count = columns.size(/*dim=*/0);
    auto temporal = positions[0][b];
    auto height = positions[1][b];
    auto width = positions[2][b];
    int64_t st = 0;
    int64_t next_pos = 0;
    const auto write_text = [&](int64_t end) {
      for (; st < end; ++st) {
        const int64_t index = column[st];
        temporal[index] = height[index] = width[index] = next_pos++;
      }
    };

    for (int64_t image_start = 1; image_start < token_count; ++image_start) {
      if (tokens[column[image_start - 1]] != vision_start_token_id ||
          tokens[column[image_start]] != image_token_id) {
        continue;
      }
      CHECK_LT(global_image_index, num_image_grids)
          << "image_grid_thw count is smaller than required image tokens";
      const auto grid = grids[global_image_index++];
      const int64_t llm_grid_t = grid[0].item<int64_t>();
      const int64_t llm_grid_h = grid[1].item<int64_t>() / spatial_merge_size;
      const int64_t llm_grid_w = grid[2].item<int64_t>() / spatial_merge_size;
      int64_t image_end = image_start + 1;
      while (image_end < token_count &&
             tokens[column[image_end]] == image_token_id) {
        ++image_end;
      }
      const int64_t image_tokens = image_end - image_start;
      CHECK(llm_grid_t > 0 && llm_grid_h > 0 && llm_grid_w > 0 &&
            llm_grid_t <= image_tokens / llm_grid_h / llm_grid_w &&
            llm_grid_t * llm_grid_h * llm_grid_w == image_tokens)
          << "mRoPE image token span does not match image_grid_thw";

      write_text(image_start);
      for (int64_t t = 0; t < llm_grid_t; ++t) {
        for (int64_t h = 0; h < llm_grid_h; ++h) {
          for (int64_t w = 0; w < llm_grid_w; ++w) {
            const int64_t index = column[st++];
            temporal[index] = next_pos + t;
            height[index] = next_pos + h;
            width[index] = next_pos + w;
          }
        }
      }
      next_pos += std::max({llm_grid_t, llm_grid_h, llm_grid_w});
      image_start = image_end - 1;
    }
    write_text(token_count);
  }

  return position_ids.view(/*size=*/{3, -1}).to(input_ids.device());
}

MPositionGeneratorFactory& MPositionGeneratorFactory::get_instance() {
  static MPositionGeneratorFactory instance;
  return instance;
}

bool MPositionGeneratorFactory::register_creator(const std::string& name,
                                                 Creator creator) {
  auto [it, inserted] = creators_.emplace(name, std::move(creator));
  return inserted;
}

std::unique_ptr<MPositionGenerator>
MPositionGeneratorFactory::create_mposition_generator(const std::string& name) {
  auto it = creators_.find(name);
  if (it == creators_.end()) {
    LOG(FATAL) << "No mposition generator found: " << name;
  }

  return it->second();
}

std::tuple<torch::Tensor, int32_t> Glm4VMPositionGenerator::generate(
    Slice<int32_t> input_tokens,
    const MMData& mm_data,
    const ModelArgs& model_args) const {
  torch::Tensor image_grid_thw = get_mm_tensor(mm_data, "image_grid_thw");
  torch::Tensor video_grid_thw = get_mm_tensor(mm_data, "video_grid_thw");
  int32_t spatial_merge_size = model_args.mm_spatial_merge_size();
  int32_t image_token_id = model_args.image_token_id();
  int32_t video_start_token_id = model_args.video_start_token_id();
  int32_t video_end_token_id = model_args.video_end_token_id();

  torch::Dtype dtype = torch::kInt32;
  std::vector<std::pair<MMType::Value, int32_t>> groups;
  bool in_video = false;
  for (int32_t token : input_tokens) {
    if (token == video_start_token_id) {
      in_video = true;
    } else if (token == video_end_token_id) {
      in_video = false;
    }

    auto type = MMType::NONE;
    if (token == image_token_id) {
      type = in_video ? MMType::VIDEO : MMType::IMAGE;
    }
    if (!groups.empty() && groups.back().first == type) {
      ++groups.back().second;
    } else {
      groups.push_back({type, 1});
    }
  }
  int32_t image_index = 0;
  int32_t video_index = 0;
  int32_t video_group_index = 0;

  std::vector<torch::Tensor> llm_pos_ids_list;
  int32_t video_frame_num = 1;
  for (const auto& [type, text_len] : groups) {
    int32_t st_idx = 0;
    if (!llm_pos_ids_list.empty()) {
      st_idx = llm_pos_ids_list.back().max().item<int32_t>() + 1;
    }

    if (type == MMType::IMAGE) {
      torch::Tensor grid = image_grid_thw[image_index];
      int32_t t = grid[0].item<int32_t>();
      int32_t h = grid[1].item<int32_t>() / spatial_merge_size;
      int32_t w = grid[2].item<int32_t>() / spatial_merge_size;

      torch::Tensor t_arange =
          torch::arange(t, dtype).view({-1, 1}).expand({-1, h * w}).flatten();
      torch::Tensor h_arange =
          torch::arange(h, dtype).view({1, -1, 1}).expand({t, -1, w}).flatten();
      torch::Tensor w_arange =
          torch::arange(w, dtype).view({1, 1, -1}).expand({t, h, -1}).flatten();

      torch::Tensor pos = torch::stack({t_arange, h_arange, w_arange}) + st_idx;
      llm_pos_ids_list.push_back(pos);
      video_frame_num = 1;
      image_index++;
    } else if (type == MMType::VIDEO) {
      int32_t t = video_frame_num;
      int32_t h =
          video_grid_thw[video_index][1].item<int32_t>() / spatial_merge_size;
      int32_t w =
          video_grid_thw[video_index][2].item<int32_t>() / spatial_merge_size;

      for (int32_t t_idx = 0; t_idx < t; ++t_idx) {
        torch::Tensor t_tensor =
            torch::full({1, h * w}, t_idx, dtype).flatten();
        torch::Tensor h_tensor = torch::arange(h, dtype)
                                     .view({1, -1, 1})
                                     .expand({1, -1, w})
                                     .flatten();
        torch::Tensor w_tensor = torch::arange(w, dtype)
                                     .view({1, 1, -1})
                                     .expand({1, h, -1})
                                     .flatten();

        torch::Tensor pos =
            torch::stack({t_tensor, h_tensor, w_tensor}) + st_idx;
        llm_pos_ids_list.push_back(pos);
      }

      video_group_index++;
      if (video_group_index >= video_grid_thw[video_index][0].item<int32_t>()) {
        video_index++;
        video_group_index = 0;
      }
      video_frame_num++;
    } else {
      torch::Tensor arange =
          torch::arange(text_len, dtype).view({1, -1}).expand({3, -1}) + st_idx;
      llm_pos_ids_list.push_back(arange);
      video_frame_num = 1;
    }
  }

  torch::Tensor llm_positions =
      torch::cat(llm_pos_ids_list, /*dim=*/1).reshape({3, -1});
  int32_t mrope_position_delta = llm_positions.max().item<int32_t>() + 1 -
                                 static_cast<int32_t>(input_tokens.size());

  return std::make_pair(llm_positions, mrope_position_delta);
}

std::tuple<torch::Tensor, int32_t> QwenVLMPositionGenerator::generate(
    Slice<int32_t> input_tokens,
    const MMData& mm_data,
    const ModelArgs& model_args) const {
  torch::Tensor image_grid_thw = get_mm_tensor(mm_data, "image_grid_thw");
  torch::Tensor video_grid_thw = get_mm_tensor(mm_data, "video_grid_thw");
  torch::Tensor second_per_grid_ts =
      get_mm_tensor(mm_data, "second_per_grid_ts");
  int32_t image_token_id = model_args.image_token_id();
  int32_t video_token_id = model_args.video_token_id();
  int32_t vision_start_token_id = model_args.vision_start_token_id();
  int32_t spatial_merge_size = model_args.mm_spatial_merge_size();
  float tokens_per_second = model_args.mm_tokens_per_second();

  torch::Tensor input_tokens_tensor =
      torch::tensor(std::vector<int32_t>(input_tokens), torch::kInt32);
  torch::Tensor vision_start_indices =
      torch::argwhere(input_tokens_tensor == vision_start_token_id).squeeze(1);

  torch::Tensor vision_tokens =
      input_tokens_tensor.index({vision_start_indices + 1});
  int32_t image_nums =
      torch::sum(vision_tokens == image_token_id).item<int32_t>();
  int32_t video_nums =
      torch::sum(vision_tokens == video_token_id).item<int32_t>();

  std::vector<torch::Tensor> llm_pos_ids_list;
  int32_t st = 0;
  int32_t remain_images = image_nums;
  int32_t remain_videos = video_nums;
  int32_t image_index = 0;
  int32_t video_index = 0;

  for (int32_t i = 0; i < image_nums + video_nums; ++i) {
    float video_second_per_grid_t = 1.0f;
    int32_t ed_image = static_cast<int32_t>(input_tokens.size()) + 1;
    int32_t ed_video = static_cast<int32_t>(input_tokens.size()) + 1;

    if (remain_images > 0) {
      auto it = std::find(
          input_tokens.begin() + st, input_tokens.end(), image_token_id);
      if (it != input_tokens.end()) {
        ed_image =
            static_cast<int32_t>(std::distance(input_tokens.begin(), it));
      }
    }

    if (remain_videos > 0) {
      auto it = std::find(
          input_tokens.begin() + st, input_tokens.end(), video_token_id);
      if (it != input_tokens.end()) {
        ed_video =
            static_cast<int32_t>(std::distance(input_tokens.begin(), it));
      }
    }

    int32_t t = 0;
    int32_t h = 0;
    int32_t w = 0;
    int32_t ed = 0;
    if (ed_image < ed_video) {
      t = image_grid_thw[image_index][0].item<int32_t>();
      h = image_grid_thw[image_index][1].item<int32_t>();
      w = image_grid_thw[image_index][2].item<int32_t>();
      image_index++;
      remain_images--;
      ed = ed_image;
    } else {
      t = video_grid_thw[video_index][0].item<int32_t>();
      h = video_grid_thw[video_index][1].item<int32_t>();
      w = video_grid_thw[video_index][2].item<int32_t>();

      video_second_per_grid_t = second_per_grid_ts[video_index].item<float>();

      video_index++;
      remain_videos--;
      ed = ed_video;
    }

    int32_t llm_grid_t = t;
    int32_t llm_grid_h = h / spatial_merge_size;
    int32_t llm_grid_w = w / spatial_merge_size;
    int32_t text_len = ed - st;

    int32_t st_idx = 0;
    if (!llm_pos_ids_list.empty()) {
      st_idx = llm_pos_ids_list.back().max().item<int32_t>() + 1;
    }

    if (text_len > 0) {
      torch::Tensor text_pos =
          torch::arange(text_len, torch::kInt32).view({1, -1}).expand({3, -1}) +
          st_idx;
      llm_pos_ids_list.push_back(text_pos);
    }

    torch::Tensor t_index = (torch::arange(llm_grid_t, torch::kInt32)
                                 .view({-1, 1})
                                 .expand({-1, llm_grid_h * llm_grid_w}) *
                             video_second_per_grid_t * tokens_per_second)
                                .to(torch::kInt32)
                                .flatten();

    torch::Tensor h_index = torch::arange(llm_grid_h, torch::kInt32)
                                .view({1, -1, 1})
                                .expand({llm_grid_t, -1, llm_grid_w})
                                .flatten();

    torch::Tensor w_index = torch::arange(llm_grid_w, torch::kInt32)
                                .view({1, 1, -1})
                                .expand({llm_grid_t, llm_grid_h, -1})
                                .flatten();

    torch::Tensor visual_pos =
        torch::stack({t_index, h_index, w_index}) + text_len + st_idx;
    llm_pos_ids_list.push_back(visual_pos);

    st = ed + llm_grid_t * llm_grid_h * llm_grid_w;
  }

  if (st < static_cast<int32_t>(input_tokens.size())) {
    int32_t st_idx = 0;
    if (!llm_pos_ids_list.empty()) {
      st_idx = llm_pos_ids_list.back().max().item<int32_t>() + 1;
    }

    int32_t text_len = static_cast<int32_t>(input_tokens.size()) - st;
    torch::Tensor text_pos =
        torch::arange(text_len, torch::kInt32).view({1, -1}).expand({3, -1}) +
        st_idx;
    llm_pos_ids_list.push_back(text_pos);
  }

  torch::Tensor llm_positions =
      torch::cat(llm_pos_ids_list, 1).reshape({3, -1});
  int32_t mrope_position_delta = llm_positions.max().item<int32_t>() + 1 -
                                 static_cast<int32_t>(input_tokens.size());
  return std::make_tuple(llm_positions, mrope_position_delta);
}

torch::Tensor expand_video_grid_to_frames(const torch::Tensor& video_grid_thw) {
  const auto frame_counts =
      video_grid_thw.select(/*dim=*/1, /*index=*/0).to(/*dtype=*/torch::kLong);
  auto frame_grids =
      torch::repeat_interleave(video_grid_thw, frame_counts, /*dim=*/0);
  frame_grids.select(/*dim=*/1, /*index=*/0).fill_(/*value=*/1);
  return frame_grids;
}

std::tuple<torch::Tensor, int32_t> Qwen3VLMPositionGenerator::generate(
    Slice<int32_t> input_tokens,
    const MMData& mm_data,
    const ModelArgs& model_args) const {
  torch::Tensor image_grid_thw = get_mm_tensor(mm_data, "image_grid_thw");
  torch::Tensor video_grid_thw = get_mm_tensor(mm_data, "video_grid_thw");
  int32_t image_token_id = model_args.image_token_id();
  int32_t video_token_id = model_args.video_token_id();
  int32_t vision_start_token_id = model_args.vision_start_token_id();
  int32_t spatial_merge_size = model_args.mm_spatial_merge_size();

  if (video_grid_thw.defined() && video_grid_thw.numel() > 0) {
    video_grid_thw = expand_video_grid_to_frames(video_grid_thw);
  }

  torch::Tensor input_tokens_tensor =
      torch::tensor(std::vector<int32_t>(input_tokens), torch::kInt32);
  torch::Tensor vision_start_indices =
      torch::argwhere(input_tokens_tensor == vision_start_token_id).squeeze(1);
  torch::Tensor vision_tokens =
      input_tokens_tensor.index({vision_start_indices + 1});

  int32_t image_nums =
      torch::sum(vision_tokens == image_token_id).item<int32_t>();
  int32_t video_nums =
      torch::sum(vision_tokens == video_token_id).item<int32_t>();

  std::vector<torch::Tensor> llm_pos_ids_list;
  int32_t st = 0;
  int32_t remain_images = image_nums;
  int32_t remain_videos = video_nums;
  int32_t image_index = 0;
  int32_t video_index = 0;

  for (int32_t i = 0; i < image_nums + video_nums; ++i) {
    int32_t ed_image = static_cast<int32_t>(input_tokens.size()) + 1;
    int32_t ed_video = static_cast<int32_t>(input_tokens.size()) + 1;

    if (remain_images > 0) {
      auto it = std::find(
          input_tokens.begin() + st, input_tokens.end(), image_token_id);
      if (it != input_tokens.end()) {
        ed_image =
            static_cast<int32_t>(std::distance(input_tokens.begin(), it));
      }
    }

    if (remain_videos > 0) {
      auto it = std::find(
          input_tokens.begin() + st, input_tokens.end(), video_token_id);
      if (it != input_tokens.end()) {
        ed_video =
            static_cast<int32_t>(std::distance(input_tokens.begin(), it));
      }
    }

    int32_t t = 0;
    int32_t h = 0;
    int32_t w = 0;
    int32_t ed = 0;
    if (ed_image < ed_video) {
      t = image_grid_thw[image_index][0].item<int32_t>();
      h = image_grid_thw[image_index][1].item<int32_t>();
      w = image_grid_thw[image_index][2].item<int32_t>();
      image_index++;
      remain_images--;
      ed = ed_image;
    } else {
      t = video_grid_thw[video_index][0].item<int32_t>();
      h = video_grid_thw[video_index][1].item<int32_t>();
      w = video_grid_thw[video_index][2].item<int32_t>();
      video_index++;
      remain_videos--;
      ed = ed_video;
    }

    int32_t llm_grid_t = t;
    int32_t llm_grid_h = h / spatial_merge_size;
    int32_t llm_grid_w = w / spatial_merge_size;
    int32_t text_len = ed - st;

    int32_t st_idx = 0;
    if (!llm_pos_ids_list.empty()) {
      st_idx = llm_pos_ids_list.back().max().item<int32_t>() + 1;
    }

    if (text_len > 0) {
      torch::Tensor text_pos =
          torch::arange(text_len, torch::kInt32).view({1, -1}).expand({3, -1}) +
          st_idx;
      llm_pos_ids_list.push_back(text_pos);
    }

    torch::Tensor t_index = torch::arange(llm_grid_t, torch::kInt32)
                                .view({-1, 1})
                                .expand({-1, llm_grid_h * llm_grid_w})
                                .flatten();

    torch::Tensor h_index = torch::arange(llm_grid_h, torch::kInt32)
                                .view({1, -1, 1})
                                .expand({llm_grid_t, -1, llm_grid_w})
                                .flatten();

    torch::Tensor w_index = torch::arange(llm_grid_w, torch::kInt32)
                                .view({1, 1, -1})
                                .expand({llm_grid_t, llm_grid_h, -1})
                                .flatten();

    torch::Tensor visual_pos =
        torch::stack({t_index, h_index, w_index}) + text_len + st_idx;
    llm_pos_ids_list.push_back(visual_pos);

    st = ed + llm_grid_t * llm_grid_h * llm_grid_w;
  }

  if (st < static_cast<int32_t>(input_tokens.size())) {
    int32_t st_idx = 0;
    if (!llm_pos_ids_list.empty()) {
      st_idx = llm_pos_ids_list.back().max().item<int32_t>() + 1;
    }

    int32_t text_len = static_cast<int32_t>(input_tokens.size()) - st;
    torch::Tensor text_pos =
        torch::arange(text_len, torch::kInt32).view({1, -1}).expand({3, -1}) +
        st_idx;
    llm_pos_ids_list.push_back(text_pos);
  }

  torch::Tensor llm_positions =
      torch::cat(llm_pos_ids_list, 1).reshape({3, -1});
  int32_t mrope_position_delta = llm_positions.max().item<int32_t>() + 1 -
                                 static_cast<int32_t>(input_tokens.size());
  return std::make_tuple(llm_positions, mrope_position_delta);
}

}  // namespace xllm
