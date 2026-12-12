/* Copyright 2025-2026 The xLLM Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================*/

#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/model/dit_model_output.h"
#include "core/framework/model/dit_model_params.h"
#include "core/framework/model_context/model_context.h"
#include "core/framework/model_loader/dit_model_loader.h"
#include "core/framework/multimodal/mposition.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/request/dit_request_state.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/layers/cuda/flashinfer_workspace.h"
#include "models/dit/autoencoders/autoencoder_kl.h"
#include "models/dit/pipelines/pipeline_longcat_image.h"
#include "models/dit/schedulers/flowmatch_euler_discrete_scheduler.h"
#include "models/dit/transformers/transformer_longcat_image.h"
#include "models/model_registry.h"
#include "models/vlm/qwen2_5_vl.h"
#include "processors/qwen2_vl_image_processor.h"
#include "processors/transforms.h"

namespace xllm {

// Prompt template constants for LongCat-Image-Edit
// Ref:
// https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/longcat_image/pipeline_longcat_image_edit.py
// Prefix includes <|vision_start|><|image_pad|><|vision_end|> where
// <|image_pad|> is replaced with num_image_tokens copies at runtime
constexpr const char* PROMPT_TEMPLATE_ENCODE_PREFIX_EDIT =
    "<|im_start|>system\nAs an image editing expert, first analyze the content "
    "and attributes of the input image(s). Then, based on the user's editing "
    "instructions, clearly and precisely determine how to modify the given "
    "image(s), ensuring that only the specified parts are altered and all "
    "other aspects remain consistent with the original(s).<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>";
constexpr const char* PROMPT_TEMPLATE_ENCODE_SUFFIX_EDIT =
    "<|im_end|>\n<|im_start|>assistant\n";

// Helper copied from diffusers LongCatImageEditPipeline.calculate_dimensions
inline std::pair<int64_t, int64_t> calculate_dimensions_edit(
    int64_t target_area,
    float ratio) {
  double width = std::sqrt(static_cast<double>(target_area) * ratio);
  double height = width / ratio;

  auto round_to_16 = [](double x) -> int64_t {
    int64_t v = static_cast<int64_t>(x);
    if (v % 16 != 0) v = (v / 16 + 1) * 16;
    return v;
  };

  int64_t w = round_to_16(width);
  int64_t h = round_to_16(height);
  return {w, h};
}

// LongCat-Image-Edit pipeline for CUDA backend.
class LongCatImageEditPipelineImpl : public torch::nn::Module {
 public:
  explicit LongCatImageEditPipelineImpl(const DiTModelContext& context)
      : context_(context),
        vl_image_processor_(context.get_model_args("text_encoder")) {
    const auto& model_args = context.get_model_args("vae");
    options_ = context.get_tensor_options();

    // Initialize FlashinferWorkspace for attention operations
    layer::flashinfer::FlashinferWorkspace::get_instance().initialize(
        options_.device());

    vae_scale_factor_ = 1 << (model_args.block_out_channels().size() - 1);
    vae_shift_factor_ = model_args.shift_factor();
    vae_scaling_factor_ = model_args.scale_factor();

    LOG(INFO) << "Initializing LongCat-Image-Edit pipeline...";

    vae_image_processor_ =
        VAEImageProcessor(ModelContext(context.get_parallel_args(),
                                       context.get_model_args("vae"),
                                       context.get_quant_args("vae"),
                                       context.get_tensor_options()),
                          /*do_resize=*/true,
                          /*do_normalize=*/true,
                          /*do_binarize=*/false,
                          /*do_convert_rgb=*/false,
                          /*do_convert_grayscale=*/false,
                          model_args.latent_channels());
    vae_ = VAE(ModelContext(context.get_parallel_args(),
                            context.get_model_args("vae"),
                            context.get_quant_args("vae"),
                            context.get_tensor_options()));

    pos_embed_ = register_module(
        "pos_embed",
        LongCatImagePosEmbed(
            kLongCatRopeScaleBase,
            context.get_model_args("transformer").axes_dims_rope()));
    transformer_ = LongCatImageTransformer2DModel(
        ModelContext(context.get_parallel_args(),
                     context.get_model_args("transformer"),
                     context.get_quant_args("transformer"),
                     context.get_tensor_options()));

    const auto& original_parallel_args = context.get_parallel_args();
    ParallelArgs vlm_parallel_args = original_parallel_args;
    if (original_parallel_args.tp_group_ == nullptr) {
      LOG(INFO)
          << "Creating real ProcessGroup for single-device VLM initialization.";
      vlm_tp_group_ = create_process_group(0,
                                           1,
                                           1,
                                           29501,  // Different port from T2I
                                           false,
                                           "127.0.0.1",
                                           "vlm_tp_group_longcat_edit",
                                           options_.device());
      vlm_parallel_args.tp_group_ = vlm_tp_group_.get();
    }

    LOG(INFO)
        << "LongCat-Image-Edit uses Qwen2_5_VL as text encoder (edit mode)";
    text_encoder_ = Qwen2_5_VLForConditionalGeneration(
        ModelContext(vlm_parallel_args,
                     context.get_model_args("text_encoder"),
                     context.get_quant_args("text_encoder"),
                     context.get_tensor_options()));

    scheduler_ = FlowMatchEulerDiscreteScheduler(
        ModelContext(context.get_parallel_args(),
                     context.get_model_args("scheduler"),
                     context.get_quant_args("scheduler"),
                     context.get_tensor_options()));

    prompt_template_encode_prefix_ = PROMPT_TEMPLATE_ENCODE_PREFIX_EDIT;
    prompt_template_encode_suffix_ = PROMPT_TEMPLATE_ENCODE_SUFFIX_EDIT;

    register_module("vae", vae_);
    register_module("vae_image_processor", vae_image_processor_);
    register_module("transformer", transformer_);
    register_module("text_encoder", text_encoder_);
    register_module("scheduler", scheduler_);
  }

  DiTForwardOutput forward(const DiTModelParams& input) {
    auto output = forward_(input);
    DiTForwardOutput result;
    result.tensors = torch::chunk(output, output.size(/*dim=*/0), /*dim=*/0);
    return result;
  }

  void load_model(std::unique_ptr<DiTModelLoader> loader) {
    LOG(INFO) << "LongCat-Image-Edit pipeline loading model from "
              << loader->model_root_path();
    auto transformer_loader = loader->take_component_loader("transformer");
    auto vae_loader = loader->take_component_loader("vae");
    auto text_encoder_loader = loader->take_component_loader("text_encoder");
    auto tokenizer_loader = loader->take_component_loader("tokenizer");

    transformer_->load_model(std::move(transformer_loader));
    transformer_->to(options_.device());
    vae_->load_model(std::move(vae_loader));
    vae_->to(options_.device());
    text_encoder_->load_model(std::move(text_encoder_loader));
    text_encoder_->to(options_.device());
    tokenizer_ = tokenizer_loader->tokenizer();
  }

 private:
  torch::Tensor prepare_text_ids(int64_t num_tokens) {
    const auto options = options_.dtype(/*dtype=*/torch::kInt64);
    auto ids = torch::zeros({num_tokens, 3}, options);
    const auto positions = torch::arange(num_tokens, options);
    ids.select(/*dim=*/1, /*index=*/1).copy_(positions);
    ids.select(/*dim=*/1, /*index=*/2).copy_(positions);
    return ids.to(/*dtype=*/torch::kFloat32);
  }

  // Generic position IDs for image tokens, following
  // diffusers.prepare_pos_ids(type="image").
  torch::Tensor prepare_image_pos_ids(int64_t modality_id,
                                      int64_t start_row,
                                      int64_t start_col,
                                      int64_t height,
                                      int64_t width) {
    torch::TensorOptions int_options =
        options_.dtype(torch::kInt64).device(options_.device());
    torch::Tensor pos_ids =
        torch::zeros({height, width, 3}, int_options);  // [H, W, 3]

    // modality id
    pos_ids.select(2, 0).fill_(modality_id);

    auto height_range = torch::arange(height, int_options).unsqueeze(1);
    auto width_range = torch::arange(width, int_options).unsqueeze(0);

    pos_ids.select(2, 1) += height_range + start_row;
    pos_ids.select(2, 2) += width_range + start_col;

    torch::TensorOptions float32_options =
        options_.dtype(torch::kFloat32).device(options_.device());
    torch::Tensor pos_ids_f32 = pos_ids.to(float32_options);
    pos_ids_f32 = pos_ids_f32.view({height * width, 3});

    return pos_ids_f32;
  }

  torch::Tensor pack_latents(const torch::Tensor& latents,
                             int64_t batch_size,
                             int64_t num_channels_latents,
                             int64_t height,
                             int64_t width) {
    torch::Tensor latents_packed = latents.view(
        {batch_size, num_channels_latents, height / 2, 2, width / 2, 2});
    latents_packed = latents_packed.permute({0, 2, 4, 1, 3, 5});
    latents_packed = latents_packed.reshape(
        {batch_size, (height / 2) * (width / 2), num_channels_latents * 4});
    return latents_packed;
  }

  torch::Tensor unpack_latents(const torch::Tensor& latents,
                               int64_t height,
                               int64_t width,
                               int64_t vae_scale_factor) {
    int64_t batch_size = latents.size(0);
    int64_t channels = latents.size(2);
    height = 2 * (height / (vae_scale_factor * 2));
    width = 2 * (width / (vae_scale_factor * 2));

    torch::Tensor latents_unpacked =
        latents.view({batch_size, height / 2, width / 2, channels / 4, 2, 2});
    latents_unpacked = latents_unpacked.permute({0, 3, 1, 4, 2, 5});
    latents_unpacked = latents_unpacked.reshape(
        {batch_size, channels / (2 * 2), height, width});
    return latents_unpacked;
  }

  // Helper function: split quotation marks (simplified version, shared with
  // T2I pipeline)
  static std::vector<std::pair<std::string, bool>> split_quotation(
      const std::string& prompt_text) {
    std::vector<std::pair<std::string, bool>> result;
    std::string current;
    bool in_quotes = false;
    char quote_char = '\0';

    for (size_t i = 0; i < prompt_text.length(); ++i) {
      char c = prompt_text[i];
      if ((c == '\'' || c == '\"') && !in_quotes) {
        if (!current.empty()) {
          result.emplace_back(current, false);
          current.clear();
        }
        in_quotes = true;
        quote_char = c;
        current += c;
      } else if (in_quotes && c == quote_char) {
        current += c;
        result.emplace_back(current, true);
        current.clear();
        in_quotes = false;
        quote_char = '\0';
      } else {
        current += c;
      }
    }
    if (!current.empty()) {
      result.emplace_back(current, in_quotes);
    }
    return result;
  }

  torch::Tensor encode_prompt_qwen(const std::vector<std::string>& prompt,
                                   const torch::Tensor& image,
                                   int64_t max_sequence_length) {
    CHECK(tokenizer_ != nullptr) << "Tokenizer not loaded";
    CHECK(!text_encoder_.is_empty()) << "Text encoder not loaded";

    const auto& text_encoder_args = context_.get_model_args("text_encoder");
    const int32_t merge_size = text_encoder_args.mm_image_merge_size();
    CHECK_GT(merge_size, 0);
    int64_t merge_length = static_cast<int64_t>(merge_size) * merge_size;

    std::vector<MMDataItem> mm_items;
    CHECK(vl_image_processor_.process({image}, mm_items))
        << "VL image processor failed";

    torch::Tensor image_grid_thw =
        mm_items[0].get(/*key=*/"image_grid_thw").value();

    int64_t num_image_tokens =
        image_grid_thw.prod().item<int64_t>() / merge_length;

    // 2. Build prefix string: replace <|image_pad|> with num_image_tokens
    //    copies (diffusers replacement logic).
    static const std::string kImagePad("<|image_pad|>");
    std::string prefix_str = prompt_template_encode_prefix_;
    size_t pos = 0;
    while ((pos = prefix_str.find(kImagePad, pos)) != std::string::npos) {
      std::string replacement;
      for (int64_t i = 0; i < num_image_tokens; ++i) {
        replacement += kImagePad;
      }
      prefix_str.replace(pos, kImagePad.size(), replacement);
      pos += replacement.size();
    }

    // 3. Tokenize prefix (now includes vision tokens) and suffix.
    std::vector<int32_t> prefix_tokens;
    CHECK(tokenizer_->encode(prefix_str, &prefix_tokens, false));
    const auto vision_start = std::ranges::find(
        prefix_tokens, text_encoder_args.vision_start_token_id());
    CHECK(vision_start != prefix_tokens.end())
        << "LongCat image prefix has no vision start token";
    const int64_t prefix_len = vision_start - prefix_tokens.begin();

    std::vector<int32_t> suffix_tokens;
    CHECK(tokenizer_->encode(prompt_template_encode_suffix_,
                             &suffix_tokens,
                             /*add_special_tokens=*/false));
    const int64_t suffix_len = suffix_tokens.size();

    int32_t pad_token_id = text_encoder_args.pad_token_id();
    if (pad_token_id == 0) {
      const auto pad_id = tokenizer_->token_to_id(/*token=*/"<|endoftext|>");
      pad_token_id = pad_id && *pad_id != 0 ? *pad_id : 151643;
    }

    const int64_t batch_size = prompt.size();
    const int64_t prefix_full_len = prefix_tokens.size();
    const int64_t total_seq_len =
        prefix_full_len + max_sequence_length + suffix_len;
    std::vector<int32_t> input_ids_flat;
    std::vector<int32_t> attention_mask_flat;
    input_ids_flat.reserve(batch_size * total_seq_len);
    attention_mask_flat.reserve(batch_size * total_seq_len);
    for (const auto& each_prompt : prompt) {
      std::vector<int32_t> prompt_tokens;
      for (const auto& [part, _] : split_quotation(each_prompt)) {
        std::vector<int32_t> tokens;
        if (tokenizer_->encode(part, &tokens, /*add_special_tokens=*/false)) {
          prompt_tokens.insert(
              prompt_tokens.end(), tokens.begin(), tokens.end());
        }
      }
      if (static_cast<int64_t>(prompt_tokens.size()) > max_sequence_length) {
        LOG(WARNING) << "Input truncated from " << prompt_tokens.size()
                     << " to " << max_sequence_length << " tokens";
        prompt_tokens.resize(max_sequence_length);
      }
      const int64_t prompt_len = prompt_tokens.size();
      const int64_t pad_len = max_sequence_length - prompt_len;
      input_ids_flat.insert(
          input_ids_flat.end(), prefix_tokens.begin(), prefix_tokens.end());
      input_ids_flat.insert(
          input_ids_flat.end(), prompt_tokens.begin(), prompt_tokens.end());
      input_ids_flat.insert(input_ids_flat.end(), pad_len, pad_token_id);
      input_ids_flat.insert(
          input_ids_flat.end(), suffix_tokens.begin(), suffix_tokens.end());
      attention_mask_flat.insert(attention_mask_flat.end(),
                                 prefix_full_len + prompt_len,
                                 /*value=*/1);
      attention_mask_flat.insert(attention_mask_flat.end(),
                                 pad_len,
                                 /*value=*/0);
      attention_mask_flat.insert(
          attention_mask_flat.end(), suffix_len, /*value=*/1);
    }

    const auto input_ids =
        torch::tensor(input_ids_flat, /*options=*/torch::kLong)
            .view({batch_size, total_seq_len});
    const auto attention_mask =
        torch::tensor(attention_mask_flat, /*options=*/torch::kBool)
            .view({batch_size, total_seq_len});
    const auto image_mask = input_ids.eq(text_encoder_args.image_token_id());
    CHECK_EQ(image_mask.sum().item<int64_t>(), batch_size * num_image_tokens)
        << "Image placeholders do not match the LongCat prompt image grid";
    const auto device = options_.device();
    const auto positions =
        build_mrope_positions(input_ids,
                              attention_mask,
                              image_grid_thw.expand({batch_size, -1}),
                              merge_size,
                              text_encoder_args)
            .view({3, batch_size, total_seq_len})
            .to(device);

    MMBatchData mm_batch({MMData(/*type=*/MMType::IMAGE, std::move(mm_items))});
    mm_batch.to(device);
    const auto encoded = text_encoder_->get_multimodal_embeddings(mm_batch);
    const auto embedding_key = get_embedding_key(/*type=*/MMType::IMAGE);
    const auto& image_embeddings =
        std::get<torch::Tensor>(encoded.at(embedding_key));
    CHECK_EQ(image_embeddings.size(/*dim=*/0), num_image_tokens)
        << "Image embedding count does not match the LongCat prompt image grid";

    const auto tokens = input_ids.to(device);
    const auto padding_masks =
        attention_mask.to(device, /*dtype=*/torch::kFloat32);
    const auto image_masks = image_mask.to(device);
    std::vector<torch::Tensor> prompt_states;
    prompt_states.reserve(batch_size);
    for (int64_t b = 0; b < batch_size; ++b) {
      const auto prompt_ids = tokens[b];
      mm_batch.replace(
          {{embedding_key, image_embeddings}, {"image|mask", image_masks[b]}});
      auto input_params = build_longcat_prefill_params(prompt_ids);
      input_params.graph.attn_mask = padding_masks[b];
      input_params.embedding.input_embedding =
          text_encoder_->get_input_embeddings(prompt_ids, mm_batch).first;
      std::vector<KVCache> kv_caches(text_encoder_args.n_layers());
      const auto output =
          text_encoder_->forward(prompt_ids,
                                 positions.select(/*dim=*/1, b).contiguous(),
                                 kv_caches,
                                 input_params);
      prompt_states.push_back(output.hidden_states.slice(
          /*dim=*/0, prefix_len, total_seq_len - suffix_len));
    }

    return (batch_size == 1 ? prompt_states.front().unsqueeze(/*dim=*/0)
                            : torch::stack(prompt_states))
        .to(options_);
  }

  torch::Tensor encode_vae_image(const torch::Tensor& image, int64_t seed) {
    torch::Tensor latents = vae_->encode(image, seed);
    latents = (latents - vae_shift_factor_) * vae_scaling_factor_;
    return latents;
  }

  // Prepare latents and image latents for LongCat-Image-Edit.
  std::tuple<torch::Tensor,  // noise latents (packed)
             torch::Tensor,  // image latents (packed)
             torch::Tensor,  // latents_ids
             torch::Tensor>  // image_latents_ids
  prepare_latents_with_image(
      const torch::Tensor& image,
      int64_t batch_size,
      int64_t num_channels_latents,
      int64_t height,
      int64_t width,
      int64_t seed,
      int64_t prompt_length,
      std::optional<torch::Tensor> latents_opt = std::nullopt) {
    int64_t adjusted_height = 2 * (height / (vae_scale_factor_ * 2));
    int64_t adjusted_width = 2 * (width / (vae_scale_factor_ * 2));

    torch::Tensor image_latents;
    if (image.size(1) != num_channels_latents) {
      image_latents = encode_vae_image(image, seed);
    } else {
      image_latents = image;
    }

    if (batch_size > image_latents.size(0) &&
        batch_size % image_latents.size(0) == 0) {
      int64_t additional_image_per_prompt = batch_size / image_latents.size(0);
      image_latents =
          image_latents.repeat({additional_image_per_prompt, 1, 1, 1});
    } else if (batch_size > image_latents.size(0) &&
               batch_size % image_latents.size(0) != 0) {
      LOG(FATAL) << "Cannot duplicate `image` of batch size "
                 << image_latents.size(0) << " to " << batch_size
                 << " text prompts.";
    } else {
      image_latents = torch::cat({image_latents}, 0);
    }

    image_latents = pack_latents(image_latents,
                                 batch_size,
                                 num_channels_latents,
                                 adjusted_height,
                                 adjusted_width);

    torch::Tensor latents;
    if (latents_opt.has_value()) {
      latents = latents_opt.value().to(options_);
    } else {
      std::vector<int64_t> shape = {
          batch_size, num_channels_latents, adjusted_height, adjusted_width};
      torch::TensorOptions latents_options = options_.dtype(torch::kFloat32);
      torch::Tensor latents_tensor =
          xllm::dit::randn_tensor(shape, seed, latents_options).to(options_);
      latents = pack_latents(latents_tensor,
                             batch_size,
                             num_channels_latents,
                             adjusted_height,
                             adjusted_width);
    }

    // Position IDs: start at (prompt_length, prompt_length) for both
    // modalities, following diffusers LongCat-Image-Edit.
    int64_t start = prompt_length;
    torch::Tensor latents_ids = prepare_image_pos_ids(
        /*modality_id=*/1,
        /*start_row=*/start,
        /*start_col=*/start,
        /*height=*/adjusted_height / 2,
        /*width=*/adjusted_width / 2);
    torch::Tensor image_latents_ids = prepare_image_pos_ids(
        /*modality_id=*/2,
        /*start_row=*/start,
        /*start_col=*/start,
        /*height=*/adjusted_height / 2,
        /*width=*/adjusted_width / 2);

    return {latents, image_latents, latents_ids, image_latents_ids};
  }

  torch::Tensor forward_(const DiTModelParams& input) {
    torch::NoGradGuard no_grad;

    const auto image = input.media_sources.first_tensor();
    CHECK(image.has_value()) << "LongCat-Image-Edit requires an input image.";
    const auto& input_image = *image;
    const auto& params = input.generation_params;
    auto prompt_embeds = input.tensor_sources.get(/*key=*/"prompt_embed");
    const bool do_classifier_free_guidance = params.guidance_scale > 1.0f;
    auto negative_prompt_embeds =
        input.tensor_sources.get(/*key=*/"negative_prompt_embed");
    const bool encode_positive = !prompt_embeds.has_value();
    const bool encode_negative =
        do_classifier_free_guidance && !negative_prompt_embeds.has_value();
    const bool encode_text = encode_positive || encode_negative;
    const int64_t num_images_per_prompt = params.num_images_per_prompt;
    if (encode_text) {
      CHECK_GT(num_images_per_prompt, 0);
      CHECK_GE(params.max_sequence_length, 0);
    }
    std::vector<std::string> prompts;
    if (encode_positive) {
      prompts = input.prompts;
      if (prompts.empty()) {
        prompts.emplace_back();
      }
    } else {
      CHECK_EQ(prompt_embeds->dim(), 3);
      CHECK_GT(prompt_embeds->size(/*dim=*/0), 0);
    }
    const int64_t negative_offset = prompts.size() * num_images_per_prompt;
    const int64_t batch_size =
        prompt_embeds ? prompt_embeds->size(/*dim=*/0) : negative_offset;
    if (do_classifier_free_guidance) {
      if (negative_prompt_embeds) {
        CHECK_EQ(negative_prompt_embeds->dim(), 3);
        CHECK_EQ(negative_prompt_embeds->size(/*dim=*/0), batch_size);
      } else if (!input.negative_prompts.empty()) {
        CHECK_EQ(static_cast<int64_t>(input.negative_prompts.size()) *
                     num_images_per_prompt,
                 batch_size);
      }
    }
    const auto latents = input.tensor_sources.get(/*key=*/"latent");

    const int64_t in_height = input_image.size(/*dim=*/-2);
    const int64_t in_width = input_image.size(/*dim=*/-1);
    CHECK(in_height > 0 && in_width > 0);
    const float ratio =
        static_cast<float>(in_width) / static_cast<float>(in_height);
    const auto [calculated_width, calculated_height] =
        calculate_dimensions_edit(1024 * 1024, ratio);

    if (encode_text) {
      if (encode_negative) {
        if (input.negative_prompts.empty()) {
          prompts.emplace_back();
        } else {
          prompts.insert(prompts.end(),
                         input.negative_prompts.begin(),
                         input.negative_prompts.end());
        }
      }

      auto prompt_image =
          (input_image.dim() == 4 ? input_image[0] : input_image)
              .to(/*dtype=*/torch::kFloat32);
      if (prompt_image.max().item<float>() <= 1.1f) {
        prompt_image = prompt_image * 255.0f;
      }
      prompt_image = transforms::resize(prompt_image,
                                        {calculated_height, calculated_width},
                                        /*resample=*/3,
                                        /*antialias=*/true);
      prompt_image =
          transforms::resize(prompt_image,
                             {calculated_height / 2, calculated_width / 2},
                             /*resample=*/3,
                             /*antialias=*/true);
      auto embeddings =
          encode_prompt_qwen(prompts, prompt_image, params.max_sequence_length);
      if (num_images_per_prompt != 1) {
        embeddings = torch::repeat_interleave(
            embeddings, /*repeats=*/num_images_per_prompt, /*dim=*/0);
      }
      if (encode_positive) {
        prompt_embeds = embeddings.narrow(/*dim=*/0, /*start=*/0, batch_size);
      }
      if (encode_negative) {
        negative_prompt_embeds =
            embeddings.slice(/*dim=*/0, /*start=*/negative_offset);
        if (input.negative_prompts.empty() &&
            negative_prompt_embeds->size(/*dim=*/0) != batch_size) {
          negative_prompt_embeds =
              negative_prompt_embeds
                  ->narrow(/*dim=*/0, /*start=*/0, /*length=*/1)
                  .expand({batch_size, -1, -1});
        }
      }
    }
    const auto& encoded_prompt_embeds = *prompt_embeds;
    const auto text_ids =
        prepare_text_ids(encoded_prompt_embeds.size(/*dim=*/1));
    const auto processed_image = vae_image_processor_->preprocess(
        input_image, calculated_height, calculated_width);

    // Prepare latents (noise) and image latents.
    int64_t num_channels_latents = 16;  // LongCat-Image uses 16 channels
    auto [prepared_latents, image_latents, latents_ids, image_latents_ids] =
        prepare_latents_with_image(processed_image,
                                   batch_size,
                                   num_channels_latents,
                                   calculated_height,
                                   calculated_width,
                                   params.seed,
                                   encoded_prompt_embeds.size(1),
                                   latents);

    // Prepare timesteps: sigmas = linspace(1.0, 1.0 / n, n)
    const int64_t num_inference_steps = params.num_inference_steps;
    std::vector<float> sigmas;
    double start = 1.0;
    double end = 1.0 / static_cast<double>(num_inference_steps);
    for (int64_t i = 0; i < num_inference_steps; ++i) {
      double v = start + (end - start) * static_cast<double>(i) /
                             (num_inference_steps - 1);
      sigmas.push_back(static_cast<float>(v));
    }

    int64_t image_seq_len = prepared_latents.size(1);
    float mu = calculate_longcat_shift(image_seq_len,
                                       scheduler_->base_image_seq_len(),
                                       scheduler_->max_image_seq_len(),
                                       scheduler_->base_shift(),
                                       scheduler_->max_shift());

    auto [timesteps, _] = retrieve_longcat_timesteps(
        scheduler_, num_inference_steps, options_.device(), sigmas, mu);

    scheduler_->set_begin_index(0);
    torch::Tensor timestep =
        torch::empty({prepared_latents.size(0)}, prepared_latents.options());

    // Build combined image position IDs (latents + image_latents).
    torch::Tensor all_image_ids =
        torch::cat({latents_ids, image_latents_ids}, 0);

    auto [rot_emb1, rot_emb2] =
        pos_embed_->forward_cache(text_ids,
                                  all_image_ids,
                                  calculated_height / (vae_scale_factor_ * 2),
                                  calculated_width / (vae_scale_factor_ * 2));
    torch::Tensor image_rotary_emb = torch::stack({rot_emb1, rot_emb2}, 0);

    torch::Tensor negative_image_rotary_emb;
    if (do_classifier_free_guidance) {
      if (negative_prompt_embeds->size(/*dim=*/1) ==
          encoded_prompt_embeds.size(/*dim=*/1)) {
        negative_image_rotary_emb = image_rotary_emb;
      } else {
        const auto negative_text_ids =
            prepare_text_ids(negative_prompt_embeds->size(/*dim=*/1));
        auto [neg_rot1, neg_rot2] = pos_embed_->forward_cache(
            negative_text_ids,
            all_image_ids,
            calculated_height / (vae_scale_factor_ * 2),
            calculated_width / (vae_scale_factor_ * 2));
        negative_image_rotary_emb =
            torch::stack({neg_rot1, neg_rot2}, /*dim=*/0);
      }
    }

    for (int64_t i = 0; i < timesteps.numel(); ++i) {
      torch::Tensor t = timesteps[i].unsqueeze(0);
      timestep.fill_(t.item<float>());
      timestep = timestep.to(prepared_latents.dtype());
      timestep.div_(kLongCatTimestepScale);

      // Concatenate noise latents and encoded image latents along sequence
      // dimension, matching diffusers.
      torch::Tensor latent_model_input =
          torch::cat({prepared_latents, image_latents}, 1);

      // Match diffusers LongCatImageEditPipeline behavior:
      // only the first `image_seq_len` tokens (corresponding to noisy latents)
      // are used for the scheduler step; the image latents part is ignored.
      torch::Tensor noise_pred_text_full =
          transformer_->forward(latent_model_input,
                                encoded_prompt_embeds,
                                timestep,
                                image_rotary_emb);
      torch::Tensor noise_pred_text = noise_pred_text_full.narrow(
          /*dim=*/1, /*start=*/0, image_seq_len);

      torch::Tensor noise_pred = noise_pred_text;

      if (do_classifier_free_guidance) {
        torch::Tensor negative_noise_pred_full = transformer_->forward(
            latent_model_input,
            *negative_prompt_embeds,
            timestep,
            negative_image_rotary_emb,
            i + 10000);  // step_idx for cache separation (future use)
        torch::Tensor negative_noise_pred = negative_noise_pred_full.narrow(
            /*dim=*/1, /*start=*/0, image_seq_len);

        noise_pred =
            negative_noise_pred +
            params.guidance_scale * (noise_pred_text - negative_noise_pred);

        if (params.enable_cfg_renorm) {
          torch::Tensor cond_norm = torch::norm(noise_pred_text, 2, -1, true);
          torch::Tensor noise_norm = torch::norm(noise_pred, 2, -1, true);
          torch::Tensor scale = (cond_norm / (noise_norm + 1e-8f))
                                    .clamp_min(params.cfg_renorm_min)
                                    .clamp_max(1.0f);
          noise_pred = noise_pred * scale;
        }
      }

      auto prev_latents = scheduler_->step(noise_pred, t, prepared_latents);
      prepared_latents = prev_latents.detach();

      if (latents.has_value() &&
          prepared_latents.dtype() != latents.value().dtype()) {
        prepared_latents = prepared_latents.to(latents.value().dtype());
      }
    }

    // Decode latents to images.
    torch::Tensor image_out;
    torch::Tensor unpacked_latents = unpack_latents(prepared_latents,
                                                    calculated_height,
                                                    calculated_width,
                                                    vae_scale_factor_);
    unpacked_latents =
        (unpacked_latents / vae_scaling_factor_) + vae_shift_factor_;
    unpacked_latents = unpacked_latents.to(options_.dtype());

    try {
      image_out = vae_->decode(unpacked_latents);
    } catch (const std::exception& e) {
      LOG(ERROR) << "[LongCatImageEdit] VAE decode failed: " << e.what();
      return torch::zeros({1, 3, calculated_height, calculated_width},
                          options_);
    } catch (...) {
      LOG(ERROR) << "[LongCatImageEdit] VAE decode failed with unknown "
                    "exception";
      return torch::zeros({1, 3, calculated_height, calculated_width},
                          options_);
    }

    image_out = vae_image_processor_->postprocess(image_out);
    image_out = image_out.cpu().to(torch::kFloat32).contiguous();

    return image_out;
  }

 private:
  // Model context (saved for use in load_model)
  DiTModelContext context_;

  // Member variables
  torch::TensorOptions options_;
  int64_t vae_scale_factor_;
  float vae_shift_factor_;
  float vae_scaling_factor_;

  // ProcessGroup for VLM (single-device)
  std::unique_ptr<ProcessGroup> vlm_tp_group_;

  // Model components
  VAEImageProcessor vae_image_processor_{nullptr};
  Qwen2VLImageProcessor vl_image_processor_;
  VAE vae_{nullptr};
  LongCatImagePosEmbed pos_embed_{nullptr};
  LongCatImageTransformer2DModel transformer_{nullptr};
  FlowMatchEulerDiscreteScheduler scheduler_{nullptr};
  std::unique_ptr<Tokenizer> tokenizer_;
  Qwen2_5_VLForConditionalGeneration text_encoder_{nullptr};
  std::string prompt_template_encode_prefix_;
  std::string prompt_template_encode_suffix_;
};
TORCH_MODULE(LongCatImageEditPipeline);

// Register LongCat-Image-Edit as DiT model.
namespace {
const bool longcat_image_edit_dit_registered = []() {
  ModelRegistry::register_dit_model_factory(
      "LongCat-Image-Edit", [](const DiTModelContext& context) {
        LongCatImageEditPipeline model(context);
        model->eval();
        return std::make_unique<DiTModelImpl<LongCatImageEditPipeline>>(
            std::move(model), context.get_tensor_options());
      });
  return true;
}();
}  // namespace

}  // namespace xllm
