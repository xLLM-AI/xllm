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

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include "core/common/macros.h"
#include "core/framework/model/model_args.h"

namespace xllm {

// VAE architecture and codec-specific configuration.
class VaeArgs final {
 public:
  REFLECT_PROPERTIES(VaeArgs);

  PROPERTY(std::vector<std::string>, down_block_types) = {};
  PROPERTY(std::vector<std::string>, up_block_types) = {};
  PROPERTY(std::vector<int64_t>, block_out_channels) = {};
  PROPERTY(int64_t, layers_per_block) = 1;
  PROPERTY(int64_t, latent_channels) = -1;
  PROPERTY(int64_t, norm_num_groups) = -1;
  PROPERTY(int64_t, sample_size) = -1;
  PROPERTY(float, scale_factor) = 0.0f;
  PROPERTY(float, shift_factor) = 0.0f;
  PROPERTY(bool, mid_block_add_attention) = true;
  PROPERTY(bool, force_upcast) = true;
  PROPERTY(bool, use_quant_conv) = false;
  PROPERTY(bool, use_post_quant_conv) = false;
  PROPERTY(int64_t, vae_scale_factor_temporal) = 0;
  PROPERTY(int64_t, vae_scale_factor_spatial) = 0;
  PROPERTY(bool, vae_is_residual) = false;
  PROPERTY(float, batch_norm_eps) = 1e-4f;
  PROPERTY(float, batch_norm_momentum) = 0.1f;
  PROPERTY(std::vector<int64_t>, ae_patch_size) = {};
  PROPERTY(int64_t, decoder_num_blocks) = 0;
  PROPERTY(int64_t, base_dim) = 0;
  PROPERTY(int64_t, z_dim) = 0;
  PROPERTY(std::vector<int64_t>, dim_mult) = {};
  PROPERTY(std::vector<double>, attn_scales) = {};
  PROPERTY(std::vector<bool>, temperal_downsample) = {};
  PROPERTY(int64_t, num_res_blocks) = 0;
  PROPERTY(double, dropout) = 0.0;
  PROPERTY(std::vector<double>, latents_mean) = {};
  PROPERTY(std::vector<double>, latents_std) = {};
  PROPERTY(std::vector<int64_t>, spatial_downsample_factors) = {};
  PROPERTY(std::vector<int64_t>, temporal_downsample_factors) = {};
  PROPERTY(std::string, spatial_padding_mode) = "reflect";
  PROPERTY(int64_t, decoder_num_register_tokens) = 0;
  PROPERTY(int64_t, decoder_ffn_mult) = 0;
  PROPERTY(float, decoder_rope_theta) = 0.0f;
  PROPERTY(float, decoder_rope_dim_ratio) = 0.0f;
  PROPERTY(float, decoder_norm_eps) = 1e-5f;
  PROPERTY(int64_t, encoder_dim) = 0;
  PROPERTY(std::vector<int64_t>, encoder_rates) = {};
  PROPERTY(int64_t, decoder_dim) = 0;
  PROPERTY(std::vector<int64_t>, decoder_rates) = {};
  PROPERTY(std::vector<int64_t>, decoder_kernel_sizes) = {};
  PROPERTY(std::vector<int64_t>, resblock_kernel_sizes) = {};
  PROPERTY(int64_t, sampling_rate) = 32000;
  PROPERTY(int64_t, clip_length) = 0;
  PROPERTY(int64_t, token_drop) = 0;
};

// Diffusion transformer architecture and checkpoint-defined conditioning.
class DitArgs final {
 public:
  REFLECT_PROPERTIES(DitArgs);

  PROPERTY(int64_t, joint_attention_dim) = 0;
  PROPERTY(int64_t, pooled_projection_dim) = 0;
  PROPERTY(bool, guidance_embeds) = true;
  PROPERTY(std::vector<int64_t>, axes_dims_rope) = {};
  PROPERTY(int64_t, num_single_layers) = 0;
  PROPERTY(float, mlp_ratio) = 3.0f;
  PROPERTY(int, timestep_guidance_channels) = 256;
  PROPERTY(int64_t, patch_size) = 1;
  PROPERTY(std::vector<int64_t>, wan_patch_size) = { 1, 2, 2 };
  PROPERTY(bool, cross_attn_norm) = true;
  PROPERTY(double, eps) = 1e-6;
  PROPERTY(int64_t, ffn_dim) = 13824;
  PROPERTY(int64_t, time_freq_dim) = 256;
  PROPERTY(int64_t, dit_in_channels) = 36;
  PROPERTY(int64_t, dit_out_channels) = 16;
  PROPERTY(std::string, qk_norm) = "rms_norm_across_heads";
  PROPERTY(int64_t, rope_max_seq_len) = 1024;
  PROPERTY(int64_t, text_embed_dim) = 4096;
  PROPERTY(int64_t, image_embed_dim) = -1;
  PROPERTY(int64_t, added_kv_proj_dim) = -1;
  PROPERTY(int64_t, pos_embed_seq_len) = -1;
  PROPERTY(int64_t, num_refiner_layers) = 0;
  PROPERTY(int64_t, audio_in_channels) = 0;
  PROPERTY(int64_t, time_embed_hidden_dim) = 0;
  PROPERTY(int64_t, time_embed_dim) = 0;
  PROPERTY(int64_t, rope_freq_dim) = 0;
  PROPERTY(float, qk_norm_eps) = 1e-5f;
  PROPERTY(float, final_norm_eps) = 1e-5f;
  PROPERTY(int64_t, latent_dim) = 0;
  PROPERTY(float, norm_eps) = 1e-5f;
  PROPERTY(bool, zero_cond_t) = false;
  PROPERTY(bool, use_additional_t_cond) = false;
  PROPERTY(bool, use_layer3d_rope) = false;
  PROPERTY(int64_t, text_dim) = 4096;
};

// T5 encoder architecture and relative-position configuration.
class T5Args final {
 public:
  REFLECT_PROPERTIES(T5Args);

  PROPERTY(int64_t, d_model) = 0;
  PROPERTY(int64_t, num_layers) = 0;
  PROPERTY(int64_t, d_kv) = 0;
  PROPERTY(int64_t, d_ff) = 0;
  PROPERTY(std::string, act_fn) = "";
  PROPERTY(bool, is_gated_act) = true;
  PROPERTY(int64_t, relative_attention_num_buckets) = 0;
  PROPERTY(int64_t, relative_attention_max_distance) = 0;
};

// Diffusion scheduler configuration independent of device/runtime options.
class SchedulerArgs final {
 public:
  REFLECT_PROPERTIES(SchedulerArgs);

  PROPERTY(int64_t, num_train_timesteps) = 0;
  PROPERTY(int64_t, shift) = 0;
  PROPERTY(bool, use_dynamic_shifting) = false;
  PROPERTY(float, base_shift) = 0.0f;
  PROPERTY(float, max_shift) = 0.0f;
  PROPERTY(int64_t, base_image_seq_len) = 0;
  PROPERTY(int64_t, max_image_seq_len) = 0;
  PROPERTY(float, shift_terminal) = 0.0f;
  PROPERTY(float, beta_start) = 0.0001f;
  PROPERTY(float, beta_end) = 0.02f;
  PROPERTY(std::string, beta_schedule) = "linear";
  PROPERTY(std::vector<float>, trained_betas) = {};
  PROPERTY(int64_t, solver_order) = 2;
  PROPERTY(std::string, prediction_type) = "flow_prediction";
  PROPERTY(bool, thresholding) = false;
  PROPERTY(float, dynamic_thresholding_ratio) = 0.995f;
  PROPERTY(float, sample_max_value) = 1.0f;
  PROPERTY(bool, predict_x0) = true;
  PROPERTY(std::string, solver_type) = "bh2";
  PROPERTY(bool, lower_order_final) = true;
  PROPERTY(std::vector<int64_t>, disable_corrector) = {};
  PROPERTY(bool, use_karras_sigmas) = false;
  PROPERTY(bool, use_exponential_sigmas) = false;
  PROPERTY(bool, use_beta_sigmas) = false;
  PROPERTY(bool, use_flow_sigmas) = true;
  PROPERTY(float, flow_shift) = 3.0f;
  PROPERTY(std::string, timestep_spacing) = "linspace";
  PROPERTY(int64_t, steps_offset) = 0;
  PROPERTY(std::string, final_sigmas_type) = "zero";
  PROPERTY(bool, rescale_betas_zero_snr) = false;
  PROPERTY(std::string, time_shift_type) = "exponential";
};

// Component configuration owned by diffusion. Shared layers consume layer_args.
class DiTModelArgs final {
 public:
  REFLECT_PROPERTIES(DiTModelArgs);

  PROPERTY(ModelArgs, layer_args);
  FORWARD_PROPERTY(std::string, model_type, layer_args);
  FORWARD_PROPERTY(std::string, dtype, layer_args);
  FORWARD_PROPERTY(int64_t, hidden_size, layer_args);
  FORWARD_PROPERTY(int64_t, n_layers, layer_args);
  FORWARD_PROPERTY(int64_t, max_position_embeddings, layer_args);
  FORWARD_PROPERTY(float, layer_norm_eps, layer_args);
  FORWARD_PROPERTY(int64_t, in_channels, layer_args);
  FORWARD_PROPERTY(int64_t, out_channels, layer_args);
  FORWARD_PROPERTY(int64_t, vocab_size, layer_args);
  FORWARD_PROPERTY(int64_t, head_dim, layer_args);
  FORWARD_PROPERTY(int64_t, decoder_head_dim, layer_args);
  FORWARD_PROPERTY(int64_t, n_heads, layer_args);
  FORWARD_PROPERTY(int64_t, decoder_n_heads, layer_args);
  FORWARD_PROPERTY(int64_t, num_attention_heads, layer_args);
  FORWARD_PROPERTY(float, rope_theta, layer_args);
  FORWARD_PROPERTY(int32_t, eos_token_id, layer_args);
  FORWARD_PROPERTY(int32_t, pad_token_id, layer_args);
  FORWARD_PROPERTY(bool, enable_mla, layer_args);
  FORWARD_PROPERTY(int32_t, vision_start_token_id, layer_args);
  FORWARD_PROPERTY(int32_t, image_token_id, layer_args);
  FORWARD_PROPERTY(std::string, mm_hidden_act, layer_args);
  FORWARD_PROPERTY(int64_t, mm_hidden_size, layer_args);
  FORWARD_PROPERTY(int64_t, mm_image_size, layer_args);
  FORWARD_PROPERTY(int64_t, mm_intermediate_size, layer_args);
  FORWARD_PROPERTY(float, mm_layer_norm_eps, layer_args);
  FORWARD_PROPERTY(int64_t, mm_num_attention_heads, layer_args);
  FORWARD_PROPERTY(int64_t, mm_num_hidden_layers, layer_args);
  FORWARD_PROPERTY(int64_t, mm_patch_size, layer_args);
  FORWARD_PROPERTY(int64_t, mm_projection_dim, layer_args);
  FORWARD_PROPERTY(int64_t, mm_spatial_merge_size, layer_args);
  FORWARD_PROPERTY(int64_t, mm_head_dim, layer_args);
  FORWARD_PROPERTY(bool, mm_image_do_center_crop, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_crop_height_size, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_crop_width_size, layer_args);
  FORWARD_PROPERTY(bool, mm_image_do_resize, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_resize_shortest_edge, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_resample, layer_args);
  FORWARD_PROPERTY(bool, mm_image_do_rescale, layer_args);
  FORWARD_PROPERTY(double, mm_image_rescale_factor, layer_args);
  FORWARD_PROPERTY(bool, mm_image_do_normalize, layer_args);
  FORWARD_PROPERTY(std::vector<double>, mm_image_normalize_mean, layer_args);
  FORWARD_PROPERTY(std::vector<double>, mm_image_normalize_std, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_min_pixels, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_max_pixels, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_patch_size, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_temporal_patch_size, layer_args);
  FORWARD_PROPERTY(int32_t, mm_image_merge_size, layer_args);

  PROPERTY(VaeArgs, vae_args);

  FORWARD_PROPERTY(std::vector<std::string>, down_block_types, vae_args);
  FORWARD_PROPERTY(std::vector<std::string>, up_block_types, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, block_out_channels, vae_args);
  FORWARD_PROPERTY(int64_t, layers_per_block, vae_args);
  FORWARD_PROPERTY(int64_t, latent_channels, vae_args);
  FORWARD_PROPERTY(int64_t, norm_num_groups, vae_args);
  FORWARD_PROPERTY(int64_t, sample_size, vae_args);
  FORWARD_PROPERTY(float, scale_factor, vae_args);
  FORWARD_PROPERTY(float, shift_factor, vae_args);
  FORWARD_PROPERTY(bool, mid_block_add_attention, vae_args);
  FORWARD_PROPERTY(bool, force_upcast, vae_args);
  FORWARD_PROPERTY(bool, use_quant_conv, vae_args);
  FORWARD_PROPERTY(bool, use_post_quant_conv, vae_args);
  FORWARD_PROPERTY(int64_t, vae_scale_factor_temporal, vae_args);
  FORWARD_PROPERTY(int64_t, vae_scale_factor_spatial, vae_args);
  FORWARD_PROPERTY(bool, vae_is_residual, vae_args);
  FORWARD_PROPERTY(float, batch_norm_eps, vae_args);
  FORWARD_PROPERTY(float, batch_norm_momentum, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, ae_patch_size, vae_args);
  FORWARD_PROPERTY(int64_t, decoder_num_blocks, vae_args);
  FORWARD_PROPERTY(int64_t, base_dim, vae_args);
  FORWARD_PROPERTY(int64_t, z_dim, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, dim_mult, vae_args);
  FORWARD_PROPERTY(std::vector<double>, attn_scales, vae_args);
  FORWARD_PROPERTY(std::vector<bool>, temperal_downsample, vae_args);
  FORWARD_PROPERTY(int64_t, num_res_blocks, vae_args);
  FORWARD_PROPERTY(double, dropout, vae_args);
  FORWARD_PROPERTY(std::vector<double>, latents_mean, vae_args);
  FORWARD_PROPERTY(std::vector<double>, latents_std, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, spatial_downsample_factors, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, temporal_downsample_factors, vae_args);
  FORWARD_PROPERTY(std::string, spatial_padding_mode, vae_args);
  FORWARD_PROPERTY(int64_t, decoder_num_register_tokens, vae_args);
  FORWARD_PROPERTY(int64_t, decoder_ffn_mult, vae_args);
  FORWARD_PROPERTY(float, decoder_rope_theta, vae_args);
  FORWARD_PROPERTY(float, decoder_rope_dim_ratio, vae_args);
  FORWARD_PROPERTY(float, decoder_norm_eps, vae_args);
  FORWARD_PROPERTY(int64_t, encoder_dim, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, encoder_rates, vae_args);
  FORWARD_PROPERTY(int64_t, decoder_dim, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, decoder_rates, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, decoder_kernel_sizes, vae_args);
  FORWARD_PROPERTY(std::vector<int64_t>, resblock_kernel_sizes, vae_args);
  FORWARD_PROPERTY(int64_t, sampling_rate, vae_args);
  FORWARD_PROPERTY(int64_t, clip_length, vae_args);
  FORWARD_PROPERTY(int64_t, token_drop, vae_args);

  PROPERTY(DitArgs, dit_args);

  FORWARD_PROPERTY(int64_t, joint_attention_dim, dit_args);
  FORWARD_PROPERTY(int64_t, pooled_projection_dim, dit_args);
  FORWARD_PROPERTY(bool, guidance_embeds, dit_args);
  FORWARD_PROPERTY(std::vector<int64_t>, axes_dims_rope, dit_args);
  FORWARD_PROPERTY(int64_t, num_single_layers, dit_args);
  FORWARD_PROPERTY(float, mlp_ratio, dit_args);
  FORWARD_PROPERTY(int, timestep_guidance_channels, dit_args);
  FORWARD_PROPERTY(int64_t, patch_size, dit_args);
  FORWARD_PROPERTY(std::vector<int64_t>, wan_patch_size, dit_args);
  FORWARD_PROPERTY(bool, cross_attn_norm, dit_args);
  FORWARD_PROPERTY(double, eps, dit_args);
  FORWARD_PROPERTY(int64_t, ffn_dim, dit_args);
  FORWARD_PROPERTY(int64_t, time_freq_dim, dit_args);
  FORWARD_PROPERTY(int64_t, dit_in_channels, dit_args);
  FORWARD_PROPERTY(int64_t, dit_out_channels, dit_args);
  FORWARD_PROPERTY(std::string, qk_norm, dit_args);
  FORWARD_PROPERTY(int64_t, rope_max_seq_len, dit_args);
  FORWARD_PROPERTY(int64_t, text_embed_dim, dit_args);
  FORWARD_PROPERTY(int64_t, image_embed_dim, dit_args);
  FORWARD_PROPERTY(int64_t, added_kv_proj_dim, dit_args);
  FORWARD_PROPERTY(int64_t, pos_embed_seq_len, dit_args);
  FORWARD_PROPERTY(int64_t, num_refiner_layers, dit_args);
  FORWARD_PROPERTY(int64_t, audio_in_channels, dit_args);
  FORWARD_PROPERTY(int64_t, time_embed_hidden_dim, dit_args);
  FORWARD_PROPERTY(int64_t, time_embed_dim, dit_args);
  FORWARD_PROPERTY(int64_t, rope_freq_dim, dit_args);
  FORWARD_PROPERTY(float, qk_norm_eps, dit_args);
  FORWARD_PROPERTY(float, final_norm_eps, dit_args);
  FORWARD_PROPERTY(int64_t, latent_dim, dit_args);
  FORWARD_PROPERTY(float, norm_eps, dit_args);
  FORWARD_PROPERTY(bool, zero_cond_t, dit_args);
  FORWARD_PROPERTY(bool, use_additional_t_cond, dit_args);
  FORWARD_PROPERTY(bool, use_layer3d_rope, dit_args);
  FORWARD_PROPERTY(int64_t, text_dim, dit_args);

  PROPERTY(T5Args, t5_args);

  FORWARD_PROPERTY(int64_t, d_model, t5_args);
  FORWARD_PROPERTY(int64_t, num_layers, t5_args);
  FORWARD_PROPERTY(int64_t, d_kv, t5_args);
  FORWARD_PROPERTY(int64_t, d_ff, t5_args);
  FORWARD_PROPERTY(std::string, act_fn, t5_args);
  FORWARD_PROPERTY(bool, is_gated_act, t5_args);
  FORWARD_PROPERTY(int64_t, relative_attention_num_buckets, t5_args);
  FORWARD_PROPERTY(int64_t, relative_attention_max_distance, t5_args);

  PROPERTY(SchedulerArgs, scheduler_args);

  FORWARD_PROPERTY(int64_t, num_train_timesteps, scheduler_args);
  FORWARD_PROPERTY(int64_t, shift, scheduler_args);
  FORWARD_PROPERTY(bool, use_dynamic_shifting, scheduler_args);
  FORWARD_PROPERTY(float, base_shift, scheduler_args);
  FORWARD_PROPERTY(float, max_shift, scheduler_args);
  FORWARD_PROPERTY(int64_t, base_image_seq_len, scheduler_args);
  FORWARD_PROPERTY(int64_t, max_image_seq_len, scheduler_args);
  FORWARD_PROPERTY(float, shift_terminal, scheduler_args);
  FORWARD_PROPERTY(float, beta_start, scheduler_args);
  FORWARD_PROPERTY(float, beta_end, scheduler_args);
  FORWARD_PROPERTY(std::string, beta_schedule, scheduler_args);
  FORWARD_PROPERTY(std::vector<float>, trained_betas, scheduler_args);
  FORWARD_PROPERTY(int64_t, solver_order, scheduler_args);
  FORWARD_PROPERTY(std::string, prediction_type, scheduler_args);
  FORWARD_PROPERTY(bool, thresholding, scheduler_args);
  FORWARD_PROPERTY(float, dynamic_thresholding_ratio, scheduler_args);
  FORWARD_PROPERTY(float, sample_max_value, scheduler_args);
  FORWARD_PROPERTY(bool, predict_x0, scheduler_args);
  FORWARD_PROPERTY(std::string, solver_type, scheduler_args);
  FORWARD_PROPERTY(bool, lower_order_final, scheduler_args);
  FORWARD_PROPERTY(std::vector<int64_t>, disable_corrector, scheduler_args);
  FORWARD_PROPERTY(bool, use_karras_sigmas, scheduler_args);
  FORWARD_PROPERTY(bool, use_exponential_sigmas, scheduler_args);
  FORWARD_PROPERTY(bool, use_beta_sigmas, scheduler_args);
  FORWARD_PROPERTY(bool, use_flow_sigmas, scheduler_args);
  FORWARD_PROPERTY(float, flow_shift, scheduler_args);
  FORWARD_PROPERTY(std::string, timestep_spacing, scheduler_args);
  FORWARD_PROPERTY(int64_t, steps_offset, scheduler_args);
  FORWARD_PROPERTY(std::string, final_sigmas_type, scheduler_args);
  FORWARD_PROPERTY(bool, rescale_betas_zero_snr, scheduler_args);
  FORWARD_PROPERTY(std::string, time_shift_type, scheduler_args);
};

inline std::ostream& operator<<(std::ostream& os, const DiTModelArgs& args) {
  os << args.layer_args();
  os << ", in_channels: " << args.in_channels();
  os << ", out_channels: " << args.out_channels();
  os << ", down_block_types: [";
  for (const auto& type : args.down_block_types()) {
    os << type << ", ";
  }
  os << "]";
  os << ", up_block_types: [";
  for (const auto& type : args.up_block_types()) {
    os << type << ", ";
  }
  os << "]";
  os << ", block_out_channels: [";
  for (const auto& channel : args.block_out_channels()) {
    os << channel << ", ";
  }
  os << "]";
  os << ", layers_per_block: " << args.layers_per_block();
  os << ", latent_channels: " << args.latent_channels();
  os << ", norm_num_groups: " << args.norm_num_groups();
  os << ", sample_size: " << args.sample_size();
  os << ", scale_factor: " << args.scale_factor();
  os << ", shift_factor: " << args.shift_factor();
  os << ", mid_block_add_attention: " << args.mid_block_add_attention();
  os << ", force_upcast: " << args.force_upcast();
  os << ", use_quant_conv: " << args.use_quant_conv();
  os << ", use_post_quant_conv: " << args.use_post_quant_conv();
  os << ", joint_attention_dim: " << args.joint_attention_dim();
  os << ", pooled_projection_dim: " << args.pooled_projection_dim();
  os << ", guidance_embeds: " << args.guidance_embeds();
  os << ", axes_dims_rope: [";
  for (const auto& dim : args.axes_dims_rope()) {
    os << dim << ", ";
  }
  os << "]";
  os << ", num_single_layers: " << args.num_single_layers();
  os << ", d_model: " << args.d_model();
  os << ", num_layers: " << args.num_layers();
  os << ", d_kv: " << args.d_kv();
  os << ", d_ff: " << args.d_ff();
  os << ", act_fn: " << args.act_fn();
  os << ", is_gated_act: " << args.is_gated_act();
  os << ", relative_attention_num_buckets: "
     << args.relative_attention_num_buckets();
  os << ", relative_attention_max_distance: "
     << args.relative_attention_max_distance();
  os << ", num_train_timesteps: " << args.num_train_timesteps();
  os << ", shift: " << args.shift();
  os << ", use_dynamic_shifting: " << args.use_dynamic_shifting();
  os << ", base_shift: " << args.base_shift();
  os << ", max_shift: " << args.max_shift();
  os << ", base_image_seq_len: " << args.base_image_seq_len();
  os << ", max_image_seq_len: " << args.max_image_seq_len();
  return os;
}

}  // namespace xllm
