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

#include <absl/strings/ascii.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/common/flash_comm1_context.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/model/seq_lens.h"
#include "core/framework/state_dict/utils.h"
#include "core/layers/common/dsa_metadata.h"
#include "core/layers/common/dsa_metadata_builder.h"
#include "core/layers/common/rms_norm.h"
#include "core/layers/common/word_embedding.h"
#include "core/layers/deepseek_v4_decoder_layer.h"
#include "core/layers/npu_torch/deepseek_sparse_attention.h"
#include "core/util/linalg.h"
#include "core/util/tensor_helper.h"
#include "core/util/utils.h"
#include "layers/npu/deepseek_v4_rotary_embedding.h"
#include "layers/npu_torch/deepseek_v4_cp_context.h"
#include "models/llm_model_base.h"

namespace xllm {

struct DeepseekV4GraphMetadataState : ModelGraphMetadataState {
  torch::Tensor host_buffer_;
  torch::Tensor device_buffer_;
  torch::Tensor start_pos_;
};

inline void deepseek_v4_pack_dsa_metadata_to_device(
    layer::DSAMetadata& dsa,
    const torch::Device& runtime_device,
    DeepseekV4GraphMetadataState* graph = nullptr) {
  struct PackedTensor {
    torch::Tensor source_;
    std::vector<torch::Tensor*> targets_;
    int64_t offset_;
  };
  std::vector<PackedTensor> tensors;
  int64_t bytes = 0;
  auto add = [&](torch::Tensor& tensor) {
    if (!tensor.defined() || tensor.device() == runtime_device) {
      return;
    }
    if (runtime_device.type() != c10::DeviceType::PrivateUse1 ||
        !tensor.device().is_cpu() || tensor.numel() == 0) {
      tensor = tensor.to(runtime_device);
      return;
    }
    if (tensor.is_contiguous()) {
      const auto* data = tensor.data_ptr();
      const auto dtype = tensor.scalar_type();
      const auto sizes = tensor.sizes();
      for (auto& item : tensors) {
        if (item.source_.data_ptr() == data &&
            item.source_.scalar_type() == dtype &&
            item.source_.sizes() == sizes) {
          item.targets_.push_back(&tensor);
          return;
        }
      }
    }
    constexpr int64_t kAlignment = 64;
    bytes = util::align_up(bytes, kAlignment);
    tensors.push_back({tensor.contiguous(), {&tensor}, bytes});
    bytes += tensor.nbytes();
  };

  add(dsa.seq_lens);
  add(dsa.q_seq_lens);
  add(dsa.actual_seq_lengths_query);
  add(dsa.actual_seq_lengths_kv);
  add(dsa.kv_cu_seq_lens);
  add(dsa.input_positions);
  add(dsa.c4_pad_positions);
  add(dsa.c128_pad_positions);
  for (auto* layers : {&dsa.block_tables, &dsa.slot_mappings}) {
    for (auto& layer : *layers) {
      for (auto& tensor : layer) {
        add(tensor);
      }
    }
  }
  add(dsa.hadamard);
  if (bytes == 0) {
    return;
  }

  torch::Tensor host;
  if (graph && graph->device_buffer_.defined()) {
    CHECK_EQ(graph->device_buffer_.device(), runtime_device);
    CHECK_GE(graph->device_buffer_.numel(), bytes)
        << "DeepSeek V4 graph metadata exceeds capture capacity";
    host = graph->host_buffer_.slice(/*dim=*/0, /*start=*/0, bytes);
  } else {
    host = torch::empty({bytes},
                        detail::pinned_cpu_options(/*dtype=*/torch::kUInt8));
    if (graph) {
      graph->host_buffer_ = host;
      graph->device_buffer_ = torch::empty({bytes},
                                           torch::TensorOptions()
                                               .dtype(/*dtype=*/torch::kUInt8)
                                               .device(runtime_device));
    }
  }
  auto* dst = host.data_ptr<uint8_t>();
  for (const auto& item : tensors) {
    std::memcpy(
        dst + item.offset_, item.source_.data_ptr(), item.source_.nbytes());
  }

  auto& buffer = dsa.packed_metadata_buffer;
  if (graph) {
    buffer = graph->device_buffer_.slice(/*dim=*/0, /*start=*/0, bytes);
    buffer.copy_(host, /*non_blocking=*/true);
  } else {
    buffer = host.to(runtime_device);
  }
  const auto* data = buffer.data_ptr<uint8_t>();
  for (const auto& item : tensors) {
    auto view = get_tensor_from_blob(item.source_.sizes().vec(),
                                     item.source_.scalar_type(),
                                     data + item.offset_,
                                     runtime_device);
    for (auto* target : item.targets_) {
      *target = view;
    }
  }
}

inline void build_dsa_rope_metadata(
    const layer::DeepseekV4RotaryEmbedding& rotary_embedding,
    layer::DSAMetadata& dsa) {
  struct RopeGroup {
    const char* name_;
    const torch::Tensor& positions_;
    torch::Tensor& cos_;
    torch::Tensor& sin_;
  };
  const RopeGroup groups[] = {
      {"default", dsa.input_positions, dsa.cos, dsa.sin},
      {"c4", dsa.c4_pad_positions, dsa.c4_cos, dsa.c4_sin},
      {"c128", dsa.c128_pad_positions, dsa.c128_cos, dsa.c128_sin},
  };

  std::unordered_map<std::string, torch::Tensor> positions_map;
  for (const auto& [name, positions, cos, sin] : groups) {
    if (positions.defined() && positions.numel() > 0) {
      positions_map.emplace(name,
                            positions.scalar_type() == torch::kInt64
                                ? positions
                                : positions.to(/*dtype=*/torch::kInt64));
    }
  }

  const auto group_cos_sin = rotary_embedding.build(positions_map);
  for (const auto& [name, positions, cos, sin] : groups) {
    const auto it = group_cos_sin.find(name);
    if (it == group_cos_sin.end()) {
      cos = torch::Tensor();
      sin = torch::Tensor();
    } else {
      cos = it->second.first;
      sin = it->second.second;
    }
  }
}

inline void normalize_graph_metadata_input_params(ModelParams& params) {
  const int64_t actual_metadata_rows =
      std::max<int64_t>(params.meta.actual_num_sequences, 0);
  int64_t padded_metadata_rows = actual_metadata_rows;
  if (params.enable_graph) {
    padded_metadata_rows =
        std::max<int64_t>(padded_metadata_rows, params.meta.num_sequences);
  }
  if (padded_metadata_rows <= 0) {
    padded_metadata_rows = 1;
  }

  auto& q_cu_seq_lens = params.attention.host.q_cu_seq_lens;
  const auto q_end = q_cu_seq_lens[std::min<size_t>(actual_metadata_rows,
                                                    q_cu_seq_lens.size() - 1)];
  q_cu_seq_lens.resize(padded_metadata_rows + 1, q_end);
  std::fill(q_cu_seq_lens.begin() + actual_metadata_rows + 1,
            q_cu_seq_lens.end(),
            q_end);
  auto& kv_seq_lens = params.attention.host.kv_seq_lens;
  kv_seq_lens.resize(padded_metadata_rows);
  std::fill(kv_seq_lens.begin() + actual_metadata_rows,
            kv_seq_lens.end(),
            /*value=*/0);
  params.meta.num_sequences = static_cast<int32_t>(padded_metadata_rows);
  params.meta.actual_num_sequences = static_cast<int32_t>(actual_metadata_rows);
}

class DeepseekV4MetadataBuilder final {
 public:
  explicit DeepseekV4MetadataBuilder(const ModelContext& context)
      : device_(context.get_tensor_options().device()) {
    constexpr int32_t kBlockSize = 128;
    CHECK_EQ(KVCacheConfig::get_instance().block_size(), kBlockSize)
        << "DeepSeek V4 currently only supports block_size=128.";
    const auto& args = context.get_model_args();
    const auto& parallel = context.get_parallel_args();
    const auto tp_size = parallel.tp_group_->world_size();
    CHECK_EQ(args.n_heads() % tp_size, 0)
        << "n_heads must be divisible by attention TP size";
    CHECK_EQ(args.o_groups() % tp_size, 0)
        << "o_groups must be divisible by attention TP size";
    CHECK_EQ(args.index_n_heads() % tp_size, 0)
        << "index_n_heads must be divisible by attention TP size";
    local_heads_ = args.n_heads() / tp_size;
    cp_group_ = parallel.cp_size() > 1 ? parallel.cp_group_ : nullptr;
    is_mtp_ = context.is_draft_engine();
    if (is_mtp_) {
      CHECK_GT(args.n_layers(), 0);
    }
    min_kv_len_ =
        is_mtp_
            ? 1
            : std::max<int64_t>({args.index_topk(), args.sliding_window(), 1});
    CHECK_GE(args.compress_ratios().size(),
             static_cast<size_t>(args.n_layers()));
    layer::DSAMetadataBuilder::build_cache_info(
        std::span(args.compress_ratios()).first(args.n_layers()),
        context.cache_tables(),
        kBlockSize,
        caches_info_,
        group_infos_);
    const auto& options = context.get_tensor_options();
    const int64_t rope_head_dim = args.rope_head_dim();
    const int64_t max_pos = args.max_position_embeddings();
    if (rope_head_dim > 0 && max_pos > 0) {
      const int64_t original_max_pos =
          args.rope_scaling_original_max_position_embeddings() > 0
              ? args.rope_scaling_original_max_position_embeddings()
              : max_pos;
      // DeepSeek V4 DSA rotary only uses YaRN to derive inv_freq.  Keep the
      // generic cache builder's extrapolation/mscale inputs at unit values.
      rotary_ = std::make_shared<layer::DeepseekV4RotaryEmbedding>(
          /*rotary_dim=*/rope_head_dim,
          /*max_position_embeddings=*/max_pos,
          /*interleaved=*/true,
          /*rope_theta=*/args.rope_theta(),
          /*compress_rope_theta=*/args.compress_rope_theta(),
          /*scaling_factor=*/args.factor(),
          /*extrapolation_factor=*/1.0f,
          /*beta_fast=*/args.beta_fast(),
          /*beta_slow=*/args.beta_slow(),
          /*attn_factor=*/args.rope_scaling_attn_factor(),
          /*mscale=*/1.0f,
          /*mscale_all_dim=*/1.0f,
          /*original_max_position_embeddings=*/original_max_pos,
          options);
    }

    if (args.index_head_dim() > 0) {
      const auto padded_head_dim = static_cast<int64_t>(
          std::bit_ceil(static_cast<uint64_t>(args.index_head_dim())));
      hadamard_ = util::create_hadamard_matrix(padded_head_dim,
                                               options.dtype().toScalarType(),
                                               options.device(),
                                               /*normalize=*/false);
    }
  }

  std::pair<bool, bool> prepare_inputs(torch::Tensor& tokens,
                                       torch::Tensor& positions,
                                       const std::vector<KVCache>& kv_caches,
                                       ModelParams& params) const {
    CHECK_GE(kv_caches.size(), caches_info_.size());
#if defined(USE_NPU)
    const bool graph =
        ExecutionConfig::get_instance().enable_graph() && params.enable_graph;
#else
    constexpr bool graph = false;
#endif
    const bool empty = params.meta.num_sequences == 0 ||
                       (graph && params.meta.actual_num_sequences == 0) ||
                       !tokens.defined() || tokens.numel() == 0;
    if (graph) {
      CHECK(params.attn_metadata)
          << "DeepSeek V4 ACL graph requires prebuilt attention metadata";
      CHECK(params.attention.device.new_cache_slots.defined())
          << "DeepSeek V4 ACL graph requires persistent new_cache_slots";
      CHECK(params.attention.device.block_tables.defined())
          << "DeepSeek V4 ACL graph requires persistent block_tables";
      CHECK(tokens.defined() && tokens.device() == device_)
          << "DeepSeek V4 ACL graph requires tokens on the runtime device";
      CHECK(positions.defined() && positions.device() == device_)
          << "DeepSeek V4 ACL graph requires positions on the runtime device";
      normalize_graph_metadata_input_params(params);
    } else if (empty) {
      const auto options =
          torch::TensorOptions().dtype(/*dtype=*/torch::kInt32).device(device_);
      tokens = torch::tensor({is_mtp_ ? 0 : 1}, options);
      positions = torch::tensor(/*data=*/{0}, options);
      if (!is_mtp_) {
        params.attn_metadata.reset();
      }
      fill_empty_rank(
          params, is_mtp_ || kv_caches.empty() ? nullptr : &kv_caches.front());
    } else {
      if (tokens.device() != device_) {
        tokens = tokens.to(device_);
      }
      if (positions.defined() && positions.device() != device_) {
        positions = positions.to(device_);
      }
    }
    if (params.attn_metadata) {
      CHECK(params.attn_metadata->dsa_metadata);
    }
    auto& counts = params.parallel.dp_global_token_nums;
    std::replace(
        counts.begin(), counts.end(), /*old_value=*/0, /*new_value=*/1);
    return {graph, empty};
  }

  std::shared_ptr<layer::AttentionMetadata> build(
      const ModelParams& params,
      const torch::Tensor& positions) const {
    return std::make_shared<layer::AttentionMetadata>(
        layer::DSAMetadataBuilder::build(
            params, positions, caches_info_, group_infos_));
  }

  std::shared_ptr<layer::AttentionMetadata> build_graph(
      ModelGraphMetadataState* state,
      const torch::Tensor& positions,
      const ModelParams& input) const {
    auto* graph = dynamic_cast<DeepseekV4GraphMetadataState*>(state);
    CHECK(graph) << "DeepSeek V4 received incompatible graph metadata state";
    auto params = input.clone();
    if (params.meta.actual_num_sequences == 0) {
      if (params.meta.num_sequences > 0) {
        // Capture the whole bucket so a later nonempty replay fits.
        params.meta.batch_forward_type = BatchForwardType::DECODE;
        fill_graph_bucket(params);
      } else {
        fill_empty_rank(params);
      }
    }
    normalize_graph_metadata_input_params(params);
    auto& counts = params.parallel.dp_global_token_nums;
    std::replace(
        counts.begin(), counts.end(), /*old_value=*/0, /*new_value=*/1);
    auto metadata = build(params, positions);
    pack(*metadata->dsa_metadata, graph);
    return metadata;
  }

  void pack(layer::DSAMetadata& dsa,
            DeepseekV4GraphMetadataState* graph = nullptr) const {
    if (hadamard_.defined()) {
      dsa.hadamard = hadamard_;
    }
    deepseek_v4_pack_dsa_metadata_to_device(dsa, device_, graph);
    if (!dsa.actual_seq_lengths_kv.defined() || !dsa.q_seq_lens.defined()) {
      return;
    }
    dsa.start_pos = dsa.actual_seq_lengths_kv - dsa.q_seq_lens;
    if (!graph) {
      return;
    }
    auto& dst = graph->start_pos_;
    if (!dst.defined()) {
      dst = dsa.start_pos;
      return;
    }
    const auto count = dsa.start_pos.size(/*dim=*/0);
    CHECK_LE(count, dst.size(/*dim=*/0));
    auto target = dst;
    if (count < dst.size(/*dim=*/0)) {
      dst.slice(/*dim=*/0, count).zero_();
      target = dst.slice(/*dim=*/0, /*start=*/0, count);
    }
    target.copy_(dsa.start_pos, /*non_blocking=*/true);
    dsa.start_pos = dst;
  }

  int64_t local_heads_;
  ProcessGroup* cp_group_;
  std::shared_ptr<layer::DeepseekV4RotaryEmbedding> rotary_;

 private:
  void fill_empty_rank(ModelParams& params, const KVCache* kv = nullptr) const {
    const auto cpu_int_options =
        detail::pinned_cpu_options(/*dtype=*/torch::kInt32);
    if (is_mtp_ || !params.meta.batch_forward_type.is_chunked_prefill()) {
      params.meta.batch_forward_type = BatchForwardType::DECODE;
    }
    params.meta.num_sequences = 1;
    params.meta.actual_num_sequences = 1;
    params.meta.kv_max_seq_len =
        std::max<int32_t>(params.meta.kv_max_seq_len, min_kv_len_);
    params.meta.q_max_seq_len = 1;
    params.attention.host.kv_seq_lens = {min_kv_len_};
    params.attention.host.q_cu_seq_lens = {0, 1};
    params.attention.device.kv_seq_lens =
        torch::tensor(params.attention.host.kv_seq_lens, cpu_int_options);
    params.attention.device.q_cu_seq_lens =
        torch::tensor(params.attention.host.q_cu_seq_lens, cpu_int_options);
    params.attention.host.kv_cache_tokens_nums = {1};
    params.attention.device.kv_cache_tokens_nums = torch::tensor(
        params.attention.host.kv_cache_tokens_nums, cpu_int_options);
    params.attention.device.new_cache_slots =
        torch::zeros(/*size=*/{1}, cpu_int_options);
    params.attention.device.block_tables =
        torch::zeros(/*size=*/{1, 1}, cpu_int_options);

    if (!params.multi_block_tables.empty()) {
      return;
    }

    params.multi_block_tables.reserve(group_infos_.size());
    for (const auto& group : group_infos_) {
      int64_t blocks = 1;
      if (kv) {
        const auto& cache = group.type == DSACacheType::SLIDING_WINDOW
                                ? kv->get_swa_cache()
                                : kv->get_k_cache();
        if (cache.defined() && cache.dim() > 0) {
          blocks = std::max<int64_t>(
              /*min_blocks=*/1,
              util::ceil_div<int64_t>(cache.size(/*dim=*/0), group.block_size));
        }
      }
      params.multi_block_tables.emplace_back(
          torch::zeros({1, blocks}, cpu_int_options));
    }
  }

  torch::Tensor hadamard_;
  torch::Device device_;
  bool is_mtp_;
  int32_t min_kv_len_;

  void fill_graph_bucket(ModelParams& params) const {
    const auto metadata_batch_size = params.meta.num_sequences;
    params.meta.kv_max_seq_len =
        std::max<int32_t>(params.meta.kv_max_seq_len, min_kv_len_);
    const auto group_count = group_infos_.size();
    if (params.multi_block_tables.size() == group_count &&
        std::all_of(params.multi_block_tables.begin(),
                    params.multi_block_tables.end(),
                    [metadata_batch_size](const auto& table) {
                      return table.defined() && table.dim() == 2 &&
                             table.size(/*dim=*/0) >= metadata_batch_size;
                    })) {
      return;
    }

    const auto cpu_int_options =
        detail::pinned_cpu_options(/*dtype=*/torch::kInt32);
    params.multi_block_tables.clear();
    params.multi_block_tables.reserve(group_count);
    for (size_t i = 0; i < group_count; ++i) {
      params.multi_block_tables.emplace_back(
          torch::zeros({metadata_batch_size, 1}, cpu_int_options));
    }
  }
  std::vector<std::vector<DSACacheInfo>> caches_info_;
  std::vector<DSAGroupInfo> group_infos_;
};

class DeepseekV4ModelImpl
    : public LlmModelImplBase<layer::DeepseekV4DecoderLayer> {
 public:
  explicit DeepseekV4ModelImpl(const ModelContext& context)
      : LlmModelImplBase<layer::DeepseekV4DecoderLayer>(
            context.get_model_args()),
        metadata_(context),
        parallel_args_(context.get_parallel_args()),
        flash_comm1_options_(context.get_flash_comm1_options()),
        capture_pre_hc_head_(!context.is_draft_engine() &&
                             context.num_speculative_tokens() > 0),
        aux_capture_(context.get_model_args(),
                     context.get_tensor_options(),
                     context.batch_limits().max_tokens_per_batch) {
    const auto& model_args = context.get_model_args();
    auto options = context.get_tensor_options();

    layers_.reserve(model_args.n_layers());
    norm_ = register_module("norm", layer::RMSNorm(context));
    embed_tokens_ =
        register_module("embed_tokens", layer::WordEmbedding(context));

    hc_mult_ = model_args.hc_mult();
    hc_eps_ = static_cast<double>(model_args.hc_eps());
    norm_eps_ = static_cast<double>(model_args.rms_norm_eps());

    const int64_t hc_dim = hc_mult_ * model_args.hidden_size();
    auto hc_options = options.dtype(torch::kFloat32);
    hc_head_fn_ =
        register_parameter("hc_head_fn",
                           torch::empty({hc_mult_, hc_dim}, hc_options),
                           /*requires_grad=*/false);
    hc_head_base_ = register_parameter("hc_head_base",
                                       torch::empty({hc_mult_}, hc_options),
                                       /*requires_grad=*/false);
    hc_head_scale_ = register_parameter("hc_head_scale",
                                        torch::empty({1}, hc_options),
                                        /*requires_grad=*/false);

    for (int32_t i = 0; i < model_args.n_layers(); ++i) {
      add_decoder_layer(layer::DeepseekV4DecoderLayer(context, i));
    }
  }

  void load_state_dict(const StateDict& state_dict) override {
    LlmModelImplBase<layer::DeepseekV4DecoderLayer>::load_state_dict(
        state_dict);
    embed_tokens_->load_state_dict(state_dict.get_dict_with_prefix("embed."));
    LOAD_WEIGHT(hc_head_fn);
    LOAD_WEIGHT(hc_head_base);
    LOAD_WEIGHT(hc_head_scale);
  }

  void verify_loaded_weights() const {
    for (const auto& layer : layers_) {
      layer->verify_loaded_weights();
    }
  }

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) {
    CHECK_GE(layer_id, 0) << "DeepSeek V4 EPLB layer id must be non-negative.";
    CHECK_LT(layer_id, static_cast<int32_t>(layers_.size()))
        << "DeepSeek V4 EPLB layer id out of range: " << layer_id;
    layers_[layer_id]->prepare_expert_weight(expert_ids);
  }

  void update_expert_weight(int32_t layer_id) {
    CHECK_GE(layer_id, 0) << "DeepSeek V4 EPLB layer id must be non-negative.";
    CHECK_LT(layer_id, static_cast<int32_t>(layers_.size()))
        << "DeepSeek V4 EPLB layer id out of range: " << layer_id;
    layers_[layer_id]->update_expert_weight();
  }

  void start_expert_weight_transfer(int32_t layer_id) {
    CHECK_GE(layer_id, 0) << "DeepSeek V4 EPLB layer id must be non-negative.";
    CHECK_LT(layer_id, static_cast<int32_t>(layers_.size()))
        << "DeepSeek V4 EPLB layer id out of range: " << layer_id;
    layers_[layer_id]->start_expert_weight_transfer();
  }

  bool last_prepare_expert_weight_ok(int32_t layer_id) const {
    CHECK_GE(layer_id, 0) << "DeepSeek V4 EPLB layer id must be non-negative.";
    CHECK_LT(layer_id, static_cast<int32_t>(layers_.size()))
        << "DeepSeek V4 EPLB layer id out of range: " << layer_id;
    return layers_[layer_id]->last_prepare_expert_weight_ok();
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelParams& input_params) {
    input_params.attn_metadata =
        metadata_.build_graph(state, positions, input_params);
  }

  ModelOutput forward(torch::Tensor tokens,
                      torch::Tensor positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelParams& input_params) override {
    torch::NoGradGuard no_grad;
    auto modified_input_params = input_params.clone();
    const auto [acl_graph_forward, is_empty_dp_rank] = metadata_.prepare_inputs(
        tokens, positions, kv_caches, modified_input_params);
    auto inputs_embeds = input_params.embedding.input_embedding;
    torch::Tensor h =
        inputs_embeds.defined() ? inputs_embeds : embed_tokens_(tokens);

    if (h.dim() == 2) {
      h = h.unsqueeze(1).repeat({1, hc_mult_, 1});
    }

    const auto runtime_device = h.device();
    if (!modified_input_params.attn_metadata) {
      modified_input_params.attn_metadata =
          metadata_.build(modified_input_params, positions);
    }
    auto& attn_metadata = *(modified_input_params.attn_metadata);

    // Per-ratio RoPE for the main q/kv path.  These all use input_positions;
    // c4_cos/c128_cos below are separate compressed-position RoPE tensors.
    std::unordered_map<int32_t, layer::DeepseekV4RotaryEmbedding::CosSinPair>
        input_rope_by_ratio;

    auto& dsa = *attn_metadata.dsa_metadata;
    const bool metadata_prepared =
        dsa.c1_metadata.defined() && dsa.c4_metadata.defined() &&
        dsa.c128_metadata.defined() && dsa.qli_metadata.defined();
    if (acl_graph_forward) {
      CHECK(metadata_prepared ||
            (dsa.packed_metadata_buffer.defined() && dsa.start_pos.defined()))
          << "DeepSeek V4 ACL graph requires prebuilt DSA metadata";
    } else if (!metadata_prepared) {
      metadata_.pack(dsa);
    }
    build_dsa_rope_metadata(dsa, input_rope_by_ratio);
    if (acl_graph_forward || !metadata_prepared) {
      layer::build_deepseek_v4_sparse_metadata(
          dsa,
          model_args_,
          metadata_.local_heads_,
          modified_input_params.meta.batch_forward_type.no_decode());
    }

    // Row count of the DP-local batch, before any token-axis sharding. FC1
    // thresholds against this so its on/off decision is identical on every rank
    // of the CP group even though the CP segments below are uneven.
    const int32_t fc1_global_num_tokens = static_cast<int32_t>(h.size(0));

    // Prefill context parallel. Built here, after the global DSA metadata is
    // complete, because the KV / compressor / index-cache write path keeps the
    // global kv_seq_lens and slot_mapping: only the query axis is localized.
    //
    // CP is the OUTER token-axis shard and FlashComm1 below is the inner one:
    // CP splits the batch across cp_group, then FC1 splits this rank's CP
    // segment across tp_group. The groups are orthogonal in the rank layout
    // dp_rank * (cp_size * tp_size) + cp_rank * tp_size + tp_rank, and every
    // rank of a TP group shares one cp_rank, so all TP peers see the same CP
    // segment length and FC1's collectives stay symmetric. Both the tail of
    // this function and the decoder layer unwind in the reverse order (FC1
    // gather, then CP gather_restore).
    layer::v4_cp::DeepseekV4CpContext cp_ctx(
        is_empty_dp_rank ? nullptr : metadata_.cp_group_,
        modified_input_params);
    if (dsa.v4_cp_context) {
      cp_ctx.global_rope_by_ratio_.swap(input_rope_by_ratio);
      build_dsa_rope_metadata(dsa, input_rope_by_ratio);
      layer::build_deepseek_v4_sparse_metadata(
          dsa,
          model_args_,
          metadata_.local_heads_,
          modified_input_params.meta.batch_forward_type.no_decode());
      h = cp_ctx.shard_rows(h);
      positions = dsa.input_positions;
      // The MoE gate consumes global token IDs after the FFN gather.
    }

    // FlashComm1 sequence parallel, inner to the CP shard above. h now holds
    // only this rank's CP rows, so the padding geometry is derived from them
    // while the min_prefill_tokens threshold stays on the pre-CP count. The
    // smallest CP segment gates composition: V4 splits each sequence into
    // contiguous per-rank chunks, so short batches leave high cp_ranks with few
    // or zero rows and FC1 must then stay off across the whole group.
    FlashComm1TokenGeometry fc1_geometry =
        FlashComm1TokenGeometry::without_cp(fc1_global_num_tokens);
    if (dsa.v4_cp_context) {
      fc1_geometry.local_num_tokens = static_cast<int32_t>(h.size(0));
      fc1_geometry.min_local_num_tokens = *std::min_element(
          cp_ctx.tokens_per_rank_.begin(), cp_ctx.tokens_per_rank_.end());
    }
    FlashComm1Context fc1_ctx;
    // FC1 shards the sequence across ranks; per-layer aux capture needs the
    // full local token set, so skip FC1 while capturing.
    if (!acl_graph_forward && !is_empty_dp_rank && !aux_capture_.enabled()) {
      const bool is_prefill_side =
          input_params.meta.batch_forward_type.no_decode();
      fc1_ctx = build_flash_comm1_context(
          fc1_geometry, is_prefill_side, parallel_args_, flash_comm1_options_);
    }
    FlashComm1ContextScope fc1_scope(&fc1_ctx);
    if (is_sequence_sharded(fc1_ctx)) {
      h = shard_sequence(h, fc1_ctx);
    }

    std::optional<torch::Tensor> residual;
    for (size_t i = 0; i < layers_.size(); i++) {
      if (!modified_input_params.parallel.synchronize_layer(
              static_cast<uint32_t>(i))) {
        return ModelOutput();
      }
      dsa.layer_id = static_cast<int32_t>(i);
      const int32_t layer_compress_ratio = model_args_.compress_ratios()[i];
      auto rope_it = input_rope_by_ratio.find(layer_compress_ratio);
      if (rope_it == input_rope_by_ratio.end()) {
        rope_it = input_rope_by_ratio.find(/*ratio=*/1);
      }
      if (rope_it != input_rope_by_ratio.end()) {
        dsa.cos = rope_it->second.first;
        dsa.sin = rope_it->second.second;
      }
      if (dsa.v4_cp_context) {
        // Under CP the tables above are localized to this rank's query rows.
        // The KV / compressor / index-cache writes span all tokens, so pair
        // them with the global table of the same ratio.
        auto [kv_cos, kv_sin] = cp_ctx.global_rope(layer_compress_ratio);
        dsa.kv_cos = kv_cos;
        dsa.kv_sin = kv_sin;
      }

      h = layers_[i](h,
                     residual,
                     positions,
                     attn_metadata,
                     kv_caches[i],
                     modified_input_params,
                     tokens);
      if (aux_capture_.should_capture(dsa.layer_id)) {
        torch::Tensor captured = h.dim() == 3 ? h.mean(/*dim=*/1) : h;
        aux_capture_.capture_layer(dsa.layer_id, captured, std::nullopt);
      }
#if defined(USE_NPU)
      if (modified_input_params.parallel.layer_synchronizer != nullptr &&
          !modified_input_params.parallel.layer_synchronizer->record_event(
              static_cast<int64_t>(i), runtime_device.index())) {
        return ModelOutput();
      }
#endif
    }
    if (is_sequence_sharded(fc1_ctx)) {
      h = gather_sequence(h, fc1_ctx);
    }
    std::optional<torch::Tensor> aux_hidden_states;
    if (dsa.v4_cp_context) {
      // hc_head / norm / lm_head are not CP-aware, so restore global token
      // order first.
      std::optional<torch::Tensor> sharded_aux_hidden_states;
      if (aux_capture_.enabled()) {
        sharded_aux_hidden_states =
            aux_capture_.sharded_aux_hidden_states(h.size(/*dim=*/0));
      }
      std::tie(h, aux_hidden_states) =
          cp_ctx.gather_restore(h, sharded_aux_hidden_states);
    }
    torch::Tensor pre_hc_head_hidden_states;
    if (!aux_capture_.enabled() && capture_pre_hc_head_) {
      pre_hc_head_hidden_states = h;
    }
    h = hc_head(h);
    auto [hidden_states, residual_out] = norm_(h, std::nullopt);
    if (aux_capture_.enabled()) {
      return aux_capture_.finalize(
          hidden_states, residual_out, aux_hidden_states);
    }
    if (pre_hc_head_hidden_states.defined()) {
      ModelOutput out(hidden_states, residual_out);
      out.aux_hidden_states = pre_hc_head_hidden_states.flatten(1);
      return out;
    }
    return ModelOutput(hidden_states, residual_out);
  }

 private:
  void build_dsa_rope_metadata(
      layer::DSAMetadata& dsa,
      std::unordered_map<int32_t, layer::DeepseekV4RotaryEmbedding::CosSinPair>&
          input_rope_by_ratio) const {
    if (!metadata_.rotary_) {
      return;
    }

    xllm::build_dsa_rope_metadata(*metadata_.rotary_, dsa);
    if (dsa.cos.defined()) {
      input_rope_by_ratio[1] = {dsa.cos, dsa.sin};
    }

    if (dsa.input_positions.defined() && dsa.input_positions.numel() > 0) {
      auto input_positions = dsa.input_positions;
      if (input_positions.scalar_type() != torch::kInt64) {
        input_positions = input_positions.to(torch::kInt64);
      }
      // C4/C128 layers still apply main q/kv RoPE at input-token length; only
      // the RoPE group changes to use the compressed theta.
      auto input_group_cos_sin = metadata_.rotary_->build(
          {{"c4", input_positions}, {"c128", input_positions}});
      auto c4_input_it = input_group_cos_sin.find("c4");
      if (c4_input_it != input_group_cos_sin.end()) {
        input_rope_by_ratio[4] = c4_input_it->second;
      }
      auto c128_input_it = input_group_cos_sin.find("c128");
      if (c128_input_it != input_group_cos_sin.end()) {
        input_rope_by_ratio[128] = c128_input_it->second;
      }
    }
  }

  torch::Tensor hc_head(const torch::Tensor& x) {
    auto x_float = x.to(torch::kFloat32);
    auto x_flatten = x_float.flatten(-2, -1);
    auto rsqrt = torch::rsqrt(x_flatten.pow(2).mean(-1, true) + norm_eps_);
    auto mixes = torch::matmul(x_flatten, hc_head_fn_.transpose(0, 1));
    mixes = mixes * rsqrt;
    auto pre = torch::sigmoid(mixes * hc_head_scale_ + hc_head_base_) + hc_eps_;
    auto y = (pre.unsqueeze(-1) * x_float).sum(-2);
    return y.to(x.dtype());
  }

  int64_t hc_mult_ = 1;
  double hc_eps_ = 0.0;
  double norm_eps_ = 1e-6;

  DeepseekV4MetadataBuilder metadata_;
  ParallelArgs parallel_args_;
  FlashComm1Options flash_comm1_options_;

  const bool capture_pre_hc_head_;
  AuxHiddenCapture aux_capture_;

  DEFINE_WEIGHT(hc_head_fn);
  DEFINE_WEIGHT(hc_head_base);
  DEFINE_WEIGHT(hc_head_scale);
};
TORCH_MODULE(DeepseekV4Model);

class DeepseekV4ForCausalLMImpl
    : public LlmForCausalLMImplBase<DeepseekV4Model> {
 public:
  explicit DeepseekV4ForCausalLMImpl(const ModelContext& context)
      : LlmForCausalLMImplBase<DeepseekV4Model>(context),
        first_k_dense_replace_(
            context.get_model_args().first_k_dense_replace()) {}

  void load_model(std::unique_ptr<ModelLoader> loader,
                  std::string prefix = "model.") override {
    LlmForCausalLMImplBase<DeepseekV4Model>::load_model(std::move(loader),
                                                        std::move(prefix));
    model_->verify_loaded_weights();
  }

  bool requires_graph_forward_metadata() { return true; }

  std::unique_ptr<ModelGraphMetadataState>
  create_graph_forward_metadata_state() {
    return std::make_unique<DeepseekV4GraphMetadataState>();
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelParams& input_params) {
    this->model_->prepare_graph_forward_metadata(
        state, positions, input_params);
  }

  bool supports_eplb() const { return true; }

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override {
    this->model_->prepare_expert_weight(layer_id + first_k_dense_replace_,
                                        expert_ids);
  }

  void update_expert_weight(int32_t layer_id) override {
    this->model_->update_expert_weight(layer_id + first_k_dense_replace_);
  }

  void start_expert_weight_transfer(int32_t layer_id) {
    this->model_->start_expert_weight_transfer(layer_id +
                                               first_k_dense_replace_);
  }

  bool last_prepare_expert_weight_ok(int32_t layer_id) const {
    return this->model_->last_prepare_expert_weight_ok(layer_id +
                                                       first_k_dense_replace_);
  }

 private:
  int32_t first_k_dense_replace_;
};
TORCH_MODULE(DeepseekV4ForCausalLM);

inline void load_deepseek_v4_model_args(const JsonReader& json,
                                        ModelArgs* args) {
  LOAD_ARG_OR(dtype, "torch_dtype", "");

  // Basic model structure
  LOAD_ARG_OR_FUNC(hidden_size, "dim", [&] { return args->hidden_size(); });
  LOAD_ARG_OR_FUNC(
      hidden_size, "hidden_size", [&] { return args->hidden_size(); });
  LOAD_ARG_OR_FUNC(
      n_layers, "num_hidden_layers", [&] { return args->n_layers(); });
  LOAD_ARG_OR_FUNC(n_heads, "n_heads", [&] { return args->n_heads(); });
  LOAD_ARG_OR_FUNC(
      n_heads, "num_attention_heads", [&] { return args->n_heads(); });
  LOAD_ARG_OR(o_lora_rank, "o_lora_rank", 1024);
  LOAD_ARG_OR(q_lora_rank, "q_lora_rank", 1024);
  LOAD_ARG_OR(qk_rope_head_dim, "qk_rope_head_dim", 64);
  LOAD_ARG_OR(n_kv_heads, "num_key_value_heads", 1);
  LOAD_ARG_OR_FUNC(head_dim, "head_dim", [&] {
    if (args->head_dim() > 0) {
      return args->head_dim();
    }
    if (args->hidden_size() > 0 && args->n_heads() > 0) {
      return args->hidden_size() / args->n_heads();
    }
    return int64_t{0};
  });
  LOAD_ARG_OR(hidden_act, "hidden_act", "silu");
  LOAD_ARG_OR_FUNC(intermediate_size, "intermediate_size", [&] {
    return resolve_dense_intermediate_size(*args);
  });

  // Norm / RoPE
  LOAD_ARG_OR_FUNC(rms_norm_eps, "rms_norm_eps", [&] {
    return json.value_or<float>("norm_eps", 1e-6f);
  });

  LOAD_ARG_OR_FUNC(
      rope_theta, "rope_theta", [&] { return args->rope_theta(); });
  SET_ARG(rope_head_dim, args->qk_rope_head_dim());

  // LoRA / groups
  LOAD_ARG_OR(o_groups, "o_groups", 8);

  // --------------------------------------------------------------------------
  // DeepSeek V4 args.
  // --------------------------------------------------------------------------
  // KV compression / windowing
  LOAD_ARG(compress_ratios, "compress_ratios");
  LOAD_ARG_OR(compress_rope_theta, "compress_rope_theta", 160000.0f);
  LOAD_SLIDING_WINDOW(/*enabled_default_window=*/std::nullopt,
                      /*window_keys=*/{"window_size", "sliding_window"},
                      /*default_window=*/128);

  // MoE routing (DeepSeek V4)
  LOAD_ARG_OR(n_routed_experts, "n_routed_experts", 256);
  LOAD_ARG_OR(n_activated_experts, "n_activated_experts", 6);
  LOAD_ARG_OR_FUNC(num_experts_per_tok, "num_experts_per_tok", [&] {
    return args->n_activated_experts();
  });
  LOAD_ARG_OR(n_shared_experts, "n_shared_experts", 1);
  LOAD_ARG_OR(moe_intermediate_size, "moe_intermediate_size", 2048);
  LOAD_ARG_OR(routed_scaling_factor, "routed_scaling_factor", 1.5f);
  LOAD_ARG_OR(scoring_func, "scoring_func", "sqrtsoftplus");
  LOAD_ARG_OR(swiglu_limit, "swiglu_limit", 10.0f);

  // Indexer
  LOAD_ARG_OR(index_head_dim, "index_head_dim", 128);
  LOAD_ARG_OR(index_n_heads, "index_n_heads", 64);
  LOAD_ARG_OR(index_topk, "index_topk", 512);

  // HC / DSA helpers
  LOAD_ARG_OR(hc_mult, "hc_mult", 4);
  LOAD_ARG_OR(hc_sinkhorn_iters, "hc_sinkhorn_iters", 20);
  LOAD_ARG_OR(hc_eps, "hc_eps", 1e-6f);
  LOAD_ARG_OR(factor, "rope_scaling.factor", 16.0f);
  LOAD_ARG_OR(beta_fast, "rope_scaling.beta_fast", 32.0f);
  LOAD_ARG_OR(beta_slow, "rope_scaling.beta_slow", 1.0f);
  LOAD_ARG_OR(rope_scaling_attn_factor, "rope_scaling.attn_factor", 1.0f);
  LOAD_ARG_OR(scale_fmt, "scale_fmt", "ue8m0");

  // Runtime sizing hints
  LOAD_ARG_OR_FUNC(
      max_batch_size, "max_batch_size", [&] { return args->max_batch_size(); });
  LOAD_ARG_OR_FUNC(
      max_seq_len, "max_seq_len", [&] { return args->max_seq_len(); });

  LOAD_ARG_OR_FUNC(
      vocab_size, "vocab_size", [&] { return args->vocab_size(); });
  LOAD_ARG_OR(max_position_embeddings, "max_position_embeddings", 163840);

  LOAD_ARG_OR(markov_rank, "dspark_markov_rank", 0);

  // Token ids
  LOAD_ARG_OR(bos_token_id, "bos_token_id", 0);
  LOAD_ARG_OR(eos_token_id, "eos_token_id", 1);
  SET_ARG(stop_token_ids, std::unordered_set<int32_t>({args->eos_token_id()}));
  SET_ARG(n_activated_experts, args->num_experts_per_tok());

  CHECK_GT(args->n_layers(), 0) << "deepseek_v4 requires num_hidden_layers > 0";
  auto& ratios = args->compress_ratios();
  const auto layers = static_cast<size_t>(args->n_layers());
  if (ratios.size() < layers) {
    ratios.resize(layers, /*value=*/1);
  }
  for (auto& ratio : std::span(ratios).first(layers)) {
    if (ratio == 0) {
      ratio = 1;
    }
    CHECK(ratio == 1 || ratio == 4 || ratio == 128)
        << "deepseek_v4 unsupported compress_ratio " << ratio;
  }
  CHECK_GT(args->sliding_window(), 0)
      << "deepseek_v4 config window_size must be > 0, got "
      << args->sliding_window();
  CHECK_GT(args->n_routed_experts(), 0)
      << "deepseek_v4 config n_routed_experts must be > 0, got "
      << args->n_routed_experts();
  CHECK_GT(args->n_activated_experts(), 0)
      << "deepseek_v4 config n_activated_experts/num_experts_per_tok must be "
         "> 0, got "
      << args->n_activated_experts();
  CHECK_LE(args->n_activated_experts(), args->n_routed_experts())
      << "deepseek_v4 config n_activated_experts/num_experts_per_tok must be "
         "<= n_routed_experts, got "
      << args->n_activated_experts() << " vs " << args->n_routed_experts();
  CHECK_GT(args->routed_scaling_factor(), 0.0f)
      << "deepseek_v4 config routed_scaling_factor/route_scale must be > 0, "
         "got "
      << args->routed_scaling_factor();
  CHECK_GT(args->swiglu_limit(), 0.0f)
      << "deepseek_v4 config swiglu_limit must be > 0, got "
      << args->swiglu_limit();
  const auto score_func = absl::AsciiStrToLower(args->scoring_func());
  CHECK(score_func == "softmax" || score_func == "sigmoid" ||
        score_func == "sqrtsoftplus")
      << "deepseek_v4 unsupported scoring_func " << args->scoring_func();
  CHECK_GT(args->index_head_dim(), 0)
      << "deepseek_v4 config index_head_dim must be > 0, got "
      << args->index_head_dim();
  CHECK_GT(args->index_n_heads(), 0)
      << "deepseek_v4 config index_n_heads must be > 0, got "
      << args->index_n_heads();
  CHECK_GT(args->index_topk(), 0)
      << "deepseek_v4 config index_topk must be > 0, got "
      << args->index_topk();
  CHECK_GT(args->hc_mult(), 0)
      << "deepseek_v4 config hc_mult must be > 0, got " << args->hc_mult();
  CHECK_GE(args->hc_sinkhorn_iters(), 0)
      << "deepseek_v4 config hc_sinkhorn_iters must be >= 0, got "
      << args->hc_sinkhorn_iters();
  CHECK_GT(args->hc_eps(), 0.0f)
      << "deepseek_v4 config hc_eps must be > 0, got " << args->hc_eps();
  CHECK_GT(args->factor(), 0.0f)
      << "deepseek_v4 requires positive rope_scaling.factor/factor, got "
      << args->factor();
  CHECK_GT(args->rope_scaling_attn_factor(), 0.0f)
      << "deepseek_v4 requires positive rope_scaling_attn_factor, got "
      << args->rope_scaling_attn_factor();
  CHECK_GT(args->rope_theta(), 0.0f)
      << "deepseek_v4 requires positive rope_theta, got " << args->rope_theta();
  CHECK_GT(args->compress_rope_theta(), 0.0f)
      << "deepseek_v4 requires positive compress_rope_theta, got "
      << args->compress_rope_theta();
}

REGISTER_CAUSAL_MODEL(deepseek_v4, DeepseekV4ForCausalLM);

REGISTER_MODEL_ARGS(deepseek_v4, [&] {
  LOAD_ARG_OR(model_type, "model_type", "deepseek_v4");
  LOAD_ARG_OR(n_hash_layers, "num_hash_layers", 3);
  CHECK_GE(args->n_hash_layers(), 0)
      << "deepseek_v4 requires num_hash_layers >= 0";
  load_deepseek_v4_model_args(json, args);
});

}  // namespace xllm
