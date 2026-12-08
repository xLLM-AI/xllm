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

#include "core/kv_cache/layout/model_cache_layout.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "core/kv_cache/layout/deepseek_v4_cache_policy.h"
#include "core/kv_cache/layout/kpool_cache_policy.h"
#include "core/kv_cache/layout/kv_cache_layout_policy.h"
#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/platform/platform.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "util/utils.h"

namespace xllm {
namespace {

bool is_glm5_next_cache_model(const ModelArgs& args) {
  return is_glm5_next_target_model_type(args.model_type()) ||
         args.model_type() == "glm5_next_mtp";
}

bool supports_recurrent_partition(const ModelArgs& args) {
  return args.model_type() == "qwen3_next" ||
         is_qwen3_5_target_model_type(args.model_type()) ||
         is_glm5_next_cache_model(args);
}

CacheScalarType cache_scalar_type(torch::ScalarType dtype) {
  switch (dtype) {
    case torch::kFloat16:
      return CacheScalarType::FLOAT16;
    case torch::kBFloat16:
      return CacheScalarType::BFLOAT16;
    case torch::kFloat32:
      return CacheScalarType::FLOAT32;
    case torch::kChar:
      return CacheScalarType::INT8;
    case torch::kByte:
      return CacheScalarType::UINT8;
    case torch::kFloat8_e4m3fn:
      return CacheScalarType::FLOAT8_E4M3FN;
    case torch::kFloat8_e5m2:
      return CacheScalarType::FLOAT8_E5M2;
    default:
      LOG(FATAL) << "Unsupported paged cache dtype: " << dtype;
  }
  return CacheScalarType::FLOAT16;
}

std::optional<PagedCachePartition> make_paged_partition(
    const ModelArgs& model_args,
    const CacheLayoutOptions& options,
    const ModelCacheLayout& layout) {
  if (is_deepseek_v4_family(model_args.model_type()) ||
      (model_args.index_kpool_compress() &&
       !is_glm5_next_cache_model(model_args)) ||
      (has_linear_attention_layers(model_args) &&
       !supports_recurrent_partition(model_args))) {
    return std::nullopt;
  }
  const auto& layers = layout.full_layers();
  if (layers.empty()) {
    return std::nullopt;
  }
  const CacheScalarType value_dtype = cache_scalar_type(options.dtype);
  const bool packed_mla = layout.enable_mla_kv_cache_quant();
  const bool quantized_kv = layout.scale_slot_size() > 0;
  const CacheScalarType kv_dtype =
      packed_mla || quantized_kv ? CacheScalarType::INT8 : value_dtype;
  std::vector<CacheComponent> components;
  components.reserve(8);
  if (model_args.enable_mla()) {
    components.emplace_back(
        CacheComponent{CacheComponentRole::MLA_LATENT, kv_dtype, layers});
    if (model_args.qk_rope_head_dim() > 0) {
      components.emplace_back(
          CacheComponent{CacheComponentRole::MLA_ROPE,
                         packed_mla ? CacheScalarType::BFLOAT16 : kv_dtype,
                         layers});
    }
    if (packed_mla) {
      components.emplace_back(CacheComponent{
          CacheComponentRole::MLA_SCALE, CacheScalarType::FLOAT32, layers});
    }
  } else {
    const CacheScalarType full_kv_dtype =
        layout.full_kv_dtype().value_or(kv_dtype);
    components.emplace_back(
        CacheComponent{CacheComponentRole::KEY, full_kv_dtype, layers});
    components.emplace_back(
        CacheComponent{CacheComponentRole::VALUE, full_kv_dtype, layers});
  }
  if (quantized_kv && !packed_mla) {
    components.emplace_back(CacheComponent{
        CacheComponentRole::KEY_SCALE, CacheScalarType::FLOAT32, layers});
    if (!model_args.enable_mla() || model_args.qk_rope_head_dim() > 0) {
      components.emplace_back(CacheComponent{
          CacheComponentRole::VALUE_SCALE, CacheScalarType::FLOAT32, layers});
    }
  }
  if (model_args.index_n_heads() > 0) {
    auto index_layers = layout.indexer_layers();
    if (!index_layers.empty()) {
      components.emplace_back(CacheComponent{CacheComponentRole::INDEX,
                                             layout.enable_indexer_cache_quant()
                                                 ? CacheScalarType::INT8
                                                 : value_dtype,
                                             index_layers});
      // Packed KPool rows retain gate scores and validity with the keys.
      // Compressed history keeps only pooled keys; its unfinished pool lives
      // in the recurrent tail. Physical row geometry stays in KVCacheShape.
      if (model_args.index_kpool_compress() &&
          layout.kpool_layout() == KPoolCacheLayout::PACKED) {
        components.emplace_back(CacheComponent{
            CacheComponentRole::INDEX_GATE, value_dtype, index_layers});
        components.emplace_back(CacheComponent{
            CacheComponentRole::INDEX_VALID, value_dtype, index_layers});
      }
      if (layout.enable_indexer_cache_quant()) {
#if defined(USE_NPU)
        const CacheScalarType scale_dtype = CacheScalarType::FLOAT16;
#else
        const CacheScalarType scale_dtype = CacheScalarType::FLOAT32;
#endif
        components.emplace_back(CacheComponent{CacheComponentRole::INDEX_SCALE,
                                               scale_dtype,
                                               std::move(index_layers)});
      }
    }
  }
  return PagedCachePartition(
      CachePartitionId{},
      static_cast<int32_t>(options.block_size * options.kv_split_size),
      options.enable_prefix_cache,
      std::move(components));
}

std::vector<PagedCachePartition> make_grouped_partitions(
    const ModelArgs& model_args,
    const CacheLayoutOptions& options,
    const ModelCacheLayout& layout) {
  CHECK(is_deepseek_v4_family(model_args.model_type()));
  const bool is_v41 = is_deepseek_v41_family(model_args.model_type());
  const auto& layers = layout.full_layers();
  const CacheScalarType value_dtype = cache_scalar_type(options.dtype);
  const auto cache_policy = get_dsv4_cache_policy(options.dtype);
  const auto& ratios = model_args.compress_ratios();
  const auto& source_layers = model_args.kv_source_layer_ids();
  auto history_layers = [&](int32_t ratio) {
    std::vector<int32_t> owned;
    owned.reserve(layers.size());
    for (const int32_t layer : layers) {
      const int32_t layer_ratio = static_cast<size_t>(layer) < ratios.size()
                                      ? ratios[static_cast<size_t>(layer)]
                                      : 1;
      if (layer_ratio != ratio ||
          (is_v41 &&
           std::find(source_layers.begin(), source_layers.end(), layer) ==
               source_layers.end())) {
        continue;
      }
      owned.emplace_back(layer);
    }
    return owned;
  };

  std::vector<CacheComponent> window_components;
  window_components.reserve(5);
  window_components.emplace_back(
      CacheComponent{CacheComponentRole::KEY, value_dtype, layers});
  // Compression accumulators use SWA IDs, not compressed-history IDs.
  std::vector<int32_t> state_layers;
  state_layers.reserve(layers.size());
  const auto c2_layers = history_layers(2);
  const auto c4_layers = history_layers(4);
  const auto c128_layers = history_layers(128);
  for (const int32_t layer : layers) {
    const auto& owned = is_v41 ? c2_layers : c4_layers;
    if (!std::binary_search(owned.begin(), owned.end(), layer) &&
        (is_v41 ||
         !std::binary_search(c128_layers.begin(), c128_layers.end(), layer))) {
      continue;
    }
    state_layers.emplace_back(layer);
  }
  if (!state_layers.empty()) {
    window_components.emplace_back(
        CacheComponent{CacheComponentRole::COMPRESS_KV_STATE,
                       CacheScalarType::FLOAT32,
                       state_layers});
    window_components.emplace_back(
        CacheComponent{CacheComponentRole::COMPRESS_SCORE_STATE,
                       CacheScalarType::FLOAT32,
                       std::move(state_layers)});
  }
  if (!is_v41 && !c4_layers.empty()) {
    window_components.emplace_back(
        CacheComponent{CacheComponentRole::COMPRESS_INDEX_KV_STATE,
                       CacheScalarType::FLOAT32,
                       c4_layers});
    window_components.emplace_back(
        CacheComponent{CacheComponentRole::COMPRESS_INDEX_SCORE_STATE,
                       CacheScalarType::FLOAT32,
                       c4_layers});
  }
  const int64_t semantic_window =
      std::max(model_args.sliding_window(), /*b=*/1);
  const int64_t effective_window =
      model_args.max_seq_len() > 0
          ? std::min<int64_t>(semantic_window, model_args.max_seq_len())
          : semantic_window;
  CHECK_LE(effective_window, std::numeric_limits<int32_t>::max());
  std::vector<PagedCachePartition> partitions;
  partitions.reserve(5);
  partitions.emplace_back(
      CachePartitionId{},
      static_cast<int32_t>(options.block_size * options.kv_split_size),
      /*enable_prefix_cache=*/true,
      std::move(window_components),
      /*compression_ratio=*/1,
      static_cast<int32_t>(effective_window));
  for (const int32_t ratio : {1, 2, 4, 128}) {
    auto owned = history_layers(ratio);
    if (owned.empty() ||
        (is_v41 ? ratio != 1 && ratio != 2 : ratio != 4 && ratio != 128)) {
      continue;
    }
    std::vector<CacheComponent> components;
    components.reserve(3);
    components.emplace_back(
        CacheComponent{CacheComponentRole::KEY, value_dtype, owned});
    const bool quantized_v41_index =
        is_v41 && layout.enable_indexer_cache_quant();
    if (ratio != 128) {
      const CacheScalarType index_dtype =
          is_v41 ? (quantized_v41_index ? CacheScalarType::INT8 : value_dtype)
                 : cache_scalar_type(cache_policy.index_dtype);
      components.emplace_back(
          CacheComponent{CacheComponentRole::INDEX, index_dtype, owned});
    }
    if (quantized_v41_index ||
        (!is_v41 && ratio == 4 && cache_policy.has_indexer_cache_scale)) {
      components.emplace_back(
          CacheComponent{CacheComponentRole::INDEX_SCALE,
                         is_v41 ? CacheScalarType::FLOAT16
                                : cache_scalar_type(cache_policy.scale_dtype),
                         std::move(owned)});
    }
    const int64_t stride = options.block_size * options.kv_split_size * ratio;
    CHECK_LE(stride, std::numeric_limits<int32_t>::max());
    partitions.emplace_back(
        CachePartitionId{"", static_cast<uint32_t>(partitions.size())},
        static_cast<int32_t>(stride),
        /*enable_prefix_cache=*/is_v41 || ratio == 4 || ratio == 128,
        std::move(components),
        ratio);
  }
  return partitions;
}

}  // namespace

KPoolCacheLayout default_kpool_layout() {
  return Platform::is_mlu() ? KPoolCacheLayout::COMPRESSED_WITH_TAIL
                            : KPoolCacheLayout::PACKED;
}

std::vector<bool> resolve_indexer_cache_enabled_layers(const ModelArgs& args) {
  if (!Platform::supports_dsa_indexer_cache_elision()) {
    return {};
  }
  return layer::get_dsa_indexer_layer_mask(args);
}

ModelCacheLayout::ModelCacheLayout(const ModelArgs& args,
                                   const CacheLayoutOptions& options)
    : ModelCacheLayout(args, options, /*geometry_only=*/false) {}

ModelCacheLayout ModelCacheLayout::for_storage(
    const ModelArgs& args,
    const CacheLayoutOptions& options) {
  return ModelCacheLayout(args, options, /*geometry_only=*/true);
}

ModelCacheLayout::ModelCacheLayout(const ModelArgs& args,
                                   const CacheLayoutOptions& options,
                                   bool geometry_only)
    : num_layers_(args.n_layers()),
      dtype_(options.dtype),
      ssm_dtype_(args.linear_num_value_heads() > 0
                     ? resolve_ssm_dtype(args.mamba_ssm_dtype(), options.dtype)
                     : options.dtype),
      enable_mla_(args.enable_mla()),
      linear_key_head_dim_(args.linear_key_head_dim()),
      linear_value_head_dim_(args.linear_value_head_dim()),
      block_size_(options.block_size),
      kv_split_size_(options.kv_split_size),
      n_local_kv_heads_(0),
      n_local_linear_k_heads_(0),
      n_local_linear_v_heads_(0),
      index_head_dim_(args.index_head_dim()),
      head_dim_(args.head_dim()),
      grouped_cache_(is_deepseek_v4_family(args.model_type())),
      grouped_kv_reuse_(is_deepseek_v41_family(args.model_type())),
      enable_linear_attention_(has_linear_attention_layers(args)),
      enable_indexer_cache_(args.index_n_heads() > 0),
      enable_kv_cache_quant_(options.kv_cache_dtype == "int8"),
      enable_kpool_cache_(args.index_kpool_compress()),
      compress_ratios_(args.compress_ratios()),
      kv_source_layer_ids_(args.kv_source_layer_ids()),
      budget_sliding_window_(args.sliding_window()) {
#if defined(USE_NPU)
  use_npu_nz_layout_ = use_npu_nz_kv_cache_layout(args.model_type());
#endif
  CHECK_GT(options.world_size, 0) << "world_size must be positive";
  n_local_kv_heads_ = options.n_local_kv_heads.value_or(std::max<int64_t>(
      1, args.n_kv_heads().value_or(args.n_heads()) / options.world_size));
  n_local_linear_k_heads_ = options.n_local_linear_k_heads.value_or(
      has_linear_attention_layers(args) && args.linear_num_value_heads() > 0
          ? std::max<int64_t>(1,
                              args.linear_num_key_heads() / options.world_size)
          : 0);
  n_local_linear_v_heads_ = options.n_local_linear_v_heads.value_or(
      has_linear_attention_layers(args) && args.linear_num_value_heads() > 0
          ? std::max<int64_t>(
                1, args.linear_num_value_heads() / options.world_size)
          : 0);
  CHECK_GT(block_size_, 0) << "block_size must be positive";
  if (!geometry_only) {
    CHECK_GT(kv_split_size_, 0) << "Effective KV split must be positive";
    CHECK_GT(num_layers_, 0);
    CHECK_LE(num_layers_, std::numeric_limits<int32_t>::max());
    CHECK_LE(block_size_ * kv_split_size_, std::numeric_limits<int32_t>::max());
  }
  full_layers_.reserve(static_cast<size_t>(num_layers_));
  linear_layers_.reserve(static_cast<size_t>(num_layers_));
  indexer_layers_.reserve(static_cast<size_t>(num_layers_));
  indexer_cache_enabled_layers_ = resolve_indexer_cache_enabled_layers(args);
  const auto& indexer_mask = indexer_cache_enabled_layers_;
  for (int32_t layer = 0; layer < num_layers_; ++layer) {
    const bool linear =
        geometry_only
            ? is_linear_attention_layer(
                  layer, args.full_attention_interval(), args.layer_types())
            : !is_full_attention_layer(args, layer);
    if (linear) {
      linear_layers_.emplace_back(layer);
      continue;
    }
    full_layers_.emplace_back(layer);
    if (args.index_n_heads() > 0 &&
        (indexer_mask.empty() || indexer_mask[static_cast<size_t>(layer)])) {
      indexer_layers_.emplace_back(layer);
    }
  }
  tensor_layout_context_.block_token_capacity = block_size_;
  tensor_layout_context_.kv_head_count =
      args.n_kv_heads().value_or(args.n_heads());
  tensor_layout_context_.index_head_count = args.index_n_heads();
  tensor_layout_context_.linear_key_head_count = args.linear_num_key_heads();
  tensor_layout_context_.linear_value_head_count =
      args.linear_num_value_heads();
  tensor_layout_context_.linear_key_head_dim = linear_key_head_dim_;
  tensor_layout_context_.enable_mla = enable_mla_;
#if defined(USE_MLU) || defined(USE_ILU)
  tensor_layout_context_.head_major_layout = true;
#endif
  fingerprint_ = args.model_type() + ":" + std::to_string(num_layers_) + ":" +
                 std::to_string(tensor_layout_context_.kv_head_count) + ":" +
                 std::to_string(head_dim_) + ":" +
                 std::to_string(tensor_layout_context_.index_head_count);
  enable_mla_kv_cache_quant_ =
      args.enable_mla() &&
      util::enable_mla_packed_c8(enable_kv_cache_quant_, args.model_type());
  if (geometry_only && options.mla_packed_c8) {
    enable_mla_kv_cache_quant_ = *options.mla_packed_c8;
  }
  enable_indexer_cache_quant_ = options.indexer_cache_dtype == "int8";
  if (options.kv_cache_dtype == "fp8_e4m3") {
    full_kv_dtype_ = CacheScalarType::FLOAT8_E4M3FN;
  }
  kpool_layout_ = options.kpool_layout.value_or(
      Platform::is_npu() ? (uses_compressed_kpool_tail_cache(args)
                                ? KPoolCacheLayout::COMPRESSED_WITH_TAIL
                                : KPoolCacheLayout::PACKED)
                         : default_kpool_layout());
  if (geometry_only) {
    linear_conv_state_len_ = options.linear_conv_state_len.value_or(
        args.linear_conv_kernel_dim() - 1);
    linear_ssm_checkpoint_stride_ =
        options.linear_ssm_checkpoint_stride.value_or(1);
    kpool_tail_len_ = std::max<int64_t>(args.index_kpool(),
                                        options.kpool_tail_len.value_or(0));
    // Storage shapes historically resolve state heads from topology even when
    // no typed recurrent partition has been introduced for the model.
    n_local_linear_k_heads_ =
        std::max<int64_t>(1, args.linear_num_key_heads() / options.world_size);
    n_local_linear_v_heads_ = std::max<int64_t>(
        1, args.linear_num_value_heads() / options.world_size);
    if (enable_indexer_cache_ && args.index_kpool_compress() &&
        kpool_layout_ == KPoolCacheLayout::COMPRESSED_WITH_TAIL) {
      CHECK_EQ(block_size_ % args.index_kpool(), 0)
          << "KPool cache block_size must be divisible by index_kpool.";
    }
    initialize_storage_geometry(args);
    return;
  }
  initialize_costs(args, options);
  initialize_storage_geometry(args);
  if (grouped_cache_) {
    for (const int32_t ratio : args.compress_ratios()) {
      if (ratio > 1) {
        prefix_checkpoint_ratio_ = std::max(prefix_checkpoint_ratio_, ratio);
      }
    }
    grouped_partitions_ = make_grouped_partitions(args, options, *this);
    const int64_t dtype_size =
        static_cast<int64_t>(torch::elementSize(options.dtype));
    const int64_t head_dim = args.head_dim();
    const int64_t index_dim = std::max<int64_t>(args.index_head_dim(), 1);
    const bool v41 = args.model_type() == "deepseek_v41";
    const auto cache_policy = get_dsv4_cache_policy(options.dtype);
    int64_t c2_layers = 0;
    int64_t c4_layers = 0;
    int64_t c128_layers = 0;
    for (const auto& partition : grouped_partitions_) {
      if (partition.is_sliding_window()) {
        continue;
      }
      const int64_t layers = static_cast<int64_t>(
          partition.find_component(CacheComponentRole::KEY)->layers.size());
      const int32_t ratio = partition.compression_ratio();
      if (ratio == 2) {
        c2_layers = layers;
      }
      if (ratio == 4) {
        c4_layers = layers;
      }
      if (ratio == 128) {
        c128_layers = layers;
      }
      int64_t bytes = block_size_ * head_dim * dtype_size;
      if (v41) {
        bytes += block_size_ * index_dim * dtype_size;
      } else if (ratio == 4) {
        bytes += block_size_ * (index_dim * cache_policy.index_dtype_size +
                                (cache_policy.has_indexer_cache_scale
                                     ? cache_policy.scale_dtype_size
                                     : 0));
      }
      grouped_block_bytes_.emplace(ratio, layers * bytes);
    }
    const int64_t plain = block_size_ * head_dim * dtype_size;
    const int64_t window_bytes =
        v41 ? num_layers_ * plain +
                  c2_layers * 2 * block_size_ * head_dim * sizeof(float)
            : num_layers_ * plain +
                  c4_layers * block_size_ * (4 * head_dim + 4 * index_dim) *
                      sizeof(float) +
                  c128_layers * block_size_ * head_dim * sizeof(float) * 2;
    grouped_block_bytes_.emplace(-1, window_bytes);
    return;
  }
  paged_partition_ = make_paged_partition(args, options, *this);
  if (!supports_recurrent_partition(args)) {
    return;
  }
  std::vector<CacheComponent> components;
  components.reserve(3);
  int32_t snapshots = 0;
  if (!linear_layers_.empty()) {
    CHECK_LE(linear_ssm_checkpoint_stride_,
             std::numeric_limits<int32_t>::max());
    snapshots = static_cast<int32_t>(linear_ssm_checkpoint_stride_);
    components.emplace_back(CacheComponent{CacheComponentRole::CONV,
                                           cache_scalar_type(options.dtype),
                                           linear_layers_});
    components.emplace_back(
        CacheComponent{CacheComponentRole::SSM,
                       cache_scalar_type(resolve_ssm_dtype(
                           args.mamba_ssm_dtype(), options.dtype)),
                       linear_layers_});
  }
  if (kpool_tail_len_ > 0 && !indexer_layers_.empty()) {
    CHECK_LE(kpool_tail_len_, std::numeric_limits<int32_t>::max());
    components.emplace_back(CacheComponent{CacheComponentRole::KPOOL_TAIL,
                                           cache_scalar_type(options.dtype),
                                           indexer_layers_});
  }
  if (!components.empty()) {
    recurrent_partition_.emplace(
        CachePartitionId{"", 1},
        1,
        snapshots,
        options.enable_prefix_cache,
        std::move(components),
        indexer_layers_.empty() ? 0 : static_cast<int32_t>(kpool_tail_len_));
  }
}

void ModelCacheLayout::initialize_storage_geometry(const ModelArgs& args) {
  tensor_layout_context_.linear_ssm_checkpoint_stride =
      linear_ssm_checkpoint_stride_;
  if (grouped_cache_) {
    return;
  }
  if (enable_mla_kv_cache_quant_) {
    const int64_t packed_width =
        mla_packed_c8_row_bytes(args.kv_lora_rank(), args.qk_rope_head_dim());
    key_block_shape_ = {block_size_, 1, packed_width};
    value_block_shape_ = key_block_shape_;
  } else if (enable_mla_) {
#if defined(USE_NPU)
    if (use_npu_nz_layout_) {
      constexpr int64_t kNzAlignment = 16;
      key_block_shape_ = {
          util::ceil_div<int64_t>(args.kv_lora_rank(),
                                  static_cast<int64_t>(kNzAlignment)),
          block_size_,
          kNzAlignment};
      if (args.qk_rope_head_dim() > 0) {
        value_block_shape_ = std::vector<int64_t>{
            util::ceil_div<int64_t>(args.qk_rope_head_dim(),
                                    static_cast<int64_t>(kNzAlignment)),
            block_size_,
            kNzAlignment};
      }
    } else
#endif
    {
      key_block_shape_ = {block_size_, 1, args.kv_lora_rank()};
      if (args.qk_rope_head_dim() > 0) {
        value_block_shape_ =
            std::vector<int64_t>{block_size_, 1, args.qk_rope_head_dim()};
      }
    }
  } else {
    key_block_shape_ = {
        block_size_, n_local_kv_heads_, get_kv_cache_storage_head_dim(args)};
    value_block_shape_ = key_block_shape_;
  }
  if (enable_indexer_cache_) {
    index_block_multiplier_ =
        Platform::supports_dsa_indexer_cache_sharding() ? kv_split_size_ : 1;
    const bool compressed =
        args.index_kpool_compress() &&
        kpool_layout_ == KPoolCacheLayout::COMPRESSED_WITH_TAIL;
    const int64_t tokens =
        compressed ? block_size_ / args.index_kpool() : block_size_;
    const int64_t width = args.index_kpool_compress() && !compressed
                              ? 2 * index_head_dim_ + 1
                              : index_head_dim_;
    if (compressed) {
      kpool_tail_state_shape_ =
          std::vector<int64_t>{2, kpool_tail_len_, index_head_dim_};
    }
    index_block_shape_ = std::vector<int64_t>{tokens, 1, width};
    tensor_layout_context_.index_block_capacity = tokens;
  }
  if (enable_linear_attention_) {
#if defined(USE_MUSA)
    conv_state_shape_ = std::vector<int64_t>{
        linear_key_head_dim_ * n_local_linear_k_heads_ * 2 +
            linear_value_head_dim_ * n_local_linear_v_heads_,
        linear_conv_state_len_};
    ssm_state_shape_ = std::vector<int64_t>{
        n_local_linear_v_heads_, linear_value_head_dim_, linear_key_head_dim_};
#else
    conv_state_shape_ = std::vector<int64_t>{
        linear_conv_state_len_,
        linear_key_head_dim_ *
            (n_local_linear_k_heads_ * 2 + n_local_linear_v_heads_)};
    ssm_state_shape_ = std::vector<int64_t>{
        n_local_linear_v_heads_, linear_key_head_dim_, linear_value_head_dim_};
#endif
  }
#if defined(USE_MLU) || defined(USE_ILU)
  std::swap(key_block_shape_[0], key_block_shape_[1]);
  if (value_block_shape_) {
    std::swap((*value_block_shape_)[0], (*value_block_shape_)[1]);
  }
  if (index_block_shape_) {
    std::swap((*index_block_shape_)[0], (*index_block_shape_)[1]);
  }
#endif
#if defined(USE_MLU) || defined(USE_DCU)
  if (enable_mla_) {
    key_block_shape_.back() = args.kv_lora_rank() + args.qk_rope_head_dim();
    value_block_shape_.reset();
  }
#endif
  if (index_block_shape_ && enable_indexer_cache_quant_) {
    index_scale_block_shape_ = *index_block_shape_;
    index_scale_block_shape_->pop_back();
  }
}

void ModelCacheLayout::initialize_costs(const ModelArgs& args,
                                        const CacheLayoutOptions& options) {
#if defined(USE_CUDA)
  if (options.kv_cache_dtype == "fp8_e4m3") {
    CHECK_EQ(options.kv_split_size, 1)
        << "Native FP8 KV requires local attention pages.";
    CHECK(options.dtype == torch::kBFloat16 ||
          options.dtype == torch::kFloat16);
    CHECK(!args.enable_mla() && args.index_n_heads() == 0)
        << "Native CUDA KV formats require standard full attention.";
    CHECK(args.head_dim() == 128 || args.head_dim() == 256);
    CHECK_EQ(get_kv_cache_storage_head_dim(args), args.head_dim())
        << "Native quantized KV does not support padded head dimensions.";
  }
#endif
  const int64_t dtype_size =
      static_cast<int64_t>(torch::elementSize(options.dtype));
  int64_t cache_dtype_size = dtype_size;
  if (options.kv_cache_dtype == "int8" ||
      options.kv_cache_dtype == "fp8_e4m3" ||
      options.kv_cache_dtype == "fp8_e5m2") {
    cache_dtype_size = 1;
  }
  if (args.enable_mla()) {
    if (enable_mla_kv_cache_quant_) {
      slot_size_ =
          mla_packed_c8_row_bytes(args.kv_lora_rank(), args.qk_rope_head_dim());
    } else {
#if defined(USE_NPU)
      if ((args.model_type() == "deepseek_v3" ||
           args.model_type() == "deepseek_v3_mtp") &&
          options.enable_prefix_cache) {
        constexpr int64_t kNzAlignment = 16;
        slot_size_ =
            cache_dtype_size *
            ((args.kv_lora_rank() + kNzAlignment - 1) / kNzAlignment +
             (args.qk_rope_head_dim() + kNzAlignment - 1) / kNzAlignment) *
            kNzAlignment;
      } else
#endif
      {
        slot_size_ =
            cache_dtype_size * (args.kv_lora_rank() + args.qk_rope_head_dim());
      }
    }
  } else {
    slot_size_ = 2 * cache_dtype_size * get_kv_cache_storage_head_dim(args) *
                 n_local_kv_heads_;
  }
  if (options.kv_cache_dtype != "auto" &&
      options.kv_cache_dtype != "fp8_e4m3" && !enable_mla_kv_cache_quant_) {
    scale_slot_size_ = args.enable_mla()
                           ? sizeof(float)
                           : 2 * sizeof(float) * n_local_kv_heads_;
  }
  const bool qwen_target = is_qwen3_5_target_model_type(args.model_type());
  // On A2/A3, Qwen GDN prefill uses the checkpoint stride to select BF16
  // gate rounding. Match the mixed engine's layout on the Prefill peer.
  const bool uses_speculative_layout =
      options.num_speculative_tokens > 0 && !options.is_draft_engine &&
      (options.instance_role == InstanceRole::PREFILL
           ? qwen_target && Platform::is_npu() && !Platform::is_ascend950()
           : qwen_target || is_glm5_next_target_model_type(args.model_type()));
  const int64_t verify_tokens =
      uses_speculative_layout ? options.num_speculative_tokens : 0;
  linear_conv_state_len_ = args.linear_conv_kernel_dim() - 1 + verify_tokens;
  linear_ssm_checkpoint_stride_ = verify_tokens + 1;
  if (args.linear_num_value_heads() > 0) {
    conv_row_bytes_ =
        dtype_size *
        (args.linear_key_head_dim() * n_local_linear_k_heads_ * 2 +
         args.linear_value_head_dim() * n_local_linear_v_heads_) *
        linear_conv_state_len_;
    ssm_row_bytes_ =
        resolve_ssm_dtype_size(args.mamba_ssm_dtype(), dtype_size) *
        n_local_linear_v_heads_ * args.linear_key_head_dim() *
        args.linear_value_head_dim();
    linear_slot_size_ =
        conv_row_bytes_ + ssm_row_bytes_ * linear_ssm_checkpoint_stride_;
  }
  if (args.index_n_heads() > 0) {
    const bool compressed =
        kpool_layout_ == KPoolCacheLayout::COMPRESSED_WITH_TAIL &&
        args.index_kpool_compress();
    const bool kpool = args.index_kpool_compress();
    if (kpool) {
      CHECK(!enable_indexer_cache_quant_)
          << "KPool cache layouts do not support indexer_cache_dtype=\"int8\".";
      CHECK_GT(args.index_kpool(), 0) << "KPool requires index_kpool > 0.";
    }
    const int64_t split = Platform::supports_dsa_indexer_cache_sharding()
                              ? options.kv_split_size
                              : 1;
    if (enable_indexer_cache_quant_) {
      index_slot_size_ =
          split * (sizeof(int8_t) * args.index_head_dim() + sizeof(float));
      index_block_bytes_ = index_slot_size_ * options.block_size;
    } else if (compressed) {
      const int64_t pool_bytes = split * dtype_size * args.index_head_dim();
      index_slot_size_ =
          (pool_bytes + args.index_kpool() - 1) / args.index_kpool();
      CHECK_EQ(options.block_size % args.index_kpool(), 0)
          << "Index cache block size must hold whole KPool pools.";
      index_block_bytes_ = options.block_size / args.index_kpool() * pool_bytes;
    } else {
      const int64_t width =
          kpool ? 2 * args.index_head_dim() + 1 : args.index_head_dim();
      index_slot_size_ = split * dtype_size * width;
      index_block_bytes_ = index_slot_size_ * options.block_size;
    }
  }
  if (args.index_kpool_compress() &&
      kpool_layout_ == KPoolCacheLayout::COMPRESSED_WITH_TAIL) {
    CHECK_EQ(options.dtype, torch::kBFloat16);
    CHECK_EQ(options.block_size % args.index_kpool(), 0);
    const int64_t window = uses_compressed_kpool_tail_cache(args)
                               ? options.num_speculative_tokens
                           : options.num_speculative_tokens > 0
                               ? 2 * (options.num_speculative_tokens + 1)
                               : 0;
    kpool_tail_len_ = args.index_kpool() + window;
    kpool_tail_slot_size_ = 2 * static_cast<int64_t>(sizeof(uint16_t)) *
                            kpool_tail_len_ * args.index_head_dim();
  }
}

CacheTensorLayoutContext ModelCacheLayout::tensor_layout_context(
    int32_t tp_rank,
    int32_t tp_size) const {
  CacheTensorLayoutContext result = tensor_layout_context_;
  result.tp_rank = tp_rank;
  result.tp_size = tp_size;
  return result;
}

int64_t ModelCacheLayout::grouped_block_bytes(
    const PagedCachePartition& partition) const {
  const int32_t key =
      partition.is_sliding_window() ? -1 : partition.compression_ratio();
  const auto it = grouped_block_bytes_.find(key);
  CHECK(it != grouped_block_bytes_.end());
  return it->second;
}

ModelCacheLayout ModelCacheLayout::with_kpool_tail_len(
    int64_t tail_tokens) const {
  CHECK_GT(kpool_tail_slot_size_, 0);
  CHECK_GT(tail_tokens, 0);
  CHECK_LE(tail_tokens, std::numeric_limits<int32_t>::max());
  ModelCacheLayout result = *this;
  result.kpool_tail_len_ = tail_tokens;
  result.kpool_tail_slot_size_ = 2 * static_cast<int64_t>(sizeof(uint16_t)) *
                                 tail_tokens * index_head_dim_;
  if (result.kpool_tail_state_shape_) {
    (*result.kpool_tail_state_shape_)[1] = tail_tokens;
  }
  if (result.recurrent_partition_) {
    const auto& partition = *result.recurrent_partition_;
    RecurrentCachePartition updated(partition.id(),
                                    partition.checkpoint_stride(),
                                    partition.ssm_snapshots_per_slot(),
                                    partition.enable_prefix_cache(),
                                    partition.components(),
                                    static_cast<int32_t>(tail_tokens));
    result.recurrent_partition_ = std::move(updated);
  }

  return result;
}

}  // namespace xllm
