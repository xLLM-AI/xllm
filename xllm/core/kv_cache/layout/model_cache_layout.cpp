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

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/layout/deepseek_v4_cache_policy.h"
#include "core/kv_cache/layout/kpool_cache_policy.h"
#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/platform/platform.h"
#include "core/util/tensor_helper.h"
#include "core/util/tensor_options.h"
#include "util/utils.h"

namespace xllm {
namespace {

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

BlockType grouped_pool(const PagedCachePartition& partition) {
  if (partition.is_sliding_window()) {
    return BlockType::SWA;
  }
  switch (partition.compression_ratio()) {
    case 1:
      return BlockType::C1;
    case 2:
      return BlockType::C2;
    case 4:
      return BlockType::C4;
    case 128:
      return BlockType::C128;
    default:
      LOG(FATAL) << "Unsupported compressed cache ratio";
  }
  return BlockType::SWA;
}

std::optional<PagedCachePartition> make_paged_partition(
    const ModelArgs& model_args,
    const CacheLayoutOptions& options,
    const ModelCacheLayout& layout) {
  const auto& model_type = model_args.model_type();
  if (is_deepseek_v4_family(model_type) ||
      (model_args.index_kpool_compress() && !is_glm5_next_family(model_type) &&
       model_type != "glm5_next_text") ||
      (has_linear_attention_layers(model_args) &&
       !supports_recurrent_partition(model_type))) {
    return std::nullopt;
  }
  const auto& layers = layout.full_layers();
  if (layers.empty()) {
    return std::nullopt;
  }
  const bool packed_mla = layout.enable_mla_kv_cache_quant();
  const bool separate_kv_scales = layout.enable_kv_cache_quant() && !packed_mla;
  const CacheScalarType kv_dtype = cache_scalar_type(layout.kv_dtype());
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
    components.emplace_back(
        CacheComponent{CacheComponentRole::KEY, kv_dtype, layers});
    components.emplace_back(
        CacheComponent{CacheComponentRole::VALUE, kv_dtype, layers});
  }
  if (separate_kv_scales) {
    components.emplace_back(CacheComponent{
        CacheComponentRole::KEY_SCALE, CacheScalarType::FLOAT32, layers});
    if (layout.find_standard_row(KVCacheTensorRole::VALUE_SCALE)) {
      components.emplace_back(CacheComponent{
          CacheComponentRole::VALUE_SCALE, CacheScalarType::FLOAT32, layers});
    }
  }
  if (model_args.index_n_heads() > 0) {
    auto index_layers = layout.indexer_layers();
    if (!index_layers.empty()) {
      const CacheScalarType index_dtype =
          cache_scalar_type(layout.index_dtype());
      components.emplace_back(
          CacheComponent{CacheComponentRole::INDEX, index_dtype, index_layers});
      // Packed KPool rows retain gate scores and validity with the keys.
      // Compressed history keeps only pooled keys; its unfinished pool lives
      // in the recurrent tail.
      if (model_args.index_kpool_compress() &&
          layout.kpool_layout() == KPoolCacheLayout::PACKED) {
        components.emplace_back(CacheComponent{
            CacheComponentRole::INDEX_GATE, index_dtype, index_layers});
        components.emplace_back(CacheComponent{
            CacheComponentRole::INDEX_VALID, index_dtype, index_layers});
      }
      if (layout.enable_indexer_cache_quant()) {
        components.emplace_back(
            CacheComponent{CacheComponentRole::INDEX_SCALE,
                           cache_scalar_type(layout.index_scale_dtype()),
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
          is_v41 ? cache_scalar_type(layout.index_dtype())
                 : cache_scalar_type(cache_policy.index_dtype);
      components.emplace_back(
          CacheComponent{CacheComponentRole::INDEX, index_dtype, owned});
    }
    if (quantized_v41_index ||
        (!is_v41 && ratio == 4 && cache_policy.has_indexer_cache_scale)) {
      components.emplace_back(
          CacheComponent{CacheComponentRole::INDEX_SCALE,
                         is_v41 ? cache_scalar_type(layout.index_scale_dtype())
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
  const auto& enabled = args.indexer_enabled_layers();
  if (!enabled.empty()) {
    return std::vector<bool>(enabled.begin(), enabled.end());
  }
  return layer::get_dsa_indexer_layer_mask(args);
}

ModelCacheLayout::ModelCacheLayout(const ModelArgs& args,
                                   const CacheLayoutOptions& options)
    : ModelCacheLayout(args,
                       options,
                       /*geometry_only=*/false) {}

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
      kv_dtype_(options.dtype),
      index_dtype_(options.dtype),
#if defined(USE_NPU)
      index_scale_dtype_(torch::kFloat16),
#else
      index_scale_dtype_(torch::kFloat32),
#endif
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
      budget_sliding_window_(args.sliding_window()),
      linear_ssm_checkpoint_stride_(
          options.linear_ssm_checkpoint_stride.value_or(1)) {
  KVCacheConfig::validate_dtype(options.kv_cache_dtype);
  CHECK_GT(options.world_size, 0) << "world_size must be positive";
#if defined(USE_NPU)
  use_npu_nz_layout_ = options.use_npu_nz_layout;
#endif
  n_local_kv_heads_ = options.n_local_kv_heads.value_or(std::max<int64_t>(
      1, args.n_kv_heads().value_or(args.n_heads()) / options.world_size));
  const bool has_linear_heads =
      enable_linear_attention_ && args.linear_num_value_heads() > 0;
  n_local_linear_k_heads_ = options.n_local_linear_k_heads.value_or(
      has_linear_heads
          ? std::max<int64_t>(1,
                              args.linear_num_key_heads() / options.world_size)
          : 0);
  n_local_linear_v_heads_ = options.n_local_linear_v_heads.value_or(
      has_linear_heads
          ? std::max<int64_t>(
                1, args.linear_num_value_heads() / options.world_size)
          : 0);
  if (!geometry_only) {
    CHECK_GT(num_layers_, 0);
    CHECK_LE(num_layers_, std::numeric_limits<int32_t>::max());
  }
  full_layers_.reserve(static_cast<size_t>(num_layers_));
  linear_layers_.reserve(static_cast<size_t>(num_layers_));
  indexer_layers_.reserve(static_cast<size_t>(num_layers_));
  indexer_cache_enabled_layers_ = resolve_indexer_cache_enabled_layers(args);
  const auto& indexer_mask = indexer_cache_enabled_layers_;
  for (int32_t layer = 0; layer < num_layers_; ++layer) {
    if (is_linear_attention_layer(args, layer)) {
      linear_layers_.emplace_back(layer);
      continue;
    }
    full_layers_.emplace_back(layer);
    if (args.index_n_heads() > 0 &&
        (indexer_mask.empty() || indexer_mask[static_cast<size_t>(layer)])) {
      indexer_layers_.emplace_back(layer);
    }
  }
  tensor_layout_context_.block_token_capacity =
      std::max(block_size_, int64_t{0});
  tensor_layout_context_.kv_head_count =
      args.n_kv_heads().value_or(args.n_heads());
  tensor_layout_context_.index_head_count = args.index_n_heads();
  tensor_layout_context_.linear_key_head_count = args.linear_num_key_heads();
  tensor_layout_context_.linear_value_head_count =
      args.linear_num_value_heads();
  tensor_layout_context_.linear_key_head_dim = linear_key_head_dim_;
  tensor_layout_context_.linear_value_head_dim = linear_value_head_dim_;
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
  enable_indexer_cache_quant_ =
      options.indexer_cache_dtype == "int8" ||
      (options.indexer_cache_dtype == "auto" &&
       args.model_type() == "deepseek_v41" && Platform::is_ascend_a3());
  if (enable_indexer_cache_quant_) {
    index_dtype_ = torch::kChar;
  }
  if (grouped_kv_reuse_) {
    // C1/C2 indices carry FP16 scales on every backend.
    index_scale_dtype_ = torch::kFloat16;
  }
  if (options.kv_cache_dtype == "fp8_e4m3") {
    full_kv_dtype_ = CacheScalarType::FLOAT8_E4M3FN;
#if defined(USE_CUDA)
    CHECK_EQ(options.kv_split_size, 1)
        << "Native FP8 KV requires local attention pages.";
    CHECK(options.dtype == torch::kBFloat16 ||
          options.dtype == torch::kFloat16);
    CHECK(!args.enable_mla() && args.index_n_heads() == 0)
        << "Native CUDA KV formats require standard full attention.";
    CHECK(args.head_dim() == 128 || args.head_dim() == 256);
#endif
  }
  if (enable_kv_cache_quant_ || enable_mla_kv_cache_quant_) {
    kv_dtype_ = torch::kChar;
  } else if (full_kv_dtype_) {
    kv_dtype_ = torch::kFloat8_e4m3fn;
  }
  kpool_layout_ = options.kpool_layout.value_or(
      Platform::is_npu() ? (uses_compressed_kpool_tail_cache(args)
                                ? KPoolCacheLayout::COMPRESSED_WITH_TAIL
                                : KPoolCacheLayout::PACKED)
                         : default_kpool_layout());
  const bool compressed_kpool =
      enable_kpool_cache_ &&
      kpool_layout_ == KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  if (enable_kpool_cache_ && (enable_indexer_cache_ || compressed_kpool)) {
    CHECK(!enable_indexer_cache_quant_)
        << "KPool cache layouts do not support indexer_cache_dtype=\"int8\".";
    CHECK_GT(args.index_kpool(), 0) << "KPool requires index_kpool > 0.";
    if (compressed_kpool) {
      CHECK_EQ(block_size_ % args.index_kpool(), 0)
          << "Index cache block size must hold whole KPool pools.";
      CHECK_EQ(dtype_, torch::kBFloat16);
    }
  }
  if (geometry_only) {
    linear_conv_state_len_ = options.linear_conv_state_len.value_or(
        args.linear_conv_kernel_dim() - 1);
    kpool_tail_len_ = std::max<int64_t>(args.index_kpool(),
                                        options.kpool_tail_len.value_or(0));
    // Storage shapes historically resolve state heads from topology even when
    // no typed recurrent partition has been introduced for the model.
    n_local_linear_k_heads_ =
        std::max<int64_t>(1, args.linear_num_key_heads() / options.world_size);
    n_local_linear_v_heads_ = std::max<int64_t>(
        1, args.linear_num_value_heads() / options.world_size);
  } else {
    initialize_state_lengths(args, options);
  }
  tensor_layout_context_.linear_ssm_checkpoint_stride =
      linear_ssm_checkpoint_stride_;
  if (grouped_cache_) {
    // The legacy shape adapter can receive only a model type and pool counts.
    if (geometry_only && (full_layers_.empty() || block_size_ == 0)) {
      return;
    }
    for (const int32_t ratio : args.compress_ratios()) {
      if (ratio > 1) {
        prefix_checkpoint_ratio_ = std::max(prefix_checkpoint_ratio_, ratio);
      }
    }
    grouped_partitions_ = make_grouped_partitions(args, options, *this);
    initialize_grouped_rows();
    return;
  }
  initialize_allocation_rows(args);
  if (geometry_only) {
    return;
  }
  initialize_costs();
  paged_partition_ = make_paged_partition(args, options, *this);
  if (!supports_recurrent_partition(args.model_type())) {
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
    components.emplace_back(CacheComponent{CacheComponentRole::SSM,
                                           cache_scalar_type(ssm_dtype_),
                                           linear_layers_});
  }
  if (kpool_tail_len_ > 0 && !indexer_layers_.empty()) {
    CHECK_LE(kpool_tail_len_, std::numeric_limits<int32_t>::max());
    components.emplace_back(CacheComponent{CacheComponentRole::KPOOL_TAIL,
                                           cache_scalar_type(torch::kBFloat16),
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

void ModelCacheLayout::initialize_allocation_rows(const ModelArgs& args) {
  using Role = KVCacheTensorRole;
  using Shape = std::vector<int64_t>;
  auto block_shape = [&](int64_t tokens, int64_t heads, int64_t width) {
    return tensor_layout_context_.head_major_layout
               ? Shape{heads, tokens, width}
               : Shape{tokens, heads, width};
  };
  auto add_kv =
      [&](Role role, Shape shape, CachePacking packing = CachePacking::PLAIN) {
        allocation_rows_.emplace_back(BlockType::KV,
                                      role,
                                      full_layers_,
                                      shape,
                                      kv_dtype_,
                                      /*rows_per_unit=*/1,
                                      packing);
        if (enable_kv_cache_quant_) {
          shape.pop_back();
          const Role scale =
              role == Role::KEY ? Role::KEY_SCALE : Role::VALUE_SCALE;
          allocation_rows_.emplace_back(BlockType::KV,
                                        scale,
                                        full_layers_,
                                        std::move(shape),
                                        torch::kFloat32);
        }
      };

  if (!enable_mla_) {
    add_kv(Role::KEY, block_shape(block_size_, n_local_kv_heads_, head_dim_));
    add_kv(Role::VALUE, block_shape(block_size_, n_local_kv_heads_, head_dim_));
  } else if (enable_mla_kv_cache_quant_) {
    const int64_t width =
        mla_packed_c8_row_bytes(args.kv_lora_rank(), args.qk_rope_head_dim());
    allocation_rows_.emplace_back(
        BlockType::KV,
        Role::KEY,
        full_layers_,
        block_shape(block_size_, 1, width),
        kv_dtype_,
        /*rows_per_unit=*/1,
        CachePacking::MLA_C8,
        std::vector<CacheTensorView>{{Role::VALUE, 0, width}});
  } else {
#if defined(USE_MLU) || defined(USE_DCU)
    add_kv(Role::KEY,
           block_shape(
               block_size_, 1, args.kv_lora_rank() + args.qk_rope_head_dim()),
           CachePacking::MLA_CONCAT);
#else
    auto add_mla = [&](Role role, int64_t width) {
      if (use_npu_nz_layout_) {
        constexpr int64_t kNzAlignment = 16;
        add_kv(role,
               {util::ceil_div<int64_t>(width, kNzAlignment),
                block_size_,
                kNzAlignment},
               CachePacking::NZ);
      } else {
        add_kv(role, block_shape(block_size_, 1, width));
      }
    };
    add_mla(Role::KEY, args.kv_lora_rank());
    if (args.qk_rope_head_dim() > 0) {
      add_mla(Role::VALUE, args.qk_rope_head_dim());
    }
#endif
  }
  if (enable_indexer_cache_) {
    const int64_t multiplier =
        Platform::supports_dsa_indexer_cache_sharding() ? kv_split_size_ : 1;
    const bool compressed =
        enable_kpool_cache_ &&
        kpool_layout_ == KPoolCacheLayout::COMPRESSED_WITH_TAIL;
    const bool packed = enable_kpool_cache_ && !compressed;
    const int64_t tokens =
        compressed ? block_size_ / args.index_kpool() : block_size_;
    tensor_layout_context_.index_block_capacity = tokens;
    Shape shape = block_shape(
        tokens, 1, packed ? 2 * index_head_dim_ + 1 : index_head_dim_);
    allocation_rows_.emplace_back(
        BlockType::KV,
        Role::INDEX,
        indexer_layers_,
        shape,
        index_dtype_,
        multiplier,
        packed ? CachePacking::KPOOL : CachePacking::PLAIN);
    if (enable_indexer_cache_quant_) {
      shape.pop_back();
      allocation_rows_.emplace_back(BlockType::KV,
                                    Role::INDEX_SCALE,
                                    indexer_layers_,
                                    std::move(shape),
                                    index_scale_dtype_,
                                    multiplier);
    }
    if (compressed) {
      allocation_rows_.emplace_back(BlockType::LINEAR,
                                    Role::KPOOL_TAIL,
                                    indexer_layers_,
                                    Shape{2, kpool_tail_len_, index_head_dim_},
                                    torch::kBFloat16);
    }
  }
  if (enable_linear_attention_) {
    const int64_t conv_width =
        linear_key_head_dim_ * n_local_linear_k_heads_ * 2 +
        linear_value_head_dim_ * n_local_linear_v_heads_;
    Shape conv{linear_conv_state_len_, conv_width};
    Shape ssm{
        n_local_linear_v_heads_, linear_key_head_dim_, linear_value_head_dim_};
#if defined(USE_MUSA)
    std::swap(conv[0], conv[1]);
#endif
#if defined(USE_MUSA) || defined(USE_MLU)
    std::swap(ssm[1], ssm[2]);
#endif
    allocation_rows_.emplace_back(
        BlockType::LINEAR, Role::CONV, linear_layers_, std::move(conv), dtype_);
    allocation_rows_.emplace_back(BlockType::LINEAR,
                                  Role::SSM,
                                  linear_layers_,
                                  std::move(ssm),
                                  ssm_dtype_,
                                  linear_ssm_checkpoint_stride_);
  }
}

void ModelCacheLayout::initialize_grouped_rows() {
  using Role = KVCacheTensorRole;
  using Shape = std::vector<int64_t>;
  const auto policy = get_dsv4_cache_policy(dtype_);
  const int64_t index_dim = std::max<int64_t>(index_head_dim_, 1);
  auto block_shape = [&](int64_t width) {
#if defined(USE_MLU)
    return Shape{1, block_size_, width};
#else
    return Shape{block_size_, 1, width};
#endif
  };
  for (const auto& partition : grouped_partitions_) {
    const auto& layers =
        partition.find_component(CacheComponentRole::KEY)->layers;
    const BlockType pool = grouped_pool(partition);
    allocation_rows_.emplace_back(
        pool,
        pool == BlockType::SWA ? Role::WINDOW : Role::KEY,
        layers,
        block_shape(head_dim_),
        dtype_);
    if (partition.find_component(CacheComponentRole::INDEX)) {
      allocation_rows_.emplace_back(
          pool,
          Role::INDEX,
          layers,
          block_shape(index_dim),
          grouped_kv_reuse_ ? index_dtype_ : policy.index_dtype);
    }
    if (partition.find_component(CacheComponentRole::INDEX_SCALE)) {
      allocation_rows_.emplace_back(
          pool,
          Role::INDEX_SCALE,
          layers,
          Shape{block_size_, 1},
          grouped_kv_reuse_ ? index_scale_dtype_ : policy.scale_dtype);
    }
    // The history partition identifies owners and widths. Accumulators
    // themselves grow with the window, even for C128 history.
    auto add_states = [&](Role kv, Role score, int64_t width) {
#if defined(USE_MLU)
      if (!grouped_kv_reuse_) {
        const Role merged = kv == Role::KV_STATE ? Role::COMPRESS_STATE
                                                 : Role::COMPRESS_INDEX_STATE;
        allocation_rows_.emplace_back(
            BlockType::SWA,
            merged,
            layers,
            Shape{block_size_, 2 * width},
            torch::kFloat32,
            /*rows_per_unit=*/1,
            CachePacking::MERGED_STATE,
            std::vector<CacheTensorView>{{kv, 0, width},
                                         {score, width, width}});
        return;
      }
#endif
      for (const Role role : {kv, score}) {
        allocation_rows_.emplace_back(BlockType::SWA,
                                      role,
                                      layers,
                                      Shape{block_size_, width},
                                      torch::kFloat32);
      }
    };
    if (pool == BlockType::C4) {
      add_states(Role::KV_STATE, Role::SCORE_STATE, 2 * head_dim_);
      add_states(Role::INDEX_KV_STATE, Role::INDEX_SCORE_STATE, 2 * index_dim);
    } else if (pool == BlockType::C2 || pool == BlockType::C128) {
      add_states(Role::KV_STATE, Role::SCORE_STATE, head_dim_);
    }
  }
}

void ModelCacheLayout::initialize_state_lengths(
    const ModelArgs& args,
    const CacheLayoutOptions& options) {
  linear_conv_state_len_ =
      args.linear_conv_kernel_dim() - 2 + linear_ssm_checkpoint_stride_;
  if (args.index_kpool_compress() &&
      kpool_layout_ == KPoolCacheLayout::COMPRESSED_WITH_TAIL) {
    const int64_t window = uses_compressed_kpool_tail_cache(args)
                               ? options.num_speculative_tokens
                           : options.num_speculative_tokens > 0
                               ? 2 * (options.num_speculative_tokens + 1)
                               : 0;
    kpool_tail_len_ = args.index_kpool() + window;
  }
}

// Preserve per-layer metrics for capacity consumers. Budgeting uses the
// exact unit bytes, including any fractional per-token cost of pooled keys.
void ModelCacheLayout::initialize_costs() {
  using Role = KVCacheTensorRole;
  for (const auto& row : allocation_rows_) {
    const int64_t bytes = row.bytes_per_unit();
    switch (row.role()) {
      case Role::KEY:
      case Role::VALUE:
        slot_size_ += bytes;
        break;
      case Role::KEY_SCALE:
      case Role::VALUE_SCALE:
        scale_slot_size_ += bytes;
        break;
      case Role::INDEX:
      case Role::INDEX_SCALE:
        index_block_bytes_ += bytes;
        break;
      case Role::CONV:
        conv_row_bytes_ = row.row_stride_bytes();
        linear_slot_size_ += bytes;
        break;
      case Role::SSM:
        ssm_row_bytes_ = row.row_stride_bytes();
        linear_slot_size_ += bytes;
        break;
      case Role::KPOOL_TAIL:
        kpool_tail_slot_size_ = bytes;
        break;
      default:
        break;
    }
  }
  if (block_size_ > 0) {
    slot_size_ /= block_size_;
    scale_slot_size_ /= block_size_;
    index_slot_size_ = util::ceil_div<int64_t>(index_block_bytes_, block_size_);
  }
}

const CacheAllocationRow* ModelCacheLayout::find_standard_row(
    KVCacheTensorRole role) const {
  for (const auto& row : allocation_rows_) {
    if (row.role() == role &&
        (row.pool() == BlockType::KV || row.pool() == BlockType::LINEAR)) {
      return &row;
    }
  }
  return nullptr;
}

int64_t ModelCacheLayout::bytes_per_unit(BlockType pool) const {
  int64_t bytes = 0;
  for (const auto& row : allocation_rows_) {
    if (row.pool() == pool) {
      bytes += row.bytes_per_unit() * static_cast<int64_t>(row.layers().size());
    }
  }
  return bytes;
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
  return bytes_per_unit(grouped_pool(partition));
}

}  // namespace xllm
