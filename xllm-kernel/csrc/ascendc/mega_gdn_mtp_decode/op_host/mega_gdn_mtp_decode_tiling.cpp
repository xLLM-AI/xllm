#include "mega_gdn_mtp_decode_tiling.h"

#include <algorithm>
#include <array>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// This implementation include depends on the complete CANN host declarations.
// clang-format off
#include "mega_gdn_mtp_decode_tiling_a5.inc"
// clang-format on

namespace optiling {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kMinSequenceLength = 2;
constexpr int64_t kMaxSequenceLength = 17;
constexpr int64_t kMaxBatchSize = 32;
constexpr int64_t kMaxNumCacheSlots = 1024;
constexpr size_t kFlaSsmStateLayoutAttr = 0;

// Multi-concurrency kernel templates:
//   104 / 114 : FUSED_QK_GRP_S4  (AIV_ONLY, zero-sync, upfront multi-group
//   Conv+Norm+Gates, static S=4) 100 / 110 : FUSED_QK_GRP_DYN (AIV_ONLY,
//   zero-sync, dynamic S in [2,17], Fla / NonFla) 204 / 214 : HEAD_BALANCED_S4
//   (MIX_AIV_1_0, 1-shot SyncAll, per-V-head balanced, static S=4) 200 / 210 :
//   HEAD_BALANCED_DYN(MIX_AIV_1_0, 1-shot SyncAll, per-V-head balanced +
//   splitIndices)
constexpr uint64_t kKeyFusedS4Fla = 104;
constexpr uint64_t kKeyFusedS4NonFla = 114;
constexpr uint64_t kKeyFusedDynFla = 100;
constexpr uint64_t kKeyFusedDynNonFla = 110;
constexpr uint64_t kKeyBalS4Fla = 204;
constexpr uint64_t kKeyBalS4NonFla = 214;
constexpr uint64_t kKeyBalDynFla = 200;
constexpr uint64_t kKeyBalDynNonFla = 210;

enum InputIndex : size_t {
  kQkv = 0,
  kZ = 1,
  kB = 2,
  kA = 3,
  kConvWeight = 4,
  kConvState = 5,
  kALog = 6,
  kDtBias = 7,
  kSsmState = 8,
  kReadStateIndices = 9,
  kWriteStateIndices = 10,
  kNumAcceptedTokens = 11,
  kNormWeight = 12,
};

struct ShapeInfo {
  int64_t batch_size = 0;
  int64_t sequence_length = 0;
  int64_t conv_state_length = 0;
  int64_t num_k_heads = 0;
  int64_t num_v_heads = 0;
  int64_t state_index_width = 1;
};

bool IsSupportedHeadGeometry(int64_t num_k_heads, int64_t num_v_heads) {
  if (num_k_heads < 1 || num_k_heads > 16 ||
      (num_k_heads & (num_k_heads - 1)) != 0 ||
      num_v_heads % num_k_heads != 0) {
    return false;
  }
  const int64_t v_heads_per_k = num_v_heads / num_k_heads;
  return v_heads_per_k >= 1 && v_heads_per_k <= 4;
}

bool HasShape(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
  if (shape.GetDimNum() != dims.size()) {
    return false;
  }
  size_t index = 0;
  for (const int64_t dim : dims) {
    if (shape.GetDim(index++) != dim) {
      return false;
    }
  }
  return true;
}

ge::graphStatus GetShapeInfo(gert::TilingContext* context, ShapeInfo& info) {
  constexpr std::array<size_t, 13> kRequiredInputs = {kQkv,
                                                      kZ,
                                                      kB,
                                                      kA,
                                                      kConvWeight,
                                                      kConvState,
                                                      kALog,
                                                      kDtBias,
                                                      kSsmState,
                                                      kReadStateIndices,
                                                      kWriteStateIndices,
                                                      kNumAcceptedTokens,
                                                      kNormWeight};
  for (const size_t index : kRequiredInputs) {
    if (context->GetInputShape(index) == nullptr ||
        context->GetInputDesc(index) == nullptr) {
      return ge::GRAPH_FAILED;
    }
  }

  const gert::Shape& qkv = context->GetInputShape(kQkv)->GetStorageShape();
  const gert::Shape& z = context->GetInputShape(kZ)->GetStorageShape();
  const gert::Shape& b = context->GetInputShape(kB)->GetStorageShape();
  const gert::Shape& a = context->GetInputShape(kA)->GetStorageShape();
  const gert::Shape& conv_weight =
      context->GetInputShape(kConvWeight)->GetStorageShape();
  const gert::Shape& conv_state =
      context->GetInputShape(kConvState)->GetStorageShape();
  const gert::Shape& a_log = context->GetInputShape(kALog)->GetStorageShape();
  const gert::Shape& dt_bias =
      context->GetInputShape(kDtBias)->GetStorageShape();
  const gert::Shape& ssm_state =
      context->GetInputShape(kSsmState)->GetStorageShape();
  const gert::Shape& read_indices =
      context->GetInputShape(kReadStateIndices)->GetStorageShape();
  const gert::Shape& write_indices =
      context->GetInputShape(kWriteStateIndices)->GetStorageShape();
  const gert::Shape& accepted =
      context->GetInputShape(kNumAcceptedTokens)->GetStorageShape();
  const gert::Shape& norm_weight =
      context->GetInputShape(kNormWeight)->GetStorageShape();

  if (qkv.GetDimNum() != 3 || z.GetDimNum() != 4 || b.GetDimNum() != 3 ||
      a.GetDimNum() != 3 || conv_weight.GetDimNum() != 2 ||
      conv_state.GetDimNum() != 3 || a_log.GetDimNum() != 1 ||
      dt_bias.GetDimNum() != 1 || ssm_state.GetDimNum() != 4 ||
      accepted.GetDimNum() != 1 || norm_weight.GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }

  info.batch_size = qkv.GetDim(0);
  info.state_index_width = read_indices.GetDimNum() == 2 ? 2 : 1;
  const bool split_indices = info.state_index_width == 2;
  const bool valid_indices =
      split_indices ? HasShape(read_indices, {info.batch_size, 2}) &&
                          HasShape(write_indices, {info.batch_size, 2})
                    : HasShape(read_indices, {info.batch_size}) &&
                          HasShape(write_indices, {info.batch_size});
  info.sequence_length = qkv.GetDim(1);
  const int64_t conv_dim = qkv.GetDim(2);
  info.conv_state_length = info.sequence_length + 2;
  info.num_v_heads = z.GetDim(2);
  const int64_t qk_width = conv_dim - info.num_v_heads * kHeadDim;

  if (info.batch_size < 1 || info.batch_size > kMaxBatchSize ||
      info.sequence_length < kMinSequenceLength ||
      info.sequence_length > kMaxSequenceLength || conv_dim <= 0 ||
      conv_dim % kHeadDim != 0 || qk_width <= 0 ||
      qk_width % (2 * kHeadDim) != 0 ||
      !HasShape(z,
                {info.batch_size,
                 info.sequence_length,
                 info.num_v_heads,
                 kHeadDim}) ||
      !HasShape(b, {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !HasShape(a, {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !HasShape(conv_weight, {4, conv_dim}) || conv_state.GetDim(0) < 1 ||
      (!split_indices && conv_state.GetDim(0) > kMaxNumCacheSlots) ||
      !HasShape(conv_state,
                {conv_state.GetDim(0), info.conv_state_length, conv_dim}) ||
      !HasShape(a_log, {info.num_v_heads}) ||
      !HasShape(dt_bias, {info.num_v_heads}) ||
      !HasShape(ssm_state,
                {split_indices ? ssm_state.GetDim(0)
                               : conv_state.GetDim(0) * info.sequence_length,
                 info.num_v_heads,
                 kHeadDim,
                 kHeadDim}) ||
      !valid_indices || ssm_state.GetDim(0) < 1 ||
      !HasShape(accepted, {info.batch_size}) ||
      !HasShape(norm_weight, {kHeadDim})) {
    return ge::GRAPH_FAILED;
  }

  info.num_k_heads = qk_width / (2 * kHeadDim);
  if (!IsSupportedHeadGeometry(info.num_k_heads, info.num_v_heads)) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus MegaGdnMtpDecodeTiling(gert::TilingContext* context) {
  if (platform_ascendc::PlatformAscendC(context->GetPlatformInfo())
          .GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
    return gdn_a5_backend::optiling::MegaGdnMtpDecodeTiling(context);
  }

  ShapeInfo info;
  if (GetShapeInfo(context, info) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  const auto* attrs = context->GetAttrs();
  const bool* fla_ptr =
      attrs == nullptr ? nullptr
                       : attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  if (fla_ptr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const bool is_fla = *fla_ptr;

  const ge::DataType ssm_dtype =
      context->GetInputDesc(kSsmState)->GetDataType();
  const auto* ssm_out_desc = context->GetOutputDesc(2);
  if (ssm_out_desc != nullptr && ssm_out_desc->GetDataType() != ssm_dtype) {
    return ge::GRAPH_FAILED;
  }
  uint64_t state_key_offset = 0;
  if (ssm_dtype == ge::DT_FLOAT) {
    state_key_offset = 0;
  } else if (ssm_dtype == ge::DT_FLOAT16) {
    state_key_offset = 10000;
  } else if (ssm_dtype == ge::DT_BF16) {
    state_key_offset = 20000;
  } else {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t aiv_cores = platform.GetCoreNumAiv();
  if (aiv_cores == 0) {
    return ge::GRAPH_FAILED;
  }
  const uint32_t qk_groups =
      static_cast<uint32_t>(info.batch_size * info.num_k_heads);
  const uint32_t total_heads =
      static_cast<uint32_t>(info.batch_size * info.num_v_heads);
  const uint32_t ratio =
      static_cast<uint32_t>(info.num_v_heads / info.num_k_heads);

  const uint32_t grp_cap = std::min(qk_groups, aiv_cores);
  const uint32_t max_grps = (qk_groups + grp_cap - 1) / grp_cap;
  // Tighten active cores when qk_groups divides evenly by max_grps (e.g.,
  // 64/2=32 on 48 or 40 AIV) so all active cores do uniform work with less
  // contention.
  const uint32_t grp_blocks =
      (qk_groups % max_grps == 0) ? (qk_groups / max_grps) : grp_cap;
  const uint32_t max_heads_grp = max_grps * ratio;

  const uint32_t bal_blocks = std::min(total_heads, aiv_cores);
  const uint32_t max_heads_bal = (total_heads + bal_blocks - 1) / bal_blocks;

  const bool split_indices = (info.state_index_width == 2);
  // In FP32, when 0-SyncAll distributes qk_groups evenly across >= 32 active
  // cores (high HBM saturation, e.g. B=8 -> 32c on 48-AIV), saving just 1 head
  // via V-head balancing is offset by SyncAll + convOut GM roundtrip.
  const bool fp32_even_grp_prefers_nosync =
      (state_key_offset == 0) && (grp_blocks < grp_cap) && (grp_blocks >= 32) &&
      (max_heads_bal + 1 == max_heads_grp) && (max_heads_grp >= 4) &&
      (max_heads_grp <= 6);
  const bool use_head_balanced =
      split_indices ||
      ((max_heads_bal < max_heads_grp) && !fp32_even_grp_prefers_nosync);
  const bool is_s4 = (info.sequence_length == 4);

  uint64_t tiling_key = 0;
  uint32_t block_dim = 0;
  if (use_head_balanced) {
    if (is_s4 && !split_indices) {
      tiling_key = is_fla ? kKeyBalS4Fla : kKeyBalS4NonFla;
    } else {
      tiling_key = is_fla ? kKeyBalDynFla : kKeyBalDynNonFla;
    }
    block_dim = bal_blocks;
  } else {
    if (is_s4) {
      tiling_key = is_fla ? kKeyFusedS4Fla : kKeyFusedS4NonFla;
    } else {
      tiling_key = is_fla ? kKeyFusedDynFla : kKeyFusedDynNonFla;
    }
    block_dim = grp_blocks;
  }

  if (block_dim == 0) {
    return ge::GRAPH_FAILED;
  }

  MegaGdnMtpDecodeTilingData tiling;
  tiling.set_batch_size(info.batch_size);
  tiling.set_sequence_length(info.sequence_length);
  tiling.set_num_k_heads(info.num_k_heads);
  tiling.set_num_v_heads(info.num_v_heads);
  tiling.set_state_index_width(info.state_index_width);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  context->SetTilingKey(state_key_offset + tiling_key);
  context->SetBlockDim(block_dim);
  if (use_head_balanced) {
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }

  size_t* workspace_sizes = context->GetWorkspaceSizes(1);
  workspace_sizes[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmKernelMegaGdnMtpDecode).Tiling(MegaGdnMtpDecodeTiling);

}  // namespace optiling
