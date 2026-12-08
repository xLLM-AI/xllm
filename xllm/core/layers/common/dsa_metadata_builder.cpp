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

#include "dsa_metadata_builder.h"

#include <algorithm>

#include "attention_metadata.h"
#include "attention_metadata_builder.h"
#include "core/common/constants.h"
#include "core/framework/model/seq_lens.h"
#include "dsa_metadata.h"
#include "framework/model/model_params.h"

namespace xllm::layer {

namespace {

torch::Device infer_metadata_device(const ModelParams& params,
                                    const torch::Tensor& positions) {
  if (positions.defined()) {
    return positions.device();
  }
  if (params.attention.device.kv_seq_lens.defined()) {
    return params.attention.device.kv_seq_lens.device();
  }
  if (params.attention.device.q_seq_lens.defined()) {
    return params.attention.device.q_seq_lens.device();
  }
  if (params.attention.device.new_cache_slots.defined()) {
    return params.attention.device.new_cache_slots.device();
  }
  if (params.attention.device.block_tables.defined()) {
    return params.attention.device.block_tables.device();
  }
  return torch::Device(torch::kCPU);
}

torch::Tensor pad_block_table(const torch::Tensor& block_table,
                              int32_t target_rows,
                              int32_t target_cols) {
  if (block_table.size(/*dim=*/0) >= target_rows &&
      block_table.size(/*dim=*/1) >= target_cols) {
    return block_table;
  }

  const int64_t rows = std::max<int64_t>(target_rows, block_table.size(0));
  const int64_t cols = std::max<int64_t>(target_cols, block_table.size(1));
  auto padded = torch::full({rows, cols}, kPadSlotId, block_table.options());
  padded.slice(/*dim=*/0, /*start=*/0, /*end=*/block_table.size(0))
      .slice(/*dim=*/1, /*start=*/0, /*end=*/block_table.size(1))
      .copy_(block_table);
  return padded;
}

}  // namespace

AttentionMetadata DSAMetadataBuilder::build(
    const ModelParams& params,
    const torch::Tensor& positions,
    const std::vector<std::vector<DSACacheInfo>>& caches_info,
    const std::vector<DSAGroupInfo>& group_infos) {
  AttentionMetadata attn_metadata =
      AttentionMetadataBuilder::build(params,
                                      /*enable_mla=*/false,
                                      /*attn_mask=*/{},
                                      infer_metadata_device(params, positions));

  attn_metadata.dsa_metadata = std::make_shared<DSAMetadata>();
  build_dsa_fields(
      params, positions, caches_info, group_infos, *attn_metadata.dsa_metadata);

  return attn_metadata;
}

void DSAMetadataBuilder::build_dsa_fields(
    const ModelParams& params,
    const torch::Tensor& positions,
    const std::vector<std::vector<DSACacheInfo>>& caches_info,
    const std::vector<DSAGroupInfo>& group_infos,
    DSAMetadata& dsa) {
  const int32_t batch_size =
      static_cast<int32_t>(params.attention.host.kv_seq_lens.size());
  std::vector<int32_t> q_lens_vec;

  dsa.input_positions = positions;
  const bool is_acl_graph = params.enable_graph;
  dsa.is_acl_graph = is_acl_graph;
  const auto& host_lens = params.attention.host;
  const auto int_options =
      torch::dtype(/*dtype=*/torch::kInt32).device(/*device=*/torch::kCPU);
  const auto kv_lens = torch::tensor(host_lens.kv_seq_lens, int_options);
  dsa.seq_lens = kv_lens;
  dsa.actual_seq_lengths_kv = kv_lens;

  torch::Tensor q_lens;
  if (!host_lens.q_seq_lens.empty()) {
    CHECK_EQ(static_cast<int64_t>(host_lens.q_seq_lens.size()), batch_size);
    q_lens_vec = host_lens.q_seq_lens;
    q_lens = torch::tensor(q_lens_vec, int_options);
  } else if (params.meta.batch_forward_type.is_prefill() ||
             (params.meta.batch_forward_type.is_chunked_prefill() &&
              params.meta.q_max_seq_len == 0)) {
    q_lens_vec = host_lens.kv_seq_lens;
    q_lens = kv_lens;
  } else {
    const int32_t query_width = std::max(params.meta.q_max_seq_len, /*b=*/1);
    q_lens_vec.assign(batch_size, query_width);
    q_lens = torch::full(/*size=*/{batch_size}, query_width, int_options);
  }
  dsa.actual_seq_lengths_query = util::make_query_start_loc(q_lens);
  dsa.seq_lens_q = q_lens;
  if (kv_lens.numel() > 0) {
    dsa.kv_cu_seq_lens = util::make_query_start_loc(kv_lens);
  }
  dsa.max_query_len =
      std::max<int64_t>(params.meta.q_max_seq_len, util::max_len(q_lens_vec));
  dsa.max_seq_len = std::max<int64_t>(params.meta.kv_max_seq_len,
                                      util::max_len(host_lens.kv_seq_lens));
  if (positions.defined()) {
    const int64_t num_tokens = positions.size(/*dim=*/0);
    std::vector<int64_t> c4_positions;
    std::vector<int64_t> c128_positions;
    c4_positions.reserve(num_tokens / 4 + batch_size);
    c128_positions.reserve(num_tokens / 128 + batch_size);
    for (int32_t seq = 0; seq < batch_size; ++seq) {
      const int64_t kv_len = host_lens.kv_seq_lens[seq];
      const int64_t q_len =
          std::clamp<int64_t>(q_lens_vec[seq], /*lo=*/0, kv_len);
      for (int64_t next_pos = kv_len - q_len + 1; next_pos <= kv_len;
           ++next_pos) {
        if (next_pos % 4 == 0) {
          c4_positions.push_back(next_pos - 4);
        }
        if (next_pos % 128 == 0) {
          c128_positions.push_back(next_pos - 128);
        }
      }
    }
    c4_positions.resize(
        is_acl_graph ? num_tokens
                     : std::min(num_tokens, num_tokens / 4 + batch_size));
    c128_positions.resize(
        is_acl_graph ? num_tokens
                     : std::min(num_tokens, num_tokens / 128 + batch_size));
    const auto options = int_options.dtype(positions.scalar_type());
    dsa.c4_pad_positions = torch::tensor(c4_positions, options);
    dsa.c128_pad_positions = torch::tensor(c128_positions, options);
  }

  // --- Block tables / slots expansion ---
  if (!params.multi_block_tables.empty() && !caches_info.empty()) {
    std::vector<torch::Tensor> active_multi_block_tables =
        params.multi_block_tables;
    int32_t manager_num =
        static_cast<int32_t>(active_multi_block_tables.size());
    if (manager_num == 1 && batch_size == 1 &&
        active_multi_block_tables[0].defined() &&
        active_multi_block_tables[0].dim() == 2 &&
        active_multi_block_tables[0].size(0) > 1 &&
        static_cast<size_t>(active_multi_block_tables[0].size(0)) <=
            group_infos.size()) {
      const auto packed = active_multi_block_tables[0].contiguous();
      std::vector<torch::Tensor> unpacked_tables;
      unpacked_tables.reserve(packed.size(0));
      for (int64_t m = 0; m < packed.size(0); ++m) {
        unpacked_tables.push_back(packed[m].unsqueeze(0).contiguous());
      }
      active_multi_block_tables = std::move(unpacked_tables);
      manager_num = static_cast<int32_t>(active_multi_block_tables.size());
      LOG(WARNING)
          << "DSAMetadataBuilder detected packed multi_block_tables layout "
             "([manager, blocks]) while batch_size==1; auto-unpacked to "
             "[manager][batch, blocks]. manager_num="
          << manager_num;
    }

    CHECK_LE(manager_num, static_cast<int32_t>(group_infos.size()))
        << "DSAMetadataBuilder: manager_num(" << manager_num
        << ") exceeds group_infos size(" << group_infos.size()
        << "), cannot align manager/group mapping.";
    int32_t graph_block_table_capacity_cols = 0;
    if (is_acl_graph && params.attention.device.block_tables.defined() &&
        params.attention.device.block_tables.dim() == 2) {
      graph_block_table_capacity_cols =
          static_cast<int32_t>(params.attention.device.block_tables.size(1));
    }
    for (int32_t m = 0; m < manager_num; ++m) {
      const auto& block_table = active_multi_block_tables[m];
      const auto& group = group_infos[m];
      CHECK(block_table.defined() && block_table.dim() == 2)
          << "DSA cache group " << m << " requires a 2-D block table.";
      if (graph_block_table_capacity_cols > 0) {
        CHECK_LE(block_table.size(/*dim=*/1), graph_block_table_capacity_cols)
            << "DSAMetadataBuilder: ACL graph multi_block_tables exceeds "
            << "bucket column capacity: manager_id=" << m;
      }
      CHECK_GT(group.block_size, 0)
          << "DSA cache group " << m << " requires a positive block size.";
      if (group.type == DSACacheType::TOKEN) {
        CHECK_GT(group.ratio, 0)
            << "DSA token cache group " << m << " requires a positive ratio.";
      }
    }
    const int32_t n_layers = static_cast<int32_t>(caches_info.size());
    const auto& ctx_lens = params.attention.host.kv_seq_lens;
    const int64_t graph_slot_capacity =
        is_acl_graph && positions.defined() ? positions.numel() : 0;

    std::vector<torch::Tensor> proc_slots(manager_num);
    std::vector<torch::Tensor> proc_bt(manager_num);
    for (int32_t m = 0; m < manager_num; ++m) {
      const auto& group = group_infos[m];
      const auto& raw_bt = active_multi_block_tables[m];
      if (group.type == DSACacheType::TOKEN) {
        process_token_group(raw_bt,
                            group.ratio,
                            group.block_size,
                            ctx_lens,
                            q_lens_vec,
                            graph_slot_capacity,
                            graph_block_table_capacity_cols,
                            proc_bt[m],
                            proc_slots[m]);
      } else {
        process_swa_group(raw_bt,
                          group.block_size,
                          ctx_lens,
                          q_lens_vec,
                          host_lens.new_cache_slots,
                          graph_slot_capacity,
                          graph_block_table_capacity_cols,
                          proc_bt[m],
                          proc_slots[m]);
      }
    }

    // Keep expanded metadata on host. DeepSeek V4 packs these small tensors
    // into one contiguous transfer for both graph and non-graph NPU forwards.

    // Step 3: expand by layer using group_id
    dsa.block_tables.resize(n_layers);
    dsa.slot_mappings.resize(n_layers);
    for (int32_t lid = 0; lid < n_layers; ++lid) {
      const auto& lci = caches_info[lid];
      dsa.block_tables[lid].resize(lci.size());
      dsa.slot_mappings[lid].resize(lci.size());
      for (size_t ci = 0; ci < lci.size(); ++ci) {
        int32_t gid = lci[ci].group_id;
        if (gid < manager_num) {
          dsa.block_tables[lid][ci] = proc_bt[gid];
          dsa.slot_mappings[lid][ci] = proc_slots[gid];
        }
      }
    }
  }

  // Attach cache spec pointer
  dsa.caches_info = &caches_info;
}

void DSAMetadataBuilder::process_token_group(
    const torch::Tensor& raw_bt,
    int32_t ratio,
    int32_t block_size,
    const std::vector<int32_t>& ctx_lens,
    const std::vector<int32_t>& q_lens,
    int64_t graph_slot_capacity,
    int32_t block_table_capacity_cols,
    torch::Tensor& out_bt,
    torch::Tensor& out_slots) {
  const int32_t batch_size = static_cast<int32_t>(ctx_lens.size());

  // Token caches commit one row only when a sequence crosses a compression
  // boundary. Count rows per sequence so multi-batch padding/dummy rows do not
  // become cache writes.
  int64_t committed_rows = 0;
  for (int32_t seq = 0; seq < batch_size; ++seq) {
    const int64_t ctx_len = static_cast<int64_t>(ctx_lens[seq]);
    const int64_t q_len =
        std::clamp<int64_t>(static_cast<int64_t>(q_lens[seq]), 0, ctx_len);
    const int64_t prev_ctx_len = ctx_len - q_len;
    committed_rows += ctx_len / ratio - prev_ctx_len / ratio;
  }

  // Token caches write only the compressed rows produced by the current
  // forward step. Padded RoPE/compressor rows must not become cache writes.
  const int64_t out_slot_rows = std::max(graph_slot_capacity, committed_rows);
  auto out_slots_tensor =
      torch::full({out_slot_rows}, kPadSlotId, raw_bt.options());
  auto out_slots_acc = out_slots_tensor.accessor<int32_t, 1>();
  auto raw_bt_acc = raw_bt.accessor<int32_t, 2>();

  int64_t write_idx = 0;
  const int64_t block_table_width = raw_bt.size(1);
  for (int32_t seq = 0; seq < batch_size; ++seq) {
    const int64_t ctx_len = static_cast<int64_t>(ctx_lens[seq]);
    const int64_t q_len =
        std::clamp<int64_t>(static_cast<int64_t>(q_lens[seq]), 0, ctx_len);
    const int64_t prev_ctx_len = ctx_len - q_len;
    const int64_t prev_committed = prev_ctx_len / ratio;
    const int64_t committed = ctx_len / ratio;
    const int64_t new_committed = committed - prev_committed;
    if (seq >= raw_bt.size(0)) {
      write_idx += new_committed;
      continue;
    }
    for (int64_t i = 0; i < new_committed; ++i) {
      out_slots_acc[write_idx++] = util::slot_for_position</*Ring=*/false>(
          raw_bt_acc[seq], prev_committed + i, block_size, block_table_width);
    }
  }

  out_slots = out_slots_tensor;
  out_bt = graph_slot_capacity > 0
               ? pad_block_table(raw_bt, batch_size, block_table_capacity_cols)
               : raw_bt;
}

void DSAMetadataBuilder::process_swa_group(
    const torch::Tensor& raw_bt,
    int32_t block_size,
    const std::vector<int32_t>& ctx_lens,
    const std::vector<int32_t>& q_lens,
    const std::vector<int32_t>& new_cache_slots,
    int64_t graph_slot_capacity,
    int32_t block_table_capacity_cols,
    torch::Tensor& out_bt,
    torch::Tensor& out_slots) {
  const int32_t batch_size = static_cast<int32_t>(ctx_lens.size());
  int64_t query_total_tokens = 0;
  for (int32_t seq = 0; seq < batch_size; ++seq) {
    query_total_tokens += std::clamp<int64_t>(
        static_cast<int64_t>(q_lens[seq]), 0, ctx_lens[seq]);
  }

  // SWA cache writes only the tokens produced by the current forward step.
  // Do not reuse the full-context raw_slots prefix here: decode has one kv row,
  // and prefix slot 0 would incorrectly overwrite cache row 0.
  const int64_t out_slot_rows =
      std::max(graph_slot_capacity, query_total_tokens);
  auto out_slots_tensor =
      torch::full({out_slot_rows}, kPadSlotId, raw_bt.options());
  auto out_slots_acc = out_slots_tensor.accessor<int32_t, 1>();
  auto raw_bt_acc = raw_bt.accessor<int32_t, 2>();
  const int64_t semantic_cols = raw_bt.size(1);

  if (static_cast<int64_t>(new_cache_slots.size()) == query_total_tokens) {
    // Expanded block-parallel rows all report q_len=1 and the same kv_len, so
    // q_start cannot recover their distinct positions. The row builder already
    // resolved those positions through the SWA ring; preserve those slots.
    std::copy(
        new_cache_slots.begin(), new_cache_slots.end(), out_slots_acc.data());
  } else {
    int64_t write_idx = 0;
    for (int32_t seq = 0; seq < batch_size; ++seq) {
      const int64_t ctx_len = static_cast<int64_t>(ctx_lens[seq]);
      const int64_t q_len =
          std::clamp<int64_t>(static_cast<int64_t>(q_lens[seq]), 0, ctx_len);
      if (seq >= raw_bt.size(0)) {
        write_idx += q_len;
        continue;
      }
      const int64_t q_start = ctx_len - q_len;
      for (int64_t i = 0; i < q_len; ++i) {
        out_slots_acc[write_idx++] = util::slot_for_position</*Ring=*/true>(
            raw_bt_acc[seq], q_start + i, block_size, semantic_cols);
      }
    }
  }
  out_slots = out_slots_tensor;

  const int32_t current_cols = static_cast<int32_t>(semantic_cols);
  int32_t max_dst_len = graph_slot_capacity > 0
                            ? std::max(current_cols, block_table_capacity_cols)
                            : current_cols;
  std::vector<int32_t> dst_lens(batch_size);
  for (int32_t s = 0; s < batch_size; ++s) {
    const int64_t ctx_len = std::max<int64_t>(ctx_lens[s], 0);
    dst_lens[s] = static_cast<int32_t>((ctx_len + block_size - 1) / block_size);
    max_dst_len = std::max(max_dst_len, dst_lens[s]);
  }

  auto new_bt =
      torch::full({batch_size, max_dst_len}, kPadSlotId, raw_bt.options());
  auto new_acc = new_bt.accessor<int32_t, 2>();
  auto old_acc = raw_bt.accessor<int32_t, 2>();

  for (int32_t s = 0; s < batch_size; ++s) {
    if (s >= raw_bt.size(0)) {
      continue;
    }
    const int32_t retained_cols = std::min(current_cols, dst_lens[s]);
    const int32_t start_col = dst_lens[s] - retained_cols;
    for (int32_t j = 0; j < retained_cols; ++j) {
      const int32_t logical_col = start_col + j;
      // Keep the read-side block table aligned with slot_for_position().
      const int32_t physical_col = logical_col % current_cols;
      new_acc[s][logical_col] = old_acc[s][physical_col];
    }
  }
  out_bt = new_bt;
}

}  // namespace xllm::layer
