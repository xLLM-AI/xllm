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
#include <utility>

#include "attention_metadata.h"
#include "attention_metadata_builder.h"
#include "core/common/constants.h"
#include "core/framework/model/seq_lens.h"
#include "core/kv_cache/layout/cache_table_layout.h"
#include "dsa_metadata.h"
#include "framework/model/model_params.h"

namespace xllm::layer {

namespace {

void process_token_group(const torch::Tensor& raw_bt,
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
  const auto input_batch_size = raw_bt.size(/*dim=*/0);
  if (graph_slot_capacity <= 0 ||
      (input_batch_size >= batch_size &&
       block_table_width >= block_table_capacity_cols)) {
    out_bt = raw_bt;
    return;
  }
  const auto padded_batch_size =
      std::max<int64_t>(batch_size, input_batch_size);
  const auto padded_block_count =
      std::max<int64_t>(block_table_capacity_cols, block_table_width);
  out_bt = torch::full(
      {padded_batch_size, padded_block_count}, kPadSlotId, raw_bt.options());
  out_bt.slice(/*dim=*/0, /*start=*/0, /*end=*/input_batch_size)
      .slice(/*dim=*/1, /*start=*/0, /*end=*/block_table_width)
      .copy_(raw_bt);
}

void process_swa_group(const torch::Tensor& raw_bt,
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

}  // namespace

void DSAMetadataBuilder::build_cache_info(
    std::span<const int32_t> layer_ratios,
    const CacheTableLayout& cache_tables,
    int32_t block_size,
    std::vector<std::vector<DSACacheInfo>>& caches_info,
    std::vector<DSAGroupInfo>& group_infos) {
  const DSACacheInfo swa{0, DSACacheType::SLIDING_WINDOW, 1, block_size};
  group_infos.clear();
  group_infos.reserve(cache_tables.slots().size());
  for (const auto& slot : cache_tables.slots()) {
    const auto type = slot.pool == BlockType::SWA ? DSACacheType::SLIDING_WINDOW
                                                  : DSACacheType::TOKEN;
    group_infos.emplace_back(type, slot.compression_ratio, block_size);
  }

  caches_info.resize(layer_ratios.size());
  for (size_t layer = 0; layer < layer_ratios.size(); ++layer) {
    const int32_t ratio = layer_ratios[layer];
    if (ratio <= 1) {
      caches_info[layer] = {swa};
      continue;
    }
    const DSACacheInfo token{cache_tables.history_slot(ratio),
                             DSACacheType::TOKEN,
                             ratio,
                             block_size};
    if (ratio == 4) {
      // Compressed KV, index and scale use C4. Accumulators use SWA.
      caches_info[layer] = {token, token, swa, swa, swa, swa, swa, token};
    } else {
      caches_info[layer] = {token, swa, swa, swa};
    }
  }
}

AttentionMetadata DSAMetadataBuilder::build(
    const ModelParams& params,
    torch::Tensor positions,
    const std::vector<std::vector<DSACacheInfo>>& caches_info,
    const std::vector<DSAGroupInfo>& group_infos) {
  const auto& host_lens = params.attention.host;
  const auto& device_inputs = params.attention.device;
  const auto& raw_tables = params.multi_block_tables;
  const int32_t batch_size = static_cast<int32_t>(host_lens.kv_seq_lens.size());
  const auto& q_cu_seq_lens = host_lens.q_cu_seq_lens;
  CHECK_EQ(q_cu_seq_lens.size(), host_lens.kv_seq_lens.size() + 1)
      << "DSA requires one query length per KV row";

  const bool is_acl_graph = params.enable_graph;
  const int32_t graph_block_table_capacity_cols =
      is_acl_graph && device_inputs.block_tables.defined() &&
              device_inputs.block_tables.dim() == 2
          ? static_cast<int32_t>(device_inputs.block_tables.size(/*dim=*/1))
          : 0;
  const size_t raw_manager_count = caches_info.empty() ? 0 : raw_tables.size();
  CHECK_LE(raw_manager_count, group_infos.size())
      << "DSAMetadataBuilder: cannot align manager/group mapping.";
  for (size_t m = 0; m < raw_manager_count; ++m) {
    const auto& block_table = raw_tables[m];
    CHECK(block_table.defined() && block_table.dim() == 2)
        << "DSA cache group " << m << " requires a 2-D block table.";
    CHECK(graph_block_table_capacity_cols <= 0 ||
          block_table.size(/*dim=*/1) <= graph_block_table_capacity_cols)
        << "DSAMetadataBuilder: ACL graph multi_block_tables exceeds "
        << "bucket column capacity: manager_id=" << m;
  }
  const size_t packed_manager_count =
      raw_manager_count == 1 && batch_size == 1
          ? static_cast<size_t>(raw_tables[0].size(/*dim=*/0))
          : 0;
  const bool unpack =
      packed_manager_count > 1 && packed_manager_count <= group_infos.size();
  const size_t manager_num = unpack ? packed_manager_count : raw_manager_count;
  for (size_t m = 0; m < manager_num; ++m) {
    const auto& group = group_infos[m];
    CHECK_GT(group.block_size, 0)
        << "DSA cache group " << m << " requires a positive block size.";
    if (group.type == DSACacheType::TOKEN) {
      CHECK_GT(group.ratio, 0)
          << "DSA token cache group " << m << " requires a positive ratio.";
    }
  }

  std::vector<torch::Tensor> unpacked_tables;
  if (unpack) {
    unpacked_tables = raw_tables[0].contiguous().split(/*split_size=*/1);
    LOG(WARNING)
        << "DSAMetadataBuilder detected packed multi_block_tables layout "
           "([manager, blocks]) while batch_size==1; auto-unpacked to "
           "[manager][batch, blocks]. manager_num="
        << manager_num;
  }
  const auto& active_tables = unpack ? unpacked_tables : raw_tables;

  torch::Device device(torch::kCPU);
  const torch::Tensor* device_candidates[] = {&positions,
                                              &device_inputs.kv_seq_lens,
                                              &device_inputs.q_cu_seq_lens,
                                              &device_inputs.new_cache_slots,
                                              &device_inputs.block_tables};
  for (const auto* tensor : device_candidates) {
    if (tensor->defined()) {
      device = tensor->device();
      break;
    }
  }
  auto attn_metadata = AttentionMetadataBuilder::build(
      params, /*enable_mla=*/false, /*attn_mask=*/{}, device);
  attn_metadata.dsa_metadata = std::make_shared<DSAMetadata>();
  auto& dsa = *attn_metadata.dsa_metadata;
  dsa.is_acl_graph = is_acl_graph;

  const auto int_options =
      torch::dtype(/*dtype=*/torch::kInt32).device(/*device=*/torch::kCPU);
  const auto kv_lens = torch::tensor(host_lens.kv_seq_lens, int_options);
  dsa.seq_lens = kv_lens;
  dsa.actual_seq_lengths_kv = kv_lens;

  const auto q_seq_lens = util::make_q_seq_lens(q_cu_seq_lens);
  dsa.actual_seq_lengths_query = torch::tensor(q_cu_seq_lens, int_options);
  dsa.q_seq_lens = torch::tensor(q_seq_lens, int_options);
  if (kv_lens.numel() > 0) {
    dsa.kv_cu_seq_lens = util::make_query_start_loc(kv_lens);
  }
  dsa.max_query_len = util::max_len(q_seq_lens);
  if (is_acl_graph) {
    dsa.max_query_len = std::max<int64_t>(dsa.max_query_len, /*b=*/1);
  }
  dsa.max_seq_len = std::max<int64_t>(params.meta.kv_max_seq_len,
                                      util::max_len(host_lens.kv_seq_lens));
  if (positions.defined()) {
    const int64_t num_tokens = positions.size(/*dim=*/0);
    std::vector<int64_t> c4_positions;
    std::vector<int64_t> c128_positions;
    const auto c4_capacity = std::min(num_tokens, num_tokens / 4 + batch_size);
    const auto c128_capacity =
        std::min(num_tokens, num_tokens / 128 + batch_size);
    c4_positions.reserve(c4_capacity);
    c128_positions.reserve(c128_capacity);
    for (int32_t seq = 0; seq < batch_size; ++seq) {
      const int64_t kv_len = host_lens.kv_seq_lens[seq];
      const int64_t q_len =
          std::clamp<int64_t>((q_seq_lens)[seq], /*lo=*/0, kv_len);
      const int64_t prev_ctx_len = kv_len - q_len;
      for (int64_t index = prev_ctx_len / 4; index < kv_len / 4; ++index) {
        c4_positions.push_back(index * 4);
      }
      for (int64_t index = prev_ctx_len / 128; index < kv_len / 128; ++index) {
        c128_positions.push_back(index * 128);
      }
    }
    c4_positions.resize(c4_capacity);
    c128_positions.resize(c128_capacity);
    const auto options = int_options.dtype(positions.scalar_type());
    dsa.c4_pad_positions = torch::tensor(c4_positions, options);
    dsa.c128_pad_positions = torch::tensor(c128_positions, options);
  }

  if (manager_num > 0) {
    const int32_t n_layers = static_cast<int32_t>(caches_info.size());
    const int64_t graph_slot_capacity =
        is_acl_graph && positions.defined() ? positions.numel() : 0;

    std::vector<torch::Tensor> proc_slots(manager_num);
    std::vector<torch::Tensor> proc_bt(manager_num);
    for (size_t m = 0; m < manager_num; ++m) {
      const auto& group = group_infos[m];
      const auto& raw_bt = active_tables[m];
      if (group.type == DSACacheType::TOKEN) {
        process_token_group(raw_bt,
                            group.ratio,
                            group.block_size,
                            host_lens.kv_seq_lens,
                            q_seq_lens,
                            graph_slot_capacity,
                            graph_block_table_capacity_cols,
                            proc_bt[m],
                            proc_slots[m]);
      } else {
        process_swa_group(raw_bt,
                          group.block_size,
                          host_lens.kv_seq_lens,
                          q_seq_lens,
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
      const auto cache_count = lci.size();
      dsa.block_tables[lid].resize(cache_count);
      dsa.slot_mappings[lid].resize(cache_count);
      for (size_t ci = 0; ci < cache_count; ++ci) {
        const auto group_id = static_cast<size_t>(lci[ci].group_id);
        if (group_id < manager_num) {
          dsa.block_tables[lid][ci] = proc_bt[group_id];
          dsa.slot_mappings[lid][ci] = proc_slots[group_id];
        }
      }
    }
  }

  dsa.input_positions = std::move(positions);
  dsa.caches_info = &caches_info;
  return attn_metadata;
}

}  // namespace xllm::layer
