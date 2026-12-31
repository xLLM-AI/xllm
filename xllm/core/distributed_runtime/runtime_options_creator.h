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

#include <torch/types.h>

#include <utility>
#include <vector>

#include "core/common/options.h"
#include "core/framework/config/speculative_config.h"
#include "core/runtime/options.h"

namespace xllm {

// Build shared generation settings after the master resolves model options.
// Engine-specific capabilities remain with their owning master.
inline runtime::Options create_runtime_options(
    const Options& options,
    std::vector<torch::Device> devices) {
  runtime::Options engine_options;
  engine_options.model_path(options.model_path())
      .model_id(options.model_id())
      .random_seed(options.random_seed())
      .model_impl(options.model_impl())
      .extension_impl(options.extension_impl())
      .devices(std::move(devices))
      .multimodal(options.multimodal())
      .max_memory_utilization(options.max_memory_utilization())
      .enable_prefix_cache(options.enable_prefix_cache())
      .indexer_cache_dtype(options.indexer_cache_dtype())
      .task_type(options.task_type())
      .enable_return_mm_full_embeddings(
          options.enable_return_mm_full_embeddings())
      .enable_return_embedding_modality_tags(
          options.enable_return_embedding_modality_tags())
      .npu_kernel_backend(options.npu_kernel_backend())
      .master_node_addr(options.master_node_addr())
      .nnodes(options.nnodes())
      .node_rank(options.node_rank())
      .dp_size(options.dp_size())
      .ep_size(options.ep_size())
      .cp_size(options.cp_size())
      .kv_split_size(options.kv_split_size())
      .layerwise_split_size(options.layerwise_split_size())
      .enable_mm_encoder_dp(options.enable_mm_encoder_dp())
      .enable_schedule_overlap(options.enable_schedule_overlap())
      .enable_chunked_prefill(options.enable_chunked_prefill())
      .enable_json_object_output(options.enable_json_object_output())
      .enable_dp_fair_token_budget(options.enable_dp_fair_token_budget())
      .enable_offline_inference(options.enable_offline_inference())
      .disable_log_stats(options.disable_log_stats())
      .profile_backend(options.profile_backend())
      .profile_dir(options.profile_dir())
      .spawn_worker_path(options.spawn_worker_path())
      .enable_shm(options.enable_shm())
      .input_shm_size(options.input_shm_size() * 1024 * 1024)
      .output_shm_size(options.output_shm_size() * 1024 * 1024)
      .is_local(options.is_local())
      .block_size(options.block_size())
      .max_cache_size(options.max_cache_size())
      .max_linear_state_cache_slots(options.max_linear_state_cache_slots())
      .enable_mla(options.enable_mla())
      .enable_flashcomm1(options.enable_flashcomm1())
      .flashcomm1_min_prefill_tokens(options.flashcomm1_min_prefill_tokens())
      .enable_mmrs_fusion(options.enable_mmrs_fusion())
      .mmrs_comm_mode(options.mmrs_comm_mode())
      .instance_role(options.instance_role())
      .enable_disagg_pd(options.enable_disagg_pd())
      .kv_cache_transfer_mode(options.kv_cache_transfer_mode())
      .transfer_listen_port(options.transfer_listen_port())
      .enable_service_routing(options.enable_service_routing())
      .server_idx(options.server_idx())
      .enable_graph(options.enable_graph())
      .disable_graph_warmup(options.disable_graph_warmup())
      .enable_torch_compile(options.enable_torch_compile())
      .enable_dsa_multi_stream(options.enable_dsa_multi_stream())
      .enable_attn_dp_weight_sharding(options.enable_attn_dp_weight_sharding())
      .enable_fia_decode(options.enable_fia_decode())
      .enable_graph_vmm_pool(options.enable_graph_vmm_pool())
      .enable_graph_mm_encoder(options.enable_graph_mm_encoder())
      .mm_encoder_graph_capture_shapes(
          options.mm_encoder_graph_capture_shapes())
      .enable_graph_double_buffer(options.enable_graph_double_buffer())
      .acl_graph_decode_batch_size_limit(
          options.acl_graph_decode_batch_size_limit())
      .enable_graph_mode_decode_no_padding(
          options.enable_graph_mode_decode_no_padding())
      .enable_prefill_piecewise_graph(options.enable_prefill_piecewise_graph())
      .max_tokens_for_graph_mode(options.max_tokens_for_graph_mode())
      .max_seqs_per_batch(options.max_seqs_per_batch())
      .max_concurrent_requests(options.max_concurrent_requests())
      .max_tokens_per_batch(options.max_tokens_per_batch())
      .max_tokens_per_chunk_for_prefill(
          options.max_tokens_per_chunk_for_prefill())
      .host_blocks_factor(options.host_blocks_factor())
      .enable_fabric_host_kv(options.enable_fabric_host_kv())
      .enable_fabric_prefill_offload(options.enable_fabric_prefill_offload())
      .enable_kvcache_store(options.enable_kvcache_store())
      .store_backend(options.store_backend())
      .store_protocol(options.store_protocol())
      .store_rdma_devices(options.store_rdma_devices())
      .max_inflight_lookups(options.max_inflight_lookups())
      .store_master_server_address(options.store_master_server_address())
      .store_metadata_server(options.store_metadata_server())
      .store_local_hostname(options.store_local_hostname())
      .prefetch_batch_size(options.prefetch_batch_size())
      .prefetch_timeout(options.prefetch_timeout())
      .layers_wise_copy_batchs(options.layers_wise_copy_batchs())
      .kv_cache_dtype(options.kv_cache_dtype());
  if (options.num_speculative_tokens() > 0) {
    engine_options.num_speculative_tokens(options.num_speculative_tokens())
        .speculative_algorithm(options.speculative_algorithm())
        .enable_probabilistic_draft(options.enable_probabilistic_draft())
        .enable_mtp_draft_body_tp1(options.enable_mtp_draft_body_tp1())
        .speculative_suffix_cache_max_depth(
            options.speculative_suffix_cache_max_depth())
        .speculative_suffix_max_cached_requests(
            options.speculative_suffix_max_cached_requests());
    // Suffix proposes tokens from its cache and only loads the target.
    if (!SpeculativeConfig::is_suffix_algorithm(
            options.speculative_algorithm())) {
      engine_options.draft_model_path(options.draft_model_path());
    }
  }
  const EplbControllerConfig& controller_config =
      options.eplb_controller_config();
  engine_options.eplb_worker_config(EplbWorkerConfig{
      .enabled = controller_config.enabled,
      .redundant_experts_num = controller_config.policy.redundant_experts_num,
      .use_decode_only_load = options.eplb_use_decode_only_load()});
  engine_options.eplb_controller_config(controller_config);
  return engine_options;
}

}  // namespace xllm
