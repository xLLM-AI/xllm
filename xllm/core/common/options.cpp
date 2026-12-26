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

#include "core/common/options.h"

#include <glog/logging.h>

#include <limits>

#include "core/common/prefill_policy.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_type.h"
#include "core/platform/platform.h"

namespace xllm {

DecodeGraphWarmupConfig Options::decode_graph_warmup_config() const {
  return {.num_speculative_tokens = num_speculative_tokens(),
          .enable_graph_mode_decode_no_padding =
              enable_graph_mode_decode_no_padding(),
          .max_graph_batch_size =
              Platform::is_npu()
                  ? std::max<int32_t>(1, acl_graph_decode_batch_size_limit())
                  : 0,
          .speculative_algorithm = speculative_algorithm()};
}

void Options::resolve_prefill_options() {
  const PrefillPolicy prefill_policy(max_tokens_per_batch(),
                                     max_tokens_per_chunk_for_prefill(),
                                     enable_chunked_prefill(),
                                     /*enable_fair_budget=*/false);
  max_tokens_per_chunk_for_prefill(
      static_cast<int32_t>(prefill_policy.chunk_tokens()));
  if (task_type() == "mm_embed") {
    enable_chunked_prefill(false);
    enable_prefix_cache(false);
  }
}

void Options::initialize_eplb_options(const EPLBConfig& startup_config) {
  eplb_controller_config_.enabled = startup_config.enable_eplb();
  auto& policy = eplb_controller_config_.policy;
  policy.redundant_experts_num = startup_config.redundant_experts_num();
  policy.eplb_update_interval = startup_config.eplb_update_interval();
  policy.eplb_min_peak_load_improvement =
      startup_config.eplb_min_peak_load_improvement();
  policy.eplb_prepare_timeout_seconds =
      startup_config.eplb_prepare_timeout_seconds();
  policy.eplb_policy_kind = startup_config.eplb_policy_kind();
  eplb_use_decode_only_load_ = startup_config.eplb_use_decode_only_load();
#if defined(USE_NPU)
  eplb_controller_config_.enabled =
      enable_eplb().value_or(eplb_controller_config_.enabled);
  policy.redundant_experts_num =
      redundant_experts_num().value_or(policy.redundant_experts_num);
  policy.eplb_update_interval =
      eplb_update_interval().value_or(policy.eplb_update_interval);
  policy.eplb_min_peak_load_improvement =
      eplb_min_peak_load_improvement().value_or(
          policy.eplb_min_peak_load_improvement);
#endif
}

bool Options::uses_python_model() const {
  return ModelConfig::is_python_model_impl(model_impl());
}

bool Options::use_speculative_engine() const {
  return num_speculative_tokens() > 0 &&
         (backend() == "llm" ||
          (backend() == "vlm" &&
           !SpeculativeConfig::is_suffix_algorithm(speculative_algorithm())));
}

void Options::validate() const {
  CHECK(node_rank() == 0 ||
        (master_node_addr() && !master_node_addr()->empty()))
      << "Multi-node serving requires --master_node_addr.";
  CHECK(!enable_multi_stream_parallel() || nnodes() <= 1)
      << "Multi-stream parallel is not supported.";
#if defined(USE_NPU)
  const auto& rank_file = rank_tablefile()
                              ? *rank_tablefile()
                              : EPLBConfig::get_instance().rank_tablefile();
  if (!rank_file.empty()) {
    const auto& backend =
        communication_backend()
            ? *communication_backend()
            : ParallelConfig::get_instance().communication_backend();
    CHECK_EQ(backend, "hccl")
        << "--rank_tablefile requires --communication_backend=hccl";
  }
#endif
  CHECK(!enable_graph() || !enable_torch_compile())
      << "enable_graph and enable_torch_compile cannot be enabled together";
  CHECK(indexer_cache_dtype() == "auto" || indexer_cache_dtype() == "int8")
      << "Invalid indexer_cache_dtype=\"" << indexer_cache_dtype()
      << "\". Supported values are exactly \"auto\" and \"int8\".";
  CHECK_GE(dp_size(), 1) << "dp_size must be greater than or equal to 1";
  CHECK_GE(cp_size(), 1) << "cp_size must be greater than or equal to 1";
  CHECK_GE(kv_split_size(), 0)
      << "kv_split_size must be nonnegative; 0 follows cp_size";
  CHECK_GT(block_size(), 0) << "block_size must be positive";
  CHECK_GT(chunked_match_frequency(), 0)
      << "chunked_match_frequency must be positive";
  CHECK_LE(static_cast<int64_t>(block_size()) * kv_split_size_effective(),
           std::numeric_limits<int32_t>::max())
      << "logical KV block size must fit in int32_t";
  const auto& algorithm = speculative_algorithm();
  const auto& cache = KVCacheConfig::get_instance();
  CHECK(cp_size() == 1 || num_speculative_tokens() == 0 ||
        !SpeculativeConfig::is_eagle3_algorithm(algorithm))
      << "EAGLE-3 speculative decoding does not support context parallelism.";
  const bool is_python = uses_python_model();
  if (kv_cache_dtype() == "fp8_e4m3") {
#if defined(USE_CUDA)
    CHECK(is_python) << "Native FP8 KV requires the CUDA Python Executor.";
    CHECK(!enable_torch_compile())
        << "Native FP8 KV does not support torch.compile.";
    CHECK(!cache.enable_vmm_kvcache())
        << "Native FP8 KV requires resident pages; VMM is not supported.";
    CHECK_EQ(num_speculative_tokens(), 0)
        << "Native FP8 KV requires ordinary autoregressive decoding.";
    CHECK_EQ(cp_size(), 1) << "Native FP8 KV requires local attention pages.";
    CHECK_LE(host_blocks_factor(), 1.0)
        << "Native FP8 KV host offload is not qualified.";
    CHECK(!enable_kvcache_store())
        << "Native FP8 KV external stores are not qualified.";
    CHECK(!enable_disagg_pd())
        << "Native compressed KV transfer is not qualified for PD "
           "disaggregation.";
#else
    LOG(FATAL) << "Native FP8 KV is supported only on CUDA.";
#endif
  }
  if (is_python) {
    ExecutionConfig::validate_python_graph_dp(dp_size(),
                                              enable_torch_compile());
  }
  const bool speculative = use_speculative_engine();
  if (backend() == "dit") {
    CHECK(!enable_disagg_pd())
        << "Disaggregated PD is not supported by the DiT engine.";
    CHECK_LE(host_blocks_factor(), 1.0)
        << "Basic host KV cache offload is not supported by the DiT engine.";
  } else if (backend() == "vlm") {
    if (enable_disagg_pd()) {
      CHECK(kv_cache_transfer_mode() == "PUSH" ||
            (is_python && kv_cache_transfer_mode() == "PULL"))
          << "Disaggregated VLM PULL requires a Python model implementation.";
      if (speculative) {
        CHECK(Platform::is_npu() && is_python &&
              SpeculativeConfig::is_mtp_algorithm(algorithm))
            << "Disaggregated speculative VLM requires Python NPU MTP.";
      }
    } else if (speculative && enable_service_routing()) {
      CHECK(is_python)
          << "Co-located speculative VLM routing requires a Python model.";
    }
  }
  if (speculative && host_blocks_factor() > 1.0) {
    CHECK(SpeculativeConfig::supports_host_kv_cache(algorithm))
        << "Host KV cache requires ordinary generation or model-based "
           "speculative decoding.";
  }
  const bool external_draft =
      speculative && !SpeculativeConfig::is_suffix_algorithm(algorithm);
  if (external_draft) {
    if (SpeculativeConfig::is_block_diffusion_algorithm(algorithm)) {
      CHECK(Platform::is_npu())
          << algorithm << " block-diffusion draft is not supported on "
          << Platform::type_str() << ".";
    }
    const auto& draft = draft_model_path();
    CHECK(draft && !draft->empty())
        << algorithm << " speculative decoding requires --draft_model.";
    CHECK(!LoadConfig::get_instance().enable_vmm_weights())
        << "Virtual weight memory does not support an external "
           "speculative draft engine.";
  }
  if (backend() != "dit" && cache.enable_vmm_kvcache()) {
    const bool disaggregated =
        enable_disagg_pd() || instance_role() != InstanceRole::DEFAULT;
    CHECK(!external_draft ||
          (!disaggregated && SpeculativeConfig::is_mtp_algorithm(algorithm)))
        << "Virtual KV cache supports co-located MTP target and draft "
           "engines only; PD is unsupported.";
    CHECK(!model_id().empty()) << "Virtual KV cache requires a model ID";
    CHECK_EQ(layerwise_split_size(), 1)
        << "Virtual KV cache does not support layerwise split";
    CHECK(!disaggregated || !cache.vmm_elastic())
        << "Virtual memory PD requires a fixed pool (--vmm_elastic=false)";
  }
  CHECK_GE(layerwise_split_size(), 1) << "layerwise_split_size must be >= 1";
  if (layerwise_split_size() == 1) {
    return;
  }
  CHECK_EQ(cp_size(), 1)
      << "layerwise_split_size > 1 does not support context parallelism.";
  CHECK_LE(kv_split_size(), 1)
      << "layerwise_split_size > 1 does not support KV split.";
  CHECK_LE(host_blocks_factor(), 1.0)
      << "layerwise_split_size > 1 does not support hierarchy host cache.";
  const int64_t parallel_width =
      static_cast<int64_t>(dp_size()) * layerwise_split_size();
  CHECK_GT(nnodes(), 0) << "world_size must be > 0.";
  CHECK_EQ(nnodes() % parallel_width, 0)
      << "world_size (" << nnodes()
      << ") must be divisible by dp_size * layerwise_split_size ("
      << parallel_width << ").";
}

void Options::validate(std::string_view model_type) const {
  SpeculativeConfig::validate_model_impl(
      num_speculative_tokens(), speculative_algorithm(), model_impl());
  const bool is_python = uses_python_model();
  CHECK(!is_python || !enable_attn_dp_weight_sharding() ||
        is_glm5_2_family(model_type))
      << "--enable_attn_dp_weight_sharding only supports Python GLM MLA models";
  if (model_type == kDeepseekV41DSparkModelType) {
    CHECK(is_python)
        << "DeepSeek-V4.1 DSpark requires the Python model implementation.";
  }
  if (is_python) {
    CHECK(model_type != "deepseek_v4" || !eplb_controller_config().enabled)
        << "Python DeepSeek-V4 does not support EPLB expert weight migration. "
           "Disable --enable_eplb.";
    ExecutionConfig::validate_python_graph_model(model_type,
                                                 layerwise_split_size(),
                                                 enable_graph(),
                                                 enable_torch_compile());
  } else if (layerwise_split_size() > 1) {
    CHECK(model_type == "deepseek_v32" || model_type == "glm_moe_dsa")
        << "layerwise_split_size > 1 is only supported for deepseek_v32 and "
           "glm_moe_dsa, got "
        << model_type;
  }
  if (model_type.empty()) {
    return;
  }
  if (model_type == "deepseek_v41") {
    CHECK(!enable_kvcache_store() && host_blocks_factor() <= 1.0)
        << "DeepSeek-V4.1 does not support KV cache Store or host offload: "
           "restore for the grouped KV (C1/C2) is not implemented.";
    if (KVCacheConfig::get_instance().enable_swa_bounded_replay()) {
      CHECK(is_python)
          << "DeepSeek-V4.1 SWA bounded replay requires the Python model.";
    }
    CHECK(!enable_disagg_pd())
        << "DeepSeek-V4.1 does not support disaggregated PD: the grouped "
           "TOKEN KV (C1/C2) transfer path is not implemented.";
  }
  const auto& algorithm = speculative_algorithm();
  if (num_speculative_tokens() > 0) {
    if (model_type == "deepseek_v41") {
      CHECK(SpeculativeConfig::is_dspark_algorithm(algorithm))
          << "DeepSeek-V4.1 supports --speculative_algorithm=dspark with "
             "--model_impl=python.";
    }
    if (is_python && (model_type == "qwen3_5" ||
                      model_type.starts_with(/*prefix=*/"qwen3_5_"))) {
      bool supported = false;
#if defined(USE_NPU)
      const bool dense_target =
          model_type == "qwen3_5" || model_type == "qwen3_5_text";
      supported = num_speculative_tokens() <= 16 &&
                  ((SpeculativeConfig::is_mtp_algorithm(algorithm) &&
                    (dense_target || model_type == "qwen3_5_mtp")) ||
                   (dense_target &&
                    (SpeculativeConfig::is_dflash2_algorithm(algorithm) ||
                     SpeculativeConfig::is_dspark_algorithm(algorithm))));
#endif
      CHECK(supported)
          << "Qwen3.5 Python speculative decoding supports dense NPU MTP, "
             "DFlash2 and DSpark with 1 to 16 speculative tokens only";
    }
    if (SpeculativeConfig::is_block_diffusion_algorithm(algorithm)) {
      CHECK(cp_size() <= 1 || is_deepseek_v4_family(model_type))
          << "Block-diffusion speculative decoding does not support "
             "context parallelism (cp_size > 1).";
    }
  }
}

std::string Options::to_string() const {
  std::stringstream ss;
  ss << "Options: [";
  ss << "model_path: " << model_path() << ", random_seed: " << random_seed()
     << ", model_impl: " << model_impl()
     << ", extension_impl: " << extension_impl()
     << ", draft_model_path: " << draft_model_path().value_or("null")
     << ", backend: " << backend()
     << ", limit_image_per_prompt: " << limit_image_per_prompt()
     << ", audio_max_upload_file_mb: " << audio_max_upload_file_mb()
     << ", audio_max_decode_duration_s: " << audio_max_decode_duration_s()
     << ", block_size: " << block_size()
     << ", max_cache_size: " << max_cache_size()
     << ", max_memory_utilization: " << max_memory_utilization()
     << ", enable_prefix_cache: " << enable_prefix_cache()
     << ", max_encoder_cache_size: " << max_encoder_cache_size()
     << ", enable_return_mm_full_embeddings: "
     << enable_return_mm_full_embeddings()
     << ", enable_return_embedding_modality_tags: "
     << enable_return_embedding_modality_tags()
     << ", max_processor_cache_items: " << max_processor_cache_items()
     << ", max_linear_state_cache_slots: " << max_linear_state_cache_slots()
     << ", max_tokens_per_batch: " << max_tokens_per_batch()
     << ", max_seqs_per_batch: " << max_seqs_per_batch()
     << ", max_tokens_per_chunk_for_prefill: "
     << max_tokens_per_chunk_for_prefill()
     << ", num_speculative_tokens: " << num_speculative_tokens()
     << ", speculative_algorithm: " << speculative_algorithm()
     << ", enable_probabilistic_draft: " << enable_probabilistic_draft()
     << ", speculative_suffix_cache_max_depth: "
     << speculative_suffix_cache_max_depth()
     << ", speculative_suffix_max_cached_requests: "
     << speculative_suffix_max_cached_requests()
     << ", enable_mtp_draft_body_tp1: " << enable_mtp_draft_body_tp1()
     << ", num_request_handling_threads: " << num_request_handling_threads()
     << ", max_concurrent_requests: " << max_concurrent_requests()
     << ", enable_json_object_output: " << enable_json_object_output()
     << ", communication_backend: " << communication_backend().value_or("null")
     << ", rank_tablefile: " << rank_tablefile().value_or("null")
     << ", expert_parallel_degree: " << expert_parallel_degree().value_or(0)
     << ", task_type: " << task_type() << ", enable_mla: " << enable_mla()
     << ", enable_chunked_prefill: " << enable_chunked_prefill()
     << ", enable_dp_fair_token_budget: " << enable_dp_fair_token_budget()
     << ", enable_mix_batch: " << enable_mix_batch()
     << ", prefill_scheduling_memory_usage_threshold: "
     << prefill_scheduling_memory_usage_threshold()
     << ", chunked_match_frequency: " << chunked_match_frequency()
     << ", aggressive_coeff: " << aggressive_coeff()
     << ", enable_starve_prevent: " << enable_starve_prevent()
     << ", starve_threshold: " << starve_threshold()
     << ", enable_flashcomm1: " << enable_flashcomm1()
     << ", flashcomm1_min_prefill_tokens: " << flashcomm1_min_prefill_tokens()
     << ", enable_mmrs_fusion: " << enable_mmrs_fusion()
     << ", mmrs_comm_mode: " << mmrs_comm_mode() << ", cp_size: " << cp_size()
     << ", master_node_addr: " << master_node_addr().value_or("null")
     << ", instance_role: " << instance_role().to_string()
     << ", transfer_listen_port: " << transfer_listen_port()
     << ", nnodes: " << nnodes() << ", node_rank: " << node_rank()
     << ", kv_split_size: " << kv_split_size()
     << ", layerwise_split_size: " << layerwise_split_size()
     << ", enable_mm_encoder_dp: " << enable_mm_encoder_dp()
     << ", enable_schedule_overlap: " << enable_schedule_overlap()
     << ", enable_disagg_pd: " << enable_disagg_pd()
     << ", disable_log_stats: " << disable_log_stats()
     << ", kv_cache_dtype: " << kv_cache_dtype()
     << ", indexer_cache_dtype: " << indexer_cache_dtype()
     << ", kv_cache_transfer_mode: " << kv_cache_transfer_mode()
     << ", etcd_addr: " << etcd_addr().value_or("null")
     << ", etcd_namespace: " << etcd_namespace().value_or("null")
     << ", enable_service_routing: " << enable_service_routing()
     << ", enable_kvcache_store: " << enable_kvcache_store()
     << ", prefetch_timeout: " << prefetch_timeout()
     << ", prefetch_batch_size: " << prefetch_batch_size()
     << ", layers_wise_copy_batchs: " << layers_wise_copy_batchs()
     << ", store_backend: " << store_backend()
     << ", store_protocol: " << store_protocol()
     << ", store_rdma_devices: " << store_rdma_devices()
     << ", max_inflight_lookups: " << max_inflight_lookups()
     << ", store_master_server_address: " << store_master_server_address()
     << ", store_metadata_server: " << store_metadata_server()
     << ", store_local_hostname: " << store_local_hostname()
     << ", enable_multi_stream_parallel: " << enable_multi_stream_parallel()
     << ", disable_ttft_profiling: " << disable_ttft_profiling()
     << ", enable_online_profile: " << enable_online_profile()
     << ", profile_backend: " << profile_backend()
     << ", profile_dir: " << profile_dir()
     << ", enable_graph: " << enable_graph()
     << ", enable_torch_compile: " << enable_torch_compile()
     << ", enable_dsa_multi_stream: " << enable_dsa_multi_stream()
     << ", enable_attn_dp_weight_sharding: " << enable_attn_dp_weight_sharding()
     << ", disable_graph_warmup: " << disable_graph_warmup()
     << ", enable_fia_decode: " << enable_fia_decode()
     << ", enable_graph_vmm_pool: " << enable_graph_vmm_pool()
     << ", enable_graph_mm_encoder: " << enable_graph_mm_encoder()
     << ", mm_encoder_graph_capture_shapes: "
     << mm_encoder_graph_capture_shapes()
     << ", enable_graph_double_buffer: " << enable_graph_double_buffer()
     << ", acl_graph_decode_batch_size_limit: "
     << acl_graph_decode_batch_size_limit()
     << ", enable_graph_mode_decode_no_padding: "
     << enable_graph_mode_decode_no_padding()
     << ", enable_prefill_piecewise_graph: " << enable_prefill_piecewise_graph()
     << ", max_tokens_for_graph_mode: " << max_tokens_for_graph_mode()
     << ", server_idx: " << server_idx();
  ss << "]";
  return ss.str();
}

}  // namespace xllm
