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

#include <glog/logging.h>
#include <pybind11/embed.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

#if defined(USE_NPU)
#include "core/platform/npu/startup.h"
#endif

#include "core/common/native_library.h"
#include "core/common/prefill_policy.h"
#include "core/distributed_runtime/spawn_worker_protocol.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/eplb/eplb_options.h"
#include "core/framework/transfer/mooncake_transfer_engine.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/options.h"
#include "entrypoints/spawn_worker/spawn_worker_server.h"

int main(int argc, char* argv[]) {
  namespace protocol = xllm::spawn_worker_protocol;
  if (argc != protocol::kArgumentCount) {
    LOG(ERROR) << "Spawn worker expected " << protocol::kArgumentCount
               << " arguments, received " << argc;
    return 1;
  }

  const xllm::WorkerType worker_type(argv[12]);
  if (worker_type == xllm::WorkerType::INVALID) {
    LOG(ERROR) << "Unsupported worker_type: " << argv[12];
    return 1;
  }

  const auto block_size = protocol::parse_int32(argv[6]);
  if (!block_size) {
    LOG(ERROR) << "Spawn worker expects an int32_t block_size.";
    return 1;
  }
  const auto enable_prefix_cache =
      protocol::parse_bool(argv[protocol::kEnablePrefixCacheArgumentIndex]);
  if (!enable_prefix_cache) {
    LOG(ERROR) << "Spawn worker expects 0 or 1 for prefix cache.";
    return 1;
  }
  const std::string indexer_cache_dtype(
      argv[protocol::kIndexerCacheDtypeArgumentIndex]);
  auto& kv_cache_config = xllm::KVCacheConfig::get_instance();
  kv_cache_config.block_size(*block_size)
      .kv_cache_dtype(argv[protocol::kKvCacheDtypeArgumentIndex])
      .indexer_cache_dtype(indexer_cache_dtype);
  kv_cache_config.validate();

  const int32_t global_rank = atoi(argv[3]);
  const int32_t world_size = atoi(argv[4]);
  const int32_t ep_size = atoi(argv[30]);
  const auto parsed_cp_size = protocol::parse_int32(argv[29]);
  const auto kv_split_size =
      protocol::parse_int32(argv[protocol::kKvSplitSizeArgumentIndex]);
  const int32_t vae_size = atoi(argv[protocol::kVaeSizeArgumentIndex]);
  const int32_t text_encoder_tp_size =
      atoi(argv[protocol::kTextEncoderTpSizeArgumentIndex]);
  const xllm::InstanceRole instance_role(argv[31]);
  if (world_size < 1 || global_rank < 0 || global_rank >= world_size ||
      !parsed_cp_size || *parsed_cp_size < 1 || ep_size < 1 ||
      text_encoder_tp_size < 1 || !kv_split_size || *kv_split_size < 0 ||
      vae_size < 1 || world_size % vae_size != 0 ||
      instance_role == xllm::InstanceRole::INVALID ||
      instance_role == xllm::InstanceRole::MIX) {
    LOG(ERROR) << "Invalid spawn worker topology: global_rank=" << global_rank
               << ", world_size=" << world_size << ", cp_size=" << argv[29]
               << ", ep_size=" << ep_size << ", kv_split_size="
               << argv[protocol::kKvSplitSizeArgumentIndex]
               << ", instance_role=" << argv[31];
    return 1;
  }

  const int32_t cp_size = *parsed_cp_size;
  const int32_t effective_kv_split_size =
      *kv_split_size == 0 ? cp_size : *kv_split_size;
  if (static_cast<int64_t>(*block_size) * effective_kv_split_size >
      std::numeric_limits<int32_t>::max()) {
    LOG(ERROR) << "logical KV block size must fit in int32_t";
    return 1;
  }

  const auto num_speculative_tokens = protocol::parse_int32(argv[13]);
  if (!num_speculative_tokens || *num_speculative_tokens < 0) {
    LOG(ERROR)
        << "Spawn worker expected a non-negative speculative token count.";
    return 1;
  }

  const auto enable_eplb =
      protocol::parse_bool(argv[protocol::kEnableEplbArgumentIndex]);
  const auto redundant_experts_num =
      protocol::parse_int32(argv[protocol::kRedundantExpertsNumArgumentIndex]);
  const auto use_decode_only_load =
      protocol::parse_bool(argv[protocol::kUseDecodeOnlyLoadArgumentIndex]);
  if (!enable_eplb || !redundant_experts_num || *redundant_experts_num < 0 ||
      !use_decode_only_load) {
    LOG(ERROR) << "Spawn worker process received invalid EPLB args. Expected "
                  "enable_eplb and use_decode_only_load as 0 or 1, and a "
                  "non-negative int32 redundant_experts_num.";
    return 1;
  }

  const xllm::EplbWorkerConfig eplb_worker_config{
      .enabled = *enable_eplb,
      .redundant_experts_num = *redundant_experts_num,
      .use_decode_only_load = *use_decode_only_load};

  const auto prefill_chunk =
      protocol::parse_int32(argv[protocol::kPrefillChunkArgumentIndex]);
  const auto chunked_prefill =
      protocol::parse_bool(argv[protocol::kEnableChunkedPrefillArgumentIndex]);
  const auto fair_token_budget = protocol::parse_bool(
      argv[protocol::kEnableDpFairTokenBudgetArgumentIndex]);
  if (!prefill_chunk || *prefill_chunk <= 0 || !chunked_prefill ||
      !fair_token_budget) {
    LOG(ERROR)
        << "Spawn worker process received invalid prefill args: "
           "expected positive chunk tokens and 0/1 chunked/fair switches.";
    return 1;
  }

  const auto enable_graph_double_buffer = protocol::parse_bool(
      argv[protocol::kEnableGraphDoubleBufferArgumentIndex]);
  const auto enable_graph_vmm_pool =
      protocol::parse_bool(argv[protocol::kEnableGraphVmmPoolArgumentIndex]);
  const auto enable_fia_decode =
      protocol::parse_bool(argv[protocol::kEnableFiaDecodeArgumentIndex]);
  if (!enable_graph_double_buffer || !enable_graph_vmm_pool ||
      !enable_fia_decode) {
    LOG(ERROR) << "Spawn worker expects 0 or 1 for graph double buffer, graph "
                  "VMM pool and FIA decode.";
    return 1;
  }

  const auto graph_decode_batch_size_limit = protocol::parse_int32(
      argv[protocol::kAclGraphDecodeBatchSizeLimitArgumentIndex]);
  if (!graph_decode_batch_size_limit) {
    LOG(ERROR) << "Spawn worker process received invalid graph decode batch "
                  "size limit.";
    return 1;
  }

  const auto layerwise_split =
      protocol::parse_int32(argv[protocol::kLayerwiseSplitSizeArgumentIndex]);
  const auto encoder_dp =
      protocol::parse_bool(argv[protocol::kEnableMmEncoderDpArgumentIndex]);
  if (!layerwise_split || *layerwise_split < 1 || !encoder_dp) {
    LOG(ERROR) << "Spawn worker process received invalid topology arguments: "
                  "expected positive layerwise split and 0/1 encoder DP.";
    return 1;
  }

  const char* profile_backend = argv[protocol::kProfileBackendArgumentIndex];
  const char* profile_dir = argv[protocol::kProfileDirectoryArgumentIndex];
  const bool enable_torch_compile =
      atoi(argv[protocol::kEnableTorchCompileArgumentIndex]) > 0;
  const auto enable_dsa_multi_stream =
      protocol::parse_bool(argv[protocol::kEnableDsaMultiStreamArgumentIndex]);
  if (!enable_dsa_multi_stream) {
    LOG(ERROR) << "Spawn worker expects 0 or 1 for DSA multi-stream execution.";
    return 1;
  }
  const auto enable_attn_dp_weight_sharding = protocol::parse_bool(
      argv[protocol::kEnableAttnDpWeightShardingArgumentIndex]);
  if (!enable_attn_dp_weight_sharding) {
    LOG(ERROR)
        << "Spawn worker expects 0 or 1 for attention DP weight sharding.";
    return 1;
  }

  const auto enable_return_mm_full_embeddings = protocol::parse_bool(
      argv[protocol::kEnableReturnMmFullEmbeddingsArgumentIndex]);
  if (!enable_return_mm_full_embeddings) {
    LOG(ERROR) << "Spawn worker expects 0 or 1 for full multimodal embeddings.";
    return 1;
  }
  const std::string speculative_draft_prelaunch_mode(
      argv[protocol::kSpeculativeDraftPrelaunchModeArgumentIndex]);
  if (!xllm::SpeculativeConfig::is_valid_draft_prelaunch_mode(
          speculative_draft_prelaunch_mode)) {
    LOG(ERROR) << "Spawn worker received invalid "
                  "speculative_draft_prelaunch_mode: "
               << speculative_draft_prelaunch_mode;
    return 1;
  }

  std::string master_node_addr = std::string(argv[1]);
  int32_t local_rank = atoi(argv[2]);
  int32_t device_idx = atoi(argv[5]);
  int32_t max_tokens_per_batch = atoi(argv[7]);
  int32_t max_seqs_per_batch = atoi(argv[8]);
  int32_t enable_shm = atoi(argv[9]);
  int32_t is_local = atoi(argv[10]);
  std::string task_type = std::string(argv[11]);
  std::string speculative_algorithm = std::string(argv[14]);
  uint64_t input_shm_size = static_cast<uint64_t>(atoll(argv[15]));
  uint64_t output_shm_size = static_cast<uint64_t>(atoll(argv[16]));
  std::string communication_backend = std::string(argv[17]);
  std::string npu_kernel_backend = std::string(argv[18]);
  std::string rank_tablefile = std::string(argv[19]);
  bool enable_graph = atoi(argv[20]) > 0;
  bool enable_graph_mode_decode_no_padding = atoi(argv[21]) > 0;
  bool enable_prefill_piecewise_graph = atoi(argv[22]) > 0;
  int32_t max_tokens_for_graph_mode = atoi(argv[23]);
  int64_t max_encoder_cache_size = static_cast<int64_t>(atoll(argv[24]));
  int32_t dp_size = atoi(argv[25]);
  int32_t tp_size = atoi(argv[26]);
  int32_t sp_size = atoi(argv[27]);
  int32_t cfg_size = atoi(argv[28]);
  const bool enable_probabilistic_draft =
      atoi(argv[protocol::kEnableProbabilisticDraftArgumentIndex]) > 0;
  const std::string model_impl(argv[protocol::kModelImplArgumentIndex]);
  const std::string extension_impl(argv[protocol::kExtensionImplArgumentIndex]);
  const bool enable_mtp_draft_body_tp1 =
      atoi(argv[protocol::kEnableMtpDraftBodyTp1ArgumentIndex]) > 0;
  xllm::runtime::Options runner_options;
  const bool is_dit_backend = worker_type == xllm::WorkerType::DIT;
  const char* backend = is_dit_backend ? "dit" : "vlm";
  if (worker_type == xllm::WorkerType::LLM ||
      worker_type == xllm::WorkerType::ELM) {
    backend = "llm";
  }
  const int32_t effective_sp_size = is_dit_backend ? sp_size : 1;
  const int32_t effective_cfg_size = is_dit_backend ? cfg_size : 1;
  const int32_t effective_text_encoder_tp_size =
      is_dit_backend ? text_encoder_tp_size : 1;
  const xllm::PrefillPolicy prefill_policy(max_tokens_per_batch,
                                           *prefill_chunk,
                                           *chunked_prefill,
                                           *fair_token_budget);
  runner_options.block_size(kv_cache_config.block_size())
      .kv_cache_dtype(kv_cache_config.kv_cache_dtype())
      .indexer_cache_dtype(kv_cache_config.indexer_cache_dtype())
      .backend(backend)
      .profile_backend(profile_backend)
      .profile_dir(profile_dir)
      .model_impl(model_impl)
      .extension_impl(extension_impl)
      .eplb_worker_config(eplb_worker_config)
      .world_size(world_size)
      .max_tokens_per_batch(max_tokens_per_batch)
      .max_tokens_per_chunk_for_prefill(
          static_cast<int32_t>(prefill_policy.chunk_tokens()))
      .enable_chunked_prefill(*chunked_prefill)
      .enable_dp_fair_token_budget(*fair_token_budget)
      .max_seqs_per_batch(max_seqs_per_batch)
      .enable_mtp_draft_body_tp1(enable_mtp_draft_body_tp1)
      .speculative_draft_prelaunch_mode(speculative_draft_prelaunch_mode)
      .num_speculative_tokens(*num_speculative_tokens)
      .speculative_algorithm(speculative_algorithm)
      .enable_probabilistic_draft(enable_probabilistic_draft)
      .enable_schedule_overlap(/*enable_schedule_overlap=*/false)
      .enable_offline_inference(/*enable_offline_inference=*/true)
      .master_node_addr(master_node_addr)
      .dp_size(dp_size)
      .ep_size(ep_size)
      .cp_size(cp_size)
      .kv_split_size(*kv_split_size)
      .layerwise_split_size(*layerwise_split)
      .enable_mm_encoder_dp(*encoder_dp)
      .tp_size(tp_size)
      .sp_size(effective_sp_size)
      .cfg_size(effective_cfg_size)
      .vae_size(is_dit_backend ? vae_size : 1)
      .text_encoder_tp_size(effective_text_encoder_tp_size)
      .enable_shm(enable_shm > 0)
      .input_shm_size(input_shm_size)
      .output_shm_size(output_shm_size)
      .is_local(is_local > 0)
      .npu_kernel_backend(npu_kernel_backend)
      .enable_graph(enable_graph)
      .enable_torch_compile(enable_torch_compile)
      .enable_dsa_multi_stream(*enable_dsa_multi_stream)
      .enable_attn_dp_weight_sharding(*enable_attn_dp_weight_sharding)
      .enable_fia_decode(*enable_fia_decode)
      .enable_graph_vmm_pool(*enable_graph_vmm_pool)
      .enable_graph_double_buffer(*enable_graph_double_buffer)
      .acl_graph_decode_batch_size_limit(*graph_decode_batch_size_limit)
      .enable_graph_mode_decode_no_padding(enable_graph_mode_decode_no_padding)
      .enable_prefill_piecewise_graph(enable_prefill_piecewise_graph)
      .max_tokens_for_graph_mode(max_tokens_for_graph_mode)
      .enable_prefix_cache(*enable_prefix_cache)
      .task_type(task_type)
      .enable_return_mm_full_embeddings(*enable_return_mm_full_embeddings)
      .instance_role(instance_role)
      .max_encoder_cache_size(max_encoder_cache_size);
  xllm::load_native_libraries();

  LOG(INFO)
      << "Spawn worker: "
      << "master_node_addr = " << master_node_addr
      << ", local_rank = " << local_rank << ", world_size = " << world_size
      << ", device_idx = " << device_idx << ", block_size = " << *block_size
      << ", max_tokens_per_batch = " << max_tokens_per_batch
      << ", max_seqs_per_batch = " << max_seqs_per_batch
      << ", enable_shm = " << (enable_shm > 0)
      << ", input_shm_size = " << input_shm_size
      << ", output_shm_size = " << output_shm_size
      << ", is_local = " << (is_local > 0) << ", global_rank = " << global_rank
      << ", cp_size = " << cp_size << ", ep_size = " << ep_size
      << ", instance_role = " << instance_role.to_string()
      << ", task_type = " << task_type
      << ", worker_type = " << worker_type.to_string()
      << ", num_speculative_tokens = " << *num_speculative_tokens
      << ", speculative_algorithm = " << speculative_algorithm
      << ", communication_backend = " << communication_backend
      << ", npu_kernel_backend = " << npu_kernel_backend
      << ", rank_tablefile = " << rank_tablefile
      << ", enable_graph = " << enable_graph
      << ", enable_dsa_multi_stream = " << *enable_dsa_multi_stream
      << ", enable_attn_dp_weight_sharding = "
      << *enable_attn_dp_weight_sharding
      << ", enable_fia_decode = " << enable_fia_decode.value()
      << ", profile_backend = " << profile_backend
      << ", profile_dir = " << profile_dir
      << ", enable_graph_double_buffer = " << enable_graph_double_buffer.value()
      << ", acl_graph_decode_batch_size_limit = "
      << graph_decode_batch_size_limit.value()
      << ", enable_graph_mode_decode_no_padding = "
      << enable_graph_mode_decode_no_padding
      << ", enable_prefill_piecewise_graph = " << enable_prefill_piecewise_graph
      << ", max_tokens_for_graph_mode = " << max_tokens_for_graph_mode
      << ", max_encoder_cache_size = " << max_encoder_cache_size
      << ", dp_size = " << dp_size << ", tp_size = " << tp_size
      << ", sp_size = " << sp_size << ", cfg_size = " << cfg_size
      << ", text_encoder_tp_size = " << text_encoder_tp_size
      << ", indexer_cache_dtype = " << indexer_cache_dtype
      << ", enable_mtp_draft_body_tp1 = " << enable_mtp_draft_body_tp1
      << ", speculative_draft_prelaunch_mode = "
      << speculative_draft_prelaunch_mode
      << ", enable_probabilistic_draft = " << enable_probabilistic_draft
      << ", kv_split_size = " << *kv_split_size
      << ", model_impl = " << model_impl
      << ", extension_impl = " << extension_impl
      << ", enable_eplb = " << eplb_worker_config.enabled
      << ", redundant_experts_num = "
      << eplb_worker_config.redundant_experts_num
      << ", use_decode_only_load = " << eplb_worker_config.use_decode_only_load;

  xllm::ModelConfig::get_instance().model_impl(model_impl);
#if defined(USE_NPU)
  pybind11::scoped_interpreter interpreter(/*init_signal_handlers=*/false);
  if (!xllm::initialize_npu_startup(device_idx)) {
    return 1;
  }
  pybind11::gil_scoped_release release;
#endif

  {
    xllm::SpawnWorkerServer worker(local_rank,
                                   global_rank,
                                   device_idx,
                                   worker_type,
                                   runner_options,
                                   communication_backend,
                                   rank_tablefile);
    worker.run();
  }

#if defined(USE_NPU)
  xllm::MooncakeTransferEngineCore::get_instance().shutdown();
#endif

  return 0;
}
