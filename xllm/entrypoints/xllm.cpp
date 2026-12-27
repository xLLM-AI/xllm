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

#include <dlfcn.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <pybind11/embed.h>
namespace py = pybind11;
#include <torch/torch.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "api_service/api_service.h"
#include "core/common/global_flags.h"
#include "core/common/instance_name.h"
#include "core/common/metrics.h"
#include "core/common/native_library.h"
#include "core/common/options.h"
#include "core/common/prefill_policy.h"
#include "core/common/types.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/master.h"
#include "core/distributed_runtime/master_factory.h"
#include "core/distributed_runtime/worker_memory_options.h"
#include "core/framework/allocator/global_virtual_memory_region.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/help_formatter.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/kv_cache_store_config_validation.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model_loader/hf_model_config.h"
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
#include "core/framework/transfer/mooncake_transfer_engine.h"
#endif
#include "core/platform/device_name_utils.h"
#include "core/runtime/worker_memory_resources.h"
#if defined(USE_NPU)
#include "core/platform/npu/startup.h"
#endif
#include "core/framework/model/model_path.h"
#include "core/util/cpu_affinity.h"
#include "core/util/net.h"
#include "core/util/utils.h"
#include "core/util/verbose_trace_logger.h"
#include "function_call/function_call_parser.h"
#include "parser/reasoning_parser.h"
#include "server/server_backend.h"
#include "server/xllm_server_registry.h"
using namespace xllm;

namespace {

const ServerBackend* load_server_backend() {
  void* handle = load_bundled_native_library("libxllm_omni.so");
  if (!handle) {
    return nullptr;
  }
  auto get_backend = reinterpret_cast<ServerBackendGetter>(
      dlsym(handle, "xllm_server_backend"));
  CHECK(get_backend != nullptr)
      << "Missing server backend entry point: " << dlerror();
  return get_backend();
}

void initialize_configs(const ServerBackend* backend) {
  // Preserve user intent before any legacy config writes JSON values to FLAGS_.
  const auto flag_inputs = config::FlagInputSnapshot::capture();
  auto scheduler_input = scheduler_config_input_from_flags(flag_inputs);
  auto eplb_input = eplb_config_input_from_flags(flag_inputs);
  const auto& json_config = config::get_parsed_json_config();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  parallel_config.initialize();
  KVCacheConfig::get_instance().initialize(parallel_config);
  auto speculative_config =
      config::build_speculative_config(flag_inputs, json_config);
  if (json_config) {
    merge_scheduler_config_json(scheduler_input, *json_config);
    merge_eplb_config_json(eplb_input, *json_config);
  }

  DisaggPDConfig::get_instance().initialize();
  DistributedConfig::get_instance().initialize();
  if (backend) {
    backend->initialize_config();
  }
  EPLBConfig::get_instance().initialize(eplb_input);
  ExecutionConfig::get_instance().initialize();
  KernelConfig::get_instance().initialize();
  KVCacheStoreConfig::get_instance().initialize();
  LoadConfig::get_instance().initialize();
  ModelConfig::get_instance().initialize();
  ProfileConfig::get_instance().initialize();
  SchedulerConfig::get_instance().initialize(scheduler_input);
  ServiceConfig::get_instance().initialize();
  SpeculativeConfig::get_instance() = std::move(speculative_config);
}

Options create_options(const std::string& instance_name, bool is_local) {
  const ServiceConfig& service_config = ServiceConfig::get_instance();
  const ModelConfig& model_config = ModelConfig::get_instance();
  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  const KVCacheStoreConfig& kv_cache_store_config =
      KVCacheStoreConfig::get_instance();
  const SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  const ParallelConfig& parallel_config = ParallelConfig::get_instance();
  const EPLBConfig& eplb_config = EPLBConfig::get_instance();
  const DistributedConfig& distributed_config =
      DistributedConfig::get_instance();
  const DisaggPDConfig& disagg_pd_config = DisaggPDConfig::get_instance();
  const SpeculativeConfig& speculative_config =
      SpeculativeConfig::get_instance();
  const ProfileConfig& profile_config = ProfileConfig::get_instance();
  const ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  const KernelConfig& kernel_config = KernelConfig::get_instance();

  Options options;
#if defined(USE_NPU)
  options.npu_kernel_backend(kernel_config.npu_kernel_backend());
  options.enable_flashcomm1(kernel_config.enable_flashcomm1())
      .flashcomm1_min_prefill_tokens(
          kernel_config.flashcomm1_min_prefill_tokens())
      .enable_mmrs_fusion(kernel_config.enable_mmrs_fusion())
      .mmrs_comm_mode(kernel_config.mmrs_comm_mode());
#endif
  options.model_path(model_config.model())
      .model_id(model_config.model_id())
      .random_seed(execution_config.random_seed())
      .extension_impl(execution_config.extension_impl())
      .task_type(model_config.task())
      .draft_model_path(speculative_config.draft_model())
      .backend(model_config.backend())
      .limit_image_per_prompt(model_config.limit_image_per_prompt())
      .audio_max_upload_file_mb(model_config.audio_max_upload_file_mb())
      .audio_max_decode_duration_s(model_config.audio_max_decode_duration_s())
      .max_encoder_cache_size(model_config.max_encoder_cache_size())
      .enable_return_mm_full_embeddings(
          model_config.enable_return_mm_full_embeddings())
      .enable_return_embedding_modality_tags(
          model_config.enable_return_embedding_modality_tags())
      .max_processor_cache_items(model_config.max_processor_cache_items())
      .block_size(kv_cache_config.block_size())
      .max_cache_size(kv_cache_config.max_cache_size())
      .max_memory_utilization(kv_cache_config.max_memory_utilization())
      .enable_prefix_cache(kv_cache_config.enable_prefix_cache())
      .max_linear_state_cache_slots(
          kv_cache_config.max_linear_state_cache_slots())
      .max_tokens_per_batch(scheduler_config.max_tokens_per_batch())
      .max_seqs_per_batch(scheduler_config.max_seqs_per_batch())
      .request_queue_size(scheduler_config.request_queue_size())
      .max_tokens_per_chunk_for_prefill(
          scheduler_config.max_tokens_per_chunk_for_prefill())
      .num_speculative_tokens(speculative_config.num_speculative_tokens())
      .speculative_algorithm(speculative_config.speculative_algorithm())
      .enable_probabilistic_draft(
          speculative_config.enable_probabilistic_draft())
      .speculative_suffix_cache_max_depth(
          speculative_config.speculative_suffix_cache_max_depth())
      .speculative_suffix_max_cached_requests(
          speculative_config.speculative_suffix_max_cached_requests())
      .enable_mtp_draft_body_tp1(speculative_config.enable_mtp_draft_body_tp1())
      .num_request_handling_threads(
          service_config.num_request_handling_threads())
      .max_concurrent_requests(service_config.max_concurrent_requests())
      .enable_json_object_output(service_config.enable_json_object_output())
      .communication_backend(parallel_config.communication_backend())
      .rank_tablefile(eplb_config.rank_tablefile())
      .expert_parallel_degree(eplb_config.expert_parallel_degree())
      .enable_chunked_prefill(scheduler_config.enable_chunked_prefill())
      .enable_mix_batch(scheduler_config.enable_mix_batch())
      .prefill_scheduling_memory_usage_threshold(
          scheduler_config.prefill_scheduling_memory_usage_threshold())
      .chunked_match_frequency(scheduler_config.chunked_match_frequency())
      .aggressive_coeff(scheduler_config.aggressive_coeff())
      .enable_starve_prevent(scheduler_config.enable_starve_prevent())
      .starve_threshold(scheduler_config.starve_threshold())
      .enable_dp_fair_token_budget(
          scheduler_config.enable_dp_fair_token_budget())
      .master_node_addr(distributed_config.master_node_addr())
      .instance_role(InstanceRole(disagg_pd_config.instance_role()))
      .transfer_listen_port(
          static_cast<uint16_t>(disagg_pd_config.transfer_listen_port()))
      .nnodes(distributed_config.nnodes())
      .node_rank(distributed_config.node_rank())
      .dp_size(parallel_config.dp_size())
      .cp_size(parallel_config.cp_size())
      .kv_split_size(parallel_config.kv_split_size())
      .layerwise_split_size(parallel_config.layerwise_split_size())
      .enable_mm_encoder_dp(parallel_config.enable_mm_encoder_dp())
      .ep_size(parallel_config.ep_size())
      .tp_size(static_cast<int32_t>(parallel_config.tp_size()))
      .instance_name(instance_name)
      .enable_disagg_pd(disagg_pd_config.enable_disagg_pd())
      .enable_schedule_overlap(scheduler_config.enable_schedule_overlap())
      .kv_cache_transfer_mode(disagg_pd_config.kv_cache_transfer_mode())
      .etcd_addr(distributed_config.etcd_addr())
      .etcd_namespace(distributed_config.etcd_namespace())
      .enable_service_routing(distributed_config.enable_service_routing() ||
                              disagg_pd_config.enable_disagg_pd())
      .tool_call_parser(model_config.tool_call_parser())
      .reasoning_parser(model_config.reasoning_parser())
      .priority_strategy(scheduler_config.priority_strategy())
      .host_blocks_factor(kv_cache_store_config.host_blocks_factor())
      .enable_fabric_host_kv(kv_cache_store_config.enable_fabric_host_kv())
      .enable_fabric_prefill_offload(
          kv_cache_store_config.enable_fabric_prefill_offload())
      .enable_kvcache_store(kv_cache_store_config.enable_kvcache_store())
      .prefetch_timeout(kv_cache_store_config.prefetch_timeout())
      .prefetch_batch_size(kv_cache_store_config.prefetch_batch_size())
      .layers_wise_copy_batchs(kv_cache_store_config.layers_wise_copy_batchs())
      .store_backend(kv_cache_store_config.store_backend())
      .store_protocol(kv_cache_store_config.store_protocol())
      .store_rdma_devices(kv_cache_store_config.store_rdma_devices())
      .max_inflight_lookups(kv_cache_store_config.max_inflight_lookups())
      .store_master_server_address(
          kv_cache_store_config.store_master_server_address())
      .store_metadata_server(kv_cache_store_config.store_metadata_server())
      .store_local_hostname(kv_cache_store_config.store_local_hostname())
      .enable_multi_stream_parallel(
          parallel_config.enable_multi_stream_parallel())
      .enable_profile_step_time(profile_config.enable_profile_step_time())
      .enable_profile_token_budget(profile_config.enable_profile_token_budget())
      .enable_latency_aware_schedule(
          profile_config.enable_latency_aware_schedule())
      .profile_max_prompt_length(profile_config.profile_max_prompt_length())
      .enable_profile_kv_blocks(profile_config.enable_profile_kv_blocks())
      .disable_ttft_profiling(profile_config.disable_ttft_profiling())
      .enable_online_profile(profile_config.enable_online_profile())
      .profile_backend(profile_config.profile_backend())
      .profile_dir(profile_config.profile_dir())
      .enable_graph(execution_config.enable_graph())
      .enable_torch_compile(execution_config.enable_torch_compile())
      .enable_dsa_multi_stream(execution_config.enable_dsa_multi_stream())
      .enable_attn_dp_weight_sharding(
          execution_config.enable_attn_dp_weight_sharding())
      .disable_graph_warmup(execution_config.disable_graph_warmup())
      .enable_fia_decode(execution_config.enable_fia_decode())
      .enable_graph_vmm_pool(execution_config.enable_graph_vmm_pool())
      .enable_graph_mm_encoder(execution_config.enable_graph_mm_encoder())
      .mm_encoder_graph_capture_shapes(
          execution_config.mm_encoder_graph_capture_shapes())
      .enable_graph_double_buffer(execution_config.enable_graph_double_buffer())
      .acl_graph_decode_batch_size_limit(
          execution_config.acl_graph_decode_batch_size_limit())
      .enable_graph_mode_decode_no_padding(
          execution_config.enable_graph_mode_decode_no_padding())
      .enable_prefill_piecewise_graph(
          execution_config.enable_prefill_piecewise_graph())
      .max_tokens_for_graph_mode(execution_config.max_tokens_for_graph_mode())
      .max_global_ttft_ms(profile_config.max_global_ttft_ms())
      .max_global_tpot_ms(profile_config.max_global_tpot_ms())
      .enable_shm(execution_config.enable_shm())
      .input_shm_size(execution_config.input_shm_size())
      .output_shm_size(execution_config.output_shm_size())
      .kv_cache_dtype(kv_cache_config.kv_cache_dtype())
      .indexer_cache_dtype(kv_cache_config.indexer_cache_dtype())

      .is_local(is_local);

  return options;
}

}  // namespace

void validate_config(const std::string& model_type) {
  ModelConfig& model_config = ModelConfig::get_instance();
  LoadConfig& load_config = LoadConfig::get_instance();
  KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  KVCacheStoreConfig& kv_cache_store_config =
      KVCacheStoreConfig::get_instance();
  SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  DisaggPDConfig& disagg_pd_config = DisaggPDConfig::get_instance();
  SpeculativeConfig& speculative_config = SpeculativeConfig::get_instance();
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();

  validate_kv_cache_store_config(
      model_type, model_config, kv_cache_config, kv_cache_store_config);

  if (model_config.max_encoder_cache_size() < 0) {
    LOG(FATAL) << "max_encoder_cache_size must be >= 0.";
  }
  if (model_config.max_processor_cache_items() < 0) {
    LOG(FATAL) << "max_processor_cache_items must be >= 0.";
  }
#if defined(USE_MLU)
  // Disable enable_schedule_overlap for VLM models on MLU backend
  if (scheduler_config.enable_schedule_overlap() &&
      model_config.backend() == "vlm") {
    LOG(WARNING) << "enable_schedule_overlap is not supported for VLM models "
                    "on MLU backend. "
                 << "Disabling enable_schedule_overlap.";
    scheduler_config.enable_schedule_overlap(false);
  }
  // TODO: support other block sizes in the future
  if (kv_cache_config.block_size() != 16 && kv_cache_config.block_size() != 1 &&
      (model_config.backend() == "llm" || model_config.backend() == "vlm")) {
    LOG(FATAL) << "Currently, block_size must be 16 for MLU backend, we will "
                  "support other block sizes in the future.";
  }
  if (disagg_pd_config.enable_disagg_pd()) {
    if (model_config.backend() != "llm") {
      LOG(FATAL) << "MLU disaggregated PD only supports backend=llm.";
    }
    disagg_pd_config.normalize_mlu(kv_cache_config, scheduler_config);
  }
#endif

#if defined(USE_DCU)
  if (disagg_pd_config.enable_disagg_pd()) {
    if (scheduler_config.enable_schedule_overlap()) {
      LOG(WARNING) << "enable_schedule_overlap is not supported for "
                      "disaggregated PD on DCU backend. "
                   << "Disabling enable_schedule_overlap.";
      scheduler_config.enable_schedule_overlap(false);
    }
    if (model_config.backend() != "llm") {
      LOG(FATAL) << "DCU disaggregated PD only supports backend=llm.";
    }
    disagg_pd_config.normalize_dcu(scheduler_config);
  }
#endif

#if defined(USE_NPU)
  CHECK(!load_config.enable_vmm_weights() || model_config.backend() == "llm" ||
        (model_config.backend() == "vlm" &&
         ModelConfig::is_python_model_impl(model_config.model_impl())))
      << "Weight VMM requires the LLM backend or Python VLM models.";
  CHECK(!load_config.enable_vmm_weights() ||
        kv_cache_config.enable_vmm_kvcache() || kv_cache_config.vmm_elastic())
      << "Weight-only VMM requires --vmm_elastic=true so ordinary KV cache "
         "can allocate device memory outside the weight pool.";
  if (speculative_config.num_speculative_tokens() > 0 &&
      execution_config.enable_graph_double_buffer()) {
    LOG(WARNING) << "enable_graph_double_buffer is not compatible with "
                    "speculative decoding. "
                 << "Disabling enable_graph_double_buffer.";
    execution_config.enable_graph_double_buffer(false);
  }
  if (load_config.enable_rolling_load() &&
      load_config.rolling_load_num_cached_layers() < 1) {
    LOG(FATAL) << "rolling_load_num_cached_layers must be >= 1.";
  }
#else
  if (kv_cache_config.enable_vmm_kvcache()) {
    LOG(FATAL) << "enable_vmm_kvcache is only supported on NPU.";
  }
  if (load_config.enable_vmm_weights()) {
    LOG(FATAL) << "enable_vmm_weights is only supported on NPU.";
  }

  if (load_config.enable_rolling_load()) {
    LOG(FATAL) << "enable_rolling_load is only supported on NPU.";
  }
#endif
}

int run(const ServerBackend* backend) {
  ModelConfig& model_config = ModelConfig::get_instance();
  LoadConfig& load_config = LoadConfig::get_instance();
  KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  DistributedConfig& distributed_config = DistributedConfig::get_instance();
  ServiceConfig& service_config = ServiceConfig::get_instance();
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();

  // check if model path exists
  if (!std::filesystem::exists(model_config.model())) {
    LOG(FATAL) << "Model path " << model_config.model() << " does not exist.";
  }

  std::filesystem::path model_path =
      std::filesystem::path(model_config.model()).lexically_normal();
  const std::string default_model_name = xllm::util::get_model_name(model_path);
  const std::string model_repository_name =
      xllm::util::get_model_repository_name(model_path);

  if (model_config.model_id().empty()) {
    // use last part of the path as model id
    model_config.model_id(default_model_name);
  }

  const ServerBackend* selected = nullptr;
  if (model_config.backend().empty() && backend) {
    const Status status = backend->detect(model_path, model_config.model_id());
    if (status.ok()) {
      selected = backend;
    } else if (status.code() != StatusCode::NOT_FOUND) {
      LOG(ERROR) << status.message();
      return 1;
    }
  }
  if (!selected && model_config.backend().empty()) {
    model_config.backend(xllm::get_model_backend(model_path));
    if (model_config.backend().empty()) {
      LOG(FATAL) << "Model is not supported currently, model type: "
                 << xllm::get_model_type(model_path);
    }
  }

  const std::string local_ip = net::get_local_ip_addr();
  if (service_config.host().empty()) {
    // set the host to the local IP when the host is empty
    service_config.host(local_ip);
  }

  const std::string master_ip =
      net::extract_ip(distributed_config.master_node_addr());
  const bool is_local = !service_config.host().empty() &&
                        master_ip == net::extract_ip(service_config.host());

  LOG(INFO) << "set worker role to "
            << (is_local ? "local worker" : "remote worker");

  const PrefillPolicy prefill_policy(
      scheduler_config.max_tokens_per_batch(),
      scheduler_config.max_tokens_per_chunk_for_prefill(),
      scheduler_config.enable_chunked_prefill(),
      scheduler_config.enable_dp_fair_token_budget());
  scheduler_config.max_tokens_per_chunk_for_prefill(
      static_cast<int32_t>(prefill_policy.chunk_tokens()));

  std::string model_type = "";
  if (!selected) {
    model_type = xllm::get_model_type(model_path, model_config.backend());
    model_config.tool_call_parser(
        function_call::FunctionCallParser::get_parser_auto(
            model_config.tool_call_parser(), model_type));
    model_config.reasoning_parser(ReasoningParser::get_parser_auto(
        model_config.reasoning_parser(), model_type));
  }

  // validate config before creating master
  validate_config(model_type);

#if defined(USE_NPU)
  {
    py::gil_scoped_acquire gil;
    if (backend && !backend->startup(selected != nullptr)) {
      return 1;
    }
    if (!initialize_npu_startup()) {
      return 1;
    }
  }
#endif

  if (distributed_config.node_rank() == 0 &&
      execution_config.random_seed() < 0) {
    execution_config.random_seed(std::random_device{}() % (1 << 30));
  }

  if (distributed_config.node_rank() == 0) {
    config::dump_startup_config(backend ? backend->append_config : nullptr);
  }

  // Create Master
  Options options = create_options(
      service_config.host() + ":" + std::to_string(service_config.port()),
      is_local);

  InstanceName::name()->set_name(options.instance_name().value_or(""));

  // master node
  // Initialize the shared pool for either VMM consumer.
  if (kv_cache_config.enable_vmm_kvcache() ||
      load_config.enable_vmm_weights()) {
    // Parse devices
    const auto devices = DeviceNameUtils::parse_devices("auto");

    WorkerMemoryResources::get_instance().init(devices[0]);
    auto& memory_coordinator = DistributedVmmCoordinator::get_instance();

    // Setup distributed VirtualMemory service for multi-GPU/multi-node
    if (distributed_config.nnodes() > 1) {
      WorkerMemoryOptions worker_memory_options;
      worker_memory_options.devices(devices)
          .nnodes(distributed_config.nnodes())
          .node_rank(distributed_config.node_rank());
      memory_coordinator.setup_worker_memory_rpc(
          worker_memory_options,
          distributed_config.worker_memory_master_node_addr(),
          parallel_config.dp_size());
    }

    // Weight loading needs the pool immediately. KV-only pools are created
    // after ordinary model weights have consumed their device memory.
    if (load_config.enable_vmm_weights()) {
      const int64_t num_pages = memory_coordinator.init_physical_page_pools(
          kv_cache_config.max_memory_utilization(),
          kv_cache_config.max_cache_size());
      CHECK_GT(num_pages, 0) << "Failed to initialize PhysicalPagePool";
      LOG(INFO) << "VirtualMemory initialized with " << num_pages
                << " physical pages";
    }
  }

  std::unique_ptr<Master> master =
      selected ? selected->create_master(options)
               : create_master(model_config.backend(), options);
  master->run();

  // supported models
  std::vector<std::string> model_names = {model_config.model_id()};
  std::vector<std::string> model_repository_names = {model_repository_name};
  std::string model_version = default_model_name;
  std::vector<std::string> model_versions = {model_version};

  if (distributed_config.node_rank() == 0 || load_config.enable_vmm_weights()) {
    auto api_service = std::make_unique<APIService>(
        master.get(), model_names, model_repository_names, model_versions);
    auto backend_service =
        selected && distributed_config.node_rank() == 0
            ? selected->create_service(master.get(), model_names)
            : nullptr;
    auto xllm_server =
        ServerRegistry::get_instance().register_server("HttpServer");

    // start brpc server
    if (!xllm_server->start(std::move(api_service),
                            std::move(backend_service))) {
      LOG(ERROR) << "Failed to start brpc server on port "
                 << service_config.port();
      return -1;
    }
  } else {
    // No HTTP server on this rank. Stay alive until SIGINT/SIGTERM so
    // the destructor can stop the idle thread instead of hanging on it.
    master->wait();
  }

  return 0;
}

int main(int argc, char** argv) {
  // Load before parsing flags so the backend also participates in --help.
  const ServerBackend* backend = load_server_backend();
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      HelpFormatter::print_help(backend ? &backend->options : nullptr);
      return 0;
    }
  }

#if defined(USE_NPU)
  // CANN's signal cleanup can consume SIGINT before our worker shutdown
  // handler runs. Let the server own its signals by default; an explicit
  // environment setting can still enable CANN's automatic stack dumps.
  CHECK_EQ(setenv("ASCEND_COREDUMP_SIGNAL", "none", /*overwrite=*/0), 0);
#endif

  FLAGS_alsologtostderr = true;
  FLAGS_minloglevel = 0;
  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging("xllm");
  initialize_configs(backend);

  const std::string& backend_override = ModelConfig::get_instance().backend();
  if (!backend_override.empty() && backend_override != "llm" &&
      backend_override != "vlm") {
    HelpFormatter::print_error(
        "Unsupported backend '" + backend_override +
        "'. Omit backend for automatic detection or specify 'llm' or 'vlm'.");
    return 1;
  }

  const ServiceConfig& service_config = ServiceConfig::get_instance();
  const DistributedConfig& distributed_config =
      DistributedConfig::get_instance();
  if (service_config.enable_cpu_affinity()) {
    auto cpus = service_config.cpu_affinity_for_rank(
        distributed_config.node_rank(), distributed_config.nnodes());
#if defined(USE_NPU)
    if (cpus.empty()) {
      cpus = default_npu_cpu_affinity(distributed_config.node_rank(),
                                      distributed_config.nnodes());
    }
#endif
    if (!cpus.empty()) {
      bind_process_to_cpus(cpus);
    }
  }
#if defined(USE_NPU)
  // CPU placement belongs to the service configuration. Prevent TorchNPU's
  // environment policy from replacing it when its runtime is initialized.
  CHECK_EQ(unsetenv("CPU_AFFINITY_CONF"), 0);
#endif
  xllm::load_native_libraries();

  const std::string verbose_trace_log_path =
      resolve_verbose_trace_log_path(service_config.verbose_trace_log_path(),
                                     distributed_config.nnodes(),
                                     distributed_config.node_rank());
  VerboseTraceLogger::get_instance().initialize(
      service_config.enable_verbose_trace_log(),
      verbose_trace_log_path,
      service_config.verbose_trace_log_max_size_mb(),
      service_config.verbose_trace_log_max_files());

  // Check if model path is provided
  if (::xllm::ModelConfig::get_instance().model().empty()) {
    HelpFormatter::print_error("--model flag is required");
    return 1;
  }

#if defined(USE_NPU)
  // Keep Python alive until run() has destroyed the master and its workers.
  // Reacquire the GIL before finalization so Python atexit hooks run before
  // extension-module static destructors (including Triton's pybind objects).
  py::scoped_interpreter interpreter(/*init_signal_handlers=*/false);
  py::gil_scoped_release release;
#endif

  const int32_t exit_code = run(backend);
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
  // Master and workers have stopped. Release the shared transport before
  // Python/device finalization and its dependencies' static destructors.
  MooncakeTransferEngineCore::get_instance().shutdown();
#endif
#if defined(USE_NPU)
  // Static teardown would release the embedded-CPython pybind11 objects
  // without the GIL and abort; flush logs/stdio, then hard-exit.
  google::FlushLogFiles(google::GLOG_INFO);
  fflush(nullptr);
  std::_Exit(exit_code);
#else
  return exit_code;
#endif
}
