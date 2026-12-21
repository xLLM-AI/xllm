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

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"

namespace xllm::config {
namespace {

JsonReader parse_json_string(std::string_view config_json) {
  JsonReader reader;
  EXPECT_TRUE(reader.parse_text(std::string(config_json)));
  return reader;
}

}  // namespace
}  // namespace xllm::config

namespace xllm {
namespace {

TEST(DiTConfigTest, SerializesOnlyCanonicalVideoDecodePrecision) {
  google::FlagSaver flag_saver;
  DiTConfig config;
  config.from_flags();
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("dit_vae_decode_dtype"));

  config.from_json(
      config::parse_json_string(R"({"dit_minimax_h3_video_vae_fp16":true})"));
  config.append_config_json(serialized);
  EXPECT_EQ(serialized.at("dit_vae_decode_dtype"), "fp16");
  EXPECT_FALSE(serialized.contains("dit_minimax_h3_video_vae_fp16"));
  config.from_json(
      config::parse_json_string(R"({"dit_vae_decode_dtype":"bf16"})"));
  EXPECT_EQ(config.dit_vae_decode_dtype(), "bf16");
  config.from_json(
      config::parse_json_string(R"({"dit_minimax_h3_video_vae_fp16":false})"));
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");
}

TEST(DiTConfigTest, ExplicitDefaultOverridesLegacyJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp32");
  DiTConfig config;
  config.from_flags();
  config.from_json(
      config::parse_json_string(R"({"dit_minimax_h3_video_vae_fp16":true})"));
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");
}

TEST(DiTConfigTest, LegacyFlagOverridesCanonicalJson) {
  google::FlagSaver flag_saver;
  DiTConfig config;
  const auto json =
      config::parse_json_string(R"({"dit_vae_decode_dtype":"bf16"})");
  google::SetCommandLineOption("dit_minimax_h3_video_vae_fp16", "true");
  config.from_flags();
  config.from_json(json);
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp16");
  google::SetCommandLineOption("dit_minimax_h3_video_vae_fp16", "false");
  config.from_flags();
  config.from_json(json);
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");
}

TEST(DiTConfigTest, RejectsConflictingVideoDecodeOptionsWithinOneSource) {
  google::FlagSaver flag_saver;
  DiTConfig config;
  config.from_json(config::parse_json_string(
      R"({"dit_vae_decode_dtype":"fp16","dit_minimax_h3_video_vae_fp16":true})"));
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp16");
  const auto conflict = config::parse_json_string(
      R"({"dit_vae_decode_dtype":"fp32","dit_minimax_h3_video_vae_fp16":true})");
  EXPECT_DEATH(config.from_json(conflict), "Conflicting dit_vae_decode_dtype");
  google::SetCommandLineOption("dit_minimax_h3_video_vae_fp16", "true");
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp32");
  EXPECT_DEATH(config.from_flags(), "Conflicting dit_vae_decode_dtype");
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp16");
  config.from_flags();
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp16");
}

TEST(DiTConfigTest, CliOverrideDoesNotHideConflictingJsonOptions) {
  google::FlagSaver flag_saver;
  DiTConfig config;
  const auto conflict = config::parse_json_string(
      R"({"dit_vae_decode_dtype":"fp32","dit_minimax_h3_video_vae_fp16":true})");
  google::SetCommandLineOption("dit_vae_decode_dtype", "fp32");
  config.from_flags();
  EXPECT_DEATH(config.from_json(conflict), "Conflicting dit_vae_decode_dtype");

  config.from_json(config::parse_json_string(
      R"({"dit_vae_decode_dtype":"fp16","dit_minimax_h3_video_vae_fp16":true})"));
  EXPECT_EQ(config.dit_vae_decode_dtype(), "fp32");
}

TEST(DiTConfigTest, RejectsInvalidVideoDecodeJsonTypes) {
  DiTConfig config;
  for (const char* value : {"null", "{}", "[]", "false", "16"}) {
    const auto json = config::parse_json_string(
        std::string(R"({"dit_vae_decode_dtype":)") + value + "}");
    EXPECT_DEATH(config.from_json(json),
                 "dit_vae_decode_dtype must be a JSON string");
  }
  for (const char* value : {"null", "{}", "[]", R"("false")", "0"}) {
    const auto json = config::parse_json_string(
        std::string(R"({"dit_minimax_h3_video_vae_fp16":)") + value + "}");
    EXPECT_DEATH(config.from_json(json),
                 "dit_minimax_h3_video_vae_fp16 must be a JSON boolean");
  }
}

TEST(DiTConfigTest, RejectsFp16WithDecoderPartition) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("dit_minimax_h3_video_vae_fp16", "true");
  google::SetCommandLineOption("dit_minimax_h3_vae_decoder_partition", "true");
  DiTConfig config;
  EXPECT_DEATH(config.initialize(), "dit_minimax_h3_vae_decoder_partition");
}

TEST(ServiceConfigTest, CpuAffinityJsonAndCommandLineOverride) {
  google::FlagSaver flag_saver;
  ServiceConfig config;
  EXPECT_TRUE(config.enable_cpu_affinity());
  config.from_json(
      config::parse_json_string(R"({"cpu_affinity":"[[0,1],[2,3]]"})"));
  EXPECT_EQ(config.cpu_affinity_for_rank(1, 2), (std::vector<int32_t>{2, 3}));
  google::SetCommandLineOption("enable_cpu_affinity", "false");
  config.from_flags();
  config.from_json(
      config::parse_json_string(R"({"enable_cpu_affinity":true})"));
  EXPECT_FALSE(config.enable_cpu_affinity());
  EXPECT_TRUE(config.cpu_affinity_for_rank(1, 2).empty());
}

inline constexpr std::string_view kInlineConfig = R"json({
  "block_size": 16,
  "max_memory_utilization": 0.5,
  "enable_prefix_cache": false,
  "max_tokens_per_batch": 8192,
  "max_seqs_per_batch": 64,
  "model_impl": "py",
  "disable_graph_warmup": true,
  "enable_torch_compile": true,
  "enable_fia_decode": true
})json";

inline constexpr std::string_view kUpdatedConfig = R"json({
  "block_size": 32,
  "max_tokens_per_batch": 4096
})json";

inline constexpr std::string_view kMalformedConfig = R"json({
  "block_size":
})json";

TEST(ExecutionConfigTest, EnablesDsaMultiStreamFromJson) {
  google::FlagSaver flag_saver;
  JsonReader json_config =
      config::parse_json_string(R"json({"enable_dsa_multi_stream":true})json");
  ExecutionConfig execution_config;

  execution_config.from_json(json_config);

  EXPECT_TRUE(execution_config.enable_dsa_multi_stream());
}

TEST(ExecutionConfigTest, DsaMultiStreamCommandLineFlagOverridesJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("enable_dsa_multi_stream", "true");
  const JsonReader json_config =
      config::parse_json_string(R"json({"enable_dsa_multi_stream":false})json");
  ExecutionConfig execution_config;

  execution_config.from_flags();
  EXPECT_TRUE(execution_config.enable_dsa_multi_stream());
  execution_config.from_json(json_config);

  EXPECT_TRUE(execution_config.enable_dsa_multi_stream());
  EXPECT_TRUE(FLAGS_enable_dsa_multi_stream);
}

TEST(ExecutionConfigTest, SerializesDsaMultiStreamOnlyWhenEnabled) {
  ExecutionConfig execution_config;
  EXPECT_FALSE(execution_config.enable_dsa_multi_stream());
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  execution_config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("enable_dsa_multi_stream"));

  execution_config.enable_dsa_multi_stream(true);
  execution_config.append_config_json(serialized);
  EXPECT_EQ(serialized.at("enable_dsa_multi_stream"), true);
}

TEST(ExecutionConfigTest, AttnDpDefaultsOffAndSupportsJson) {
  google::FlagSaver flag_saver;
  ExecutionConfig execution_config;
  EXPECT_FALSE(execution_config.enable_attn_dp_weight_sharding());
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  execution_config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("enable_attn_dp_weight_sharding"));

  const JsonReader json_config = config::parse_json_string(
      R"json({"enable_attn_dp_weight_sharding":true})json");
  execution_config.from_json(json_config);
  EXPECT_TRUE(execution_config.enable_attn_dp_weight_sharding());
  execution_config.append_config_json(serialized);
  EXPECT_EQ(serialized.at("enable_attn_dp_weight_sharding"), true);
}

TEST(ExecutionConfigTest, AttnDpCommandLineFlagOverridesJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("enable_attn_dp_weight_sharding", "true");
  ExecutionConfig execution_config;
  execution_config.from_flags();
  const JsonReader json_config = config::parse_json_string(
      R"json({"enable_attn_dp_weight_sharding":false})json");
  execution_config.from_json(json_config);
  EXPECT_TRUE(execution_config.enable_attn_dp_weight_sharding());
}

class StartupConfigGuard final {
 public:
  StartupConfigGuard()
      : model_config_(ModelConfig::get_instance()),
        execution_config_(ExecutionConfig::get_instance()),
        kv_cache_config_(KVCacheConfig::get_instance()),
        scheduler_config_(SchedulerConfig::get_instance()),
        old_model_impl_(model_config_.model_impl()),
        old_python_model_path_(model_config_.python_model_path()),
        old_enable_torch_compile_(execution_config_.enable_torch_compile()),
        old_enable_fia_decode_(execution_config_.enable_fia_decode()),
        old_block_size_(kv_cache_config_.block_size()),
        old_enable_prefix_cache_(kv_cache_config_.enable_prefix_cache()),
        old_max_tokens_per_batch_(scheduler_config_.max_tokens_per_batch()),
        old_max_seqs_per_batch_(scheduler_config_.max_seqs_per_batch()),
        old_enable_chunked_prefill_(
            scheduler_config_.enable_chunked_prefill()) {}

  ~StartupConfigGuard() {
    model_config_.model_impl(old_model_impl_)
        .python_model_path(old_python_model_path_);
    execution_config_.enable_torch_compile(old_enable_torch_compile_)
        .enable_fia_decode(old_enable_fia_decode_);
    kv_cache_config_.block_size(old_block_size_)
        .enable_prefix_cache(old_enable_prefix_cache_);
    scheduler_config_.max_tokens_per_batch(old_max_tokens_per_batch_)
        .max_seqs_per_batch(old_max_seqs_per_batch_)
        .enable_chunked_prefill(old_enable_chunked_prefill_);
  }

 private:
  ModelConfig& model_config_;
  ExecutionConfig& execution_config_;
  KVCacheConfig& kv_cache_config_;
  SchedulerConfig& scheduler_config_;
  std::string old_model_impl_;
  std::string old_python_model_path_;
  bool old_enable_torch_compile_;
  bool old_enable_fia_decode_;
  int32_t old_block_size_;
  bool old_enable_prefix_cache_;
  int32_t old_max_tokens_per_batch_;
  int32_t old_max_seqs_per_batch_;
  bool old_enable_chunked_prefill_;
};

void write_config_file(const std::filesystem::path& config_path,
                       std::string_view config_json) {
  std::ofstream config_file(config_path);
  config_file << config_json;
}

nlohmann::ordered_json read_json_file(const std::filesystem::path& file_path) {
  std::ifstream input_file(file_path);
  EXPECT_TRUE(input_file.is_open()) << file_path;
  return nlohmann::ordered_json::parse(input_file);
}

std::filesystem::path config_test_file_path() {
  const std::filesystem::path source_config_path =
      std::filesystem::path(__FILE__).parent_path() / "config_test.json";
  if (std::filesystem::exists(source_config_path)) {
    return source_config_path;
  }

  const std::filesystem::path copied_config_path = "config_test.json";
  if (std::filesystem::exists(copied_config_path)) {
    return copied_config_path;
  }

  return std::filesystem::path("tests/core/framework/config/config_test.json");
}

TEST(ConfigJsonTest, FromJsonUsesParsedOverrides) {
  const JsonReader json = config::parse_json_string(kInlineConfig);
  google::FlagSaver flag_saver;
  const std::string old_python_model_path = FLAGS_python_model_path;

  ModelConfig model_config;
  model_config.from_json(json);

  ExecutionConfig execution_config;
  execution_config.from_json(json);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.5);
  EXPECT_FALSE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 64);
  // model_impl is no longer canonicalized: the raw "py" alias is preserved and
  // recognized via is_python_model_impl(). from_json still mirrors it into the
  // matching gflag.
  EXPECT_EQ(model_config.model_impl(), "py");
  EXPECT_TRUE(ModelConfig::is_python_model_impl(model_config.model_impl()));
  // model and python_model_path are command-line-only: from_json neither reads
  // them nor touches their gflags, so both keep their pre-call values.
  EXPECT_EQ(model_config.python_model_path(), "");
  EXPECT_TRUE(execution_config.disable_graph_warmup());
  EXPECT_TRUE(execution_config.enable_torch_compile());
  EXPECT_TRUE(execution_config.enable_fia_decode());

  EXPECT_EQ(FLAGS_model_impl, "py");
  EXPECT_EQ(FLAGS_python_model_path, old_python_model_path);
  EXPECT_TRUE(FLAGS_disable_graph_warmup);
  EXPECT_TRUE(FLAGS_enable_fia_decode);

  EXPECT_EQ(kv_cache_config.kv_cache_dtype(), "auto");
  EXPECT_EQ(kv_cache_config.indexer_cache_dtype(), "auto");
}

TEST(KVCacheConfigTest, ElasticDefaultsRemainImplicitInSerializedConfig) {
  KVCacheConfig config;
  EXPECT_TRUE(config.vmm_elastic());
  EXPECT_EQ(config.vmm_memory_reserve_bytes(), 0);
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("vmm_elastic"));
  EXPECT_FALSE(serialized.contains("vmm_memory_reserve_bytes"));
  const auto& option_names = KVCacheConfig::option_category().option_names;
  EXPECT_NE(std::find(option_names.begin(), option_names.end(), "vmm_elastic"),
            option_names.end());
  EXPECT_NE(
      std::find(
          option_names.begin(), option_names.end(), "vmm_memory_reserve_bytes"),
      option_names.end());
}

TEST(KVCacheConfigTest, ReadsAndExportsElasticMemoryOptionsFromJson) {
  google::FlagSaver flag_saver;
  const JsonReader json = config::parse_json_string(
      R"json({"vmm_elastic":false,"vmm_memory_reserve_bytes":67108864})json");
  KVCacheConfig config;
  config.from_json(json);
  config.validate();
  EXPECT_FALSE(config.vmm_elastic());
  EXPECT_EQ(config.vmm_memory_reserve_bytes(), 67108864);
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config.append_config_json(serialized);
  EXPECT_EQ(serialized.at("vmm_elastic"), false);
  EXPECT_EQ(serialized.at("vmm_memory_reserve_bytes"), 67108864);
}

TEST(KVCacheConfigTest, ElasticCommandLineOptionsOverrideJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("vmm_elastic", "false");
  google::SetCommandLineOption("vmm_memory_reserve_bytes", "2048");
  KVCacheConfig config;
  config.from_flags();
  const JsonReader json = config::parse_json_string(
      R"json({"vmm_elastic":true,"vmm_memory_reserve_bytes":4096})json");
  config.from_json(json);
  EXPECT_FALSE(config.vmm_elastic());
  EXPECT_EQ(config.vmm_memory_reserve_bytes(), 2048);
}

TEST(KVCacheConfigTest, StartupTimeoutDefaultIsRegisteredForHelp) {
  const KVCacheConfig config;
  EXPECT_EQ(config.vmm_startup_timeout_ms(), 120000);
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("vmm_startup_timeout_ms"));

  google::CommandLineFlagInfo flag_info;
  ASSERT_TRUE(
      google::GetCommandLineFlagInfo("vmm_startup_timeout_ms", &flag_info));
  EXPECT_EQ(flag_info.type, "int32");
  EXPECT_EQ(flag_info.default_value, "120000");
  const auto& option_names = KVCacheConfig::option_category().option_names;
  EXPECT_NE(
      std::find(
          option_names.begin(), option_names.end(), "vmm_startup_timeout_ms"),
      option_names.end());
}

TEST(KVCacheConfigTest, StartupTimeoutRoundTripsThroughJson) {
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  {
    google::FlagSaver flag_saver;
    KVCacheConfig config;
    config.from_json(config::parse_json_string(
        R"json({"vmm_startup_timeout_ms":45000})json"));
    config.validate();
    EXPECT_EQ(config.vmm_startup_timeout_ms(), 45000);
    config.append_config_json(serialized);
    ASSERT_EQ(serialized.at("vmm_startup_timeout_ms"), 45000);
  }

  // Restore flag metadata before simulating a fresh startup from the dump.
  google::FlagSaver flag_saver;
  KVCacheConfig restored;
  restored.from_flags();
  restored.from_json(config::parse_json_string(serialized.dump()));
  restored.validate();
  EXPECT_EQ(restored.vmm_startup_timeout_ms(), 45000);
}

TEST(KVCacheConfigTest, ExplicitDefaultStartupTimeoutOverridesJson) {
  google::FlagSaver flag_saver;
  ASSERT_FALSE(
      google::SetCommandLineOption("vmm_startup_timeout_ms", "120000").empty());
  KVCacheConfig config;
  config.from_flags();
  EXPECT_EQ(config.vmm_startup_timeout_ms(), 120000);
  config.from_json(
      config::parse_json_string(R"json({"vmm_startup_timeout_ms":45000})json"));
  config.validate();
  EXPECT_EQ(config.vmm_startup_timeout_ms(), 120000);
}

TEST(KVCacheConfigValidationTest, RejectsNonpositiveStartupTimeout) {
  for (int32_t timeout_ms : {int32_t{0}, int32_t{-1}}) {
    EXPECT_DEATH(
        {
          KVCacheConfig config;
          config.vmm_startup_timeout_ms(timeout_ms);
          config.validate();
        },
        "vmm_startup_timeout_ms must be positive");
  }
}

TEST(KVCacheConfigValidationTest, ElasticVmmAllowsUnsetUtilizationCeiling) {
  KVCacheConfig config;
  config.enable_vmm_kvcache(true)
      .vmm_elastic(true)
      .max_memory_utilization(0.0)
      .vmm_memory_reserve_bytes(0)
      .max_cache_size(0);
  config.validate();
  config.max_memory_utilization(1.0);
  config.validate();
}

TEST(KVCacheConfigValidationTest, RejectsUnsetCeilingOutsideElasticVmm) {
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.enable_vmm_kvcache(false).max_memory_utilization(0.0);
        config.validate();
      },
      "Physical KV cache and fixed VMM require positive utilization");
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.enable_vmm_kvcache(true)
            .vmm_elastic(false)
            .max_memory_utilization(0.0);
        config.validate();
      },
      "Physical KV cache and fixed VMM require positive utilization");
}

TEST(KVCacheConfigValidationTest, RejectsInvalidUtilizationCeilings) {
  const std::vector<double> invalid_ratios = {
      -0.01,
      1.01,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity()};
  for (double ratio : invalid_ratios) {
    EXPECT_DEATH(
        {
          KVCacheConfig config;
          config.enable_vmm_kvcache(true)
              .vmm_elastic(true)
              .max_memory_utilization(ratio);
          config.validate();
        },
        "max_memory_utilization");
  }
}

TEST(KVCacheConfigValidationTest, RejectsNegativeMemoryReserveAndCacheLimits) {
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.vmm_memory_reserve_bytes(-1);
        config.validate();
      },
      "vmm_memory_reserve_bytes");
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.max_cache_size(-1);
        config.validate();
      },
      "max_cache_size");
  for (int64_t page_size : {int64_t{0}, int64_t{-1}}) {
    EXPECT_DEATH(
        {
          KVCacheConfig config;
          config.phy_page_granularity_size(page_size);
          config.validate();
        },
        "phy_page_granularity_size");
  }
}

TEST(KVCacheConfigValidationTest, AcceptsSupportedIndexerCacheDtypes) {
  KVCacheConfig config;

  config.indexer_cache_dtype("auto");
  config.validate();

  config.indexer_cache_dtype("int8");
  config.validate();
}

TEST(KVCacheConfigValidationTest, RejectsUnsupportedIndexerCacheDtypes) {
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.indexer_cache_dtype("fp8");
        config.validate();
      },
      "indexer_cache_dtype.*auto.*int8");
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.indexer_cache_dtype("INT8");
        config.validate();
      },
      "indexer_cache_dtype.*auto.*int8");
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.indexer_cache_dtype(" int8 ");
        config.validate();
      },
      "indexer_cache_dtype.*auto.*int8");
}

TEST(ConfigJsonTest, ParallelConfigHandlesKvSplitSize) {
  google::FlagSaver flag_saver;
  const JsonReader json = config::parse_json_string(
      R"json({"cp_size": 1, "kv_split_size": 2})json");
  ParallelConfig parallel_config;
  parallel_config.from_json(json);

  EXPECT_EQ(parallel_config.cp_size(), 1);
  EXPECT_EQ(parallel_config.kv_split_size(), 2);
  EXPECT_EQ(parallel_config.kv_split_size_effective(), 2);
}

TEST(KVCacheStoreConfigTest, CommandLineStoreOverridesFileAsOneObject) {
  google::FlagSaver flag_saver;
  ASSERT_FALSE(
      google::SetCommandLineOption(
          "kv_store_config", R"({"backend":"lmcache","endpoint":"cache:5555"})")
          .empty());
  KVCacheStoreConfig store;
  store.from_flags();
  store.from_json(config::parse_json_string(R"({
    "host_blocks_factor":4,
    "kv_store_config":{"endpoint":"master:50051","protocol":"rdma"}
  })"));
  EXPECT_TRUE(store.enable_kvcache_store());
  EXPECT_EQ(store.store_backend(), "lmcache");
  EXPECT_EQ(store.store_master_server_address(), "cache:5555");
  EXPECT_EQ(store.store_protocol(), "tcp");
  EXPECT_EQ(store.max_inflight_lookups(), 128u);
  EXPECT_EQ(store.host_blocks_factor(), 4.0);
  nlohmann::ordered_json dump;
  store.append_config_json(dump);
  EXPECT_EQ(dump.at("kv_store_config").size(), 2u);
  EXPECT_FALSE(dump.contains("store_backend"));
}

TEST(KVCacheStoreConfigTest, LMCacheOptionsRoundTrip) {
  google::FlagSaver flag_saver;
  KVCacheStoreConfig store;
  store.from_json(config::parse_json_string(R"({
    "kv_store_config":{"backend":"lmcache","endpoint":"cache:8080",
                       "max_inflight_lookups":16,
                       "protocol":"rdma","rdma_devices":"mlx5_0,mlx5_1"}
  })"));
  nlohmann::ordered_json dump;
  store.append_config_json(dump);
  KVCacheStoreConfig loaded;
  loaded.from_json(config::parse_json_string(dump.dump()));
  EXPECT_EQ(loaded.store_backend(), "lmcache");
  EXPECT_EQ(loaded.max_inflight_lookups(), 16u);
  EXPECT_EQ(loaded.store_protocol(), "rdma");
  EXPECT_EQ(loaded.store_rdma_devices(), "mlx5_0,mlx5_1");
}

TEST(KVCacheStoreConfigTest, RejectsInvalidLMCacheLookupLimits) {
  google::FlagSaver flag_saver;
  for (const char* limit : {"0", "-1", "1.5", "4294967296", R"("8")"}) {
    SCOPED_TRACE(limit);
    const std::string input =
        std::string(
            R"({"backend":"lmcache","endpoint":"cache:8080","max_inflight_lookups":)") +
        limit + "}";
    ASSERT_FALSE(
        google::SetCommandLineOption("kv_store_config", input.c_str()).empty());
    EXPECT_DEATH(KVCacheStoreConfig().from_flags(), "max_inflight_lookups");
  }
}

TEST(KVCacheStoreConfigTest, MooncakeStoreObjectRoundTrips) {
  google::FlagSaver flag_saver;
  KVCacheStoreConfig store;
  store.from_json(config::parse_json_string(R"({
    "kv_store_config":{
      "endpoint":"etcd://master1:2379;master2:2379",
      "protocol":"rdma","rdma_devices":"mlx5_0,mlx5_1",
      "metadata_server":"P2PHANDSHAKE","local_hostname":"worker:12345"
    }
  })"));
  nlohmann::ordered_json dump;
  store.append_config_json(dump);
  KVCacheStoreConfig loaded;
  loaded.from_json(config::parse_json_string(dump.dump()));
  EXPECT_TRUE(loaded.enable_kvcache_store());
  EXPECT_EQ(loaded.store_backend(), "mooncake");
  EXPECT_EQ(loaded.store_master_server_address(),
            "etcd://master1:2379;master2:2379");
  EXPECT_EQ(loaded.store_protocol(), "rdma");
  EXPECT_EQ(loaded.store_rdma_devices(), "mlx5_0,mlx5_1");
  EXPECT_EQ(loaded.store_metadata_server(), "P2PHANDSHAKE");
  EXPECT_EQ(loaded.store_local_hostname(), "worker:12345");
}

TEST(KVCacheStoreConfigTest, RejectsInvalidStoreObjectsAtStartup) {
  google::FlagSaver flag_saver;
  for (
      const char* input :
      {"[]",
       "{",
       R"({"backend":"lmcache"})",
       R"({"backend":"other","endpoint":"cache:5555"})",
       R"({"endpoint":123})",
       R"({"endpoint":"master:50051","max_inflight_lookups":8})",
       R"({"endpoint":"cache:5555","extra":"bad"})",
       R"({"endpoint":"cache:5555","backend":"lmcache","metadata_server":"x"})",
       R"({"endpoint":"cache:5555","backend":"lmcache","rdma_devices":"hca"})"}) {
    SCOPED_TRACE(input);
    ASSERT_FALSE(
        google::SetCommandLineOption("kv_store_config", input).empty());
    EXPECT_DEATH(KVCacheStoreConfig().from_flags(), "kv_store_config");
  }
}

TEST(KVCacheStoreConfigTest, StoreIsOffWithoutConfig) {
  google::FlagSaver flag_saver;
  KVCacheStoreConfig store;
  store.from_flags();
  store.from_json(config::parse_json_string(R"({"host_blocks_factor":4})"));
  EXPECT_FALSE(store.enable_kvcache_store());
  EXPECT_EQ(store.store_backend(), "mooncake");
  nlohmann::ordered_json dump;
  store.append_config_json(dump);
  EXPECT_FALSE(dump.contains("kv_store_config"));
  EXPECT_EQ(dump.at("host_blocks_factor"), 4.0);
}

TEST(KVCacheStoreConfigTest, RejectsObsoleteConnectionFlagsAndFileKeys) {
  google::CommandLineFlagInfo info;
  for (const char* name : {"enable_kvcache_store",
                           "store_backend",
                           "store_protocol",
                           "store_rdma_devices",
                           "store_master_server_address",
                           "store_metadata_server",
                           "store_local_hostname"}) {
    EXPECT_FALSE(google::GetCommandLineFlagInfo(name, &info)) << name;
  }
  const auto file = config::parse_json_string(
      R"({"enable_kvcache_store":true,"store_backend":"lmcache"})");
  EXPECT_DEATH(KVCacheStoreConfig().from_json(file), "kv_store_config");
}

TEST(ConfigJsonTest, RegistersContextParallelCommandLineOptions) {
  google::CommandLineFlagInfo flag_info;
  EXPECT_TRUE(google::GetCommandLineFlagInfo("cp_size", &flag_info));
  EXPECT_EQ(flag_info.default_value, "1");
  EXPECT_TRUE(google::GetCommandLineFlagInfo("kv_split_size", &flag_info));
  EXPECT_EQ(flag_info.default_value, "1");

  const std::string removed_flag = std::string("enable_") + "prefill_sp";
  EXPECT_FALSE(
      google::GetCommandLineFlagInfo(removed_flag.c_str(), &flag_info));
}

TEST(ConfigJsonTest, RegistersExplicitFiaDecodeCommandLineOption) {
  google::CommandLineFlagInfo flag_info;
  EXPECT_TRUE(google::GetCommandLineFlagInfo("enable_fia_decode", &flag_info));
  EXPECT_EQ(flag_info.default_value, "false");
  EXPECT_FALSE(
      google::GetCommandLineFlagInfo("disable_fia_decode", &flag_info));

  const ExecutionConfig execution_config;
  EXPECT_FALSE(execution_config.enable_fia_decode());
}

TEST(ConfigJsonTest, LoadJsonFileReadsConfigFixture) {
  google::FlagSaver flag_saver;
  const std::filesystem::path config_path = config_test_file_path();
  ASSERT_TRUE(std::filesystem::exists(config_path)) << config_path;

  const JsonReader json = config::load_json_file(config_path.string());

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  LoadConfig load_config;
  load_config.from_flags();
  load_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  EXPECT_EQ(kv_cache_config.block_size(), 24);
  EXPECT_EQ(kv_cache_config.max_cache_size(), 1048576);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.65);
  EXPECT_EQ(kv_cache_config.kv_cache_dtype(), "int8");
  EXPECT_EQ(kv_cache_config.indexer_cache_dtype(), "int8");
  EXPECT_FALSE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(kv_cache_config.xxh3_128bits_seed(), 2048);
  EXPECT_TRUE(kv_cache_config.enable_vmm_kvcache());
  EXPECT_TRUE(load_config.enable_vmm_weights());
  EXPECT_EQ(kv_cache_config.phy_page_granularity_size(), 4096);

  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 2048);
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 32);
  EXPECT_TRUE(scheduler_config.enable_schedule_overlap());
  EXPECT_DOUBLE_EQ(scheduler_config.prefill_scheduling_memory_usage_threshold(),
                   0.75);
  EXPECT_FALSE(scheduler_config.enable_chunked_prefill());
  EXPECT_EQ(scheduler_config.max_tokens_per_chunk_for_prefill(), 512);
  EXPECT_EQ(scheduler_config.chunked_match_frequency(), 3);
  EXPECT_EQ(scheduler_config.priority_strategy(), "priority");
  EXPECT_DOUBLE_EQ(scheduler_config.aggressive_coeff(), 1.5);
  EXPECT_DOUBLE_EQ(scheduler_config.starve_threshold(), 2.0);
  EXPECT_FALSE(scheduler_config.enable_starve_prevent());
}

TEST(ConfigJsonTest, InitializeLoadsConfigJsonFileFromFlag) {
  google::FlagSaver flag_saver;
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() / "xllm_config_json_test.json";
  write_config_file(config_path, kInlineConfig);

  FLAGS_config_json_file = config_path.string();

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize(ParallelConfig{});

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);

  std::filesystem::remove(config_path);
}

TEST(ConfigJsonTest, InitializeReusesCachedConfigJsonForSameFile) {
  google::FlagSaver flag_saver;
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_json_test_cached.json";
  write_config_file(config_path, kInlineConfig);

  FLAGS_config_json_file = config_path.string();

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize(ParallelConfig{});

  write_config_file(config_path, kUpdatedConfig);

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);

  std::filesystem::remove(config_path);
}

TEST(ConfigJsonTest, MalformedJsonFileKeepsFlagDefaults) {
  google::FlagSaver flag_saver;
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_json_test_malformed.json";
  write_config_file(config_path, kMalformedConfig);

  FLAGS_config_json_file = config_path.string();

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize(ParallelConfig{});

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 128);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 10240);

  std::filesystem::remove(config_path);
}

TEST(ConfigJsonTest, MissingJsonFileKeepsFlagDefaults) {
  google::FlagSaver flag_saver;
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_json_test_missing.json";
  std::filesystem::remove(config_path);

  FLAGS_config_json_file = config_path.string();

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize(ParallelConfig{});

  KVCacheStoreConfig kv_cache_store_config;
  kv_cache_store_config.initialize();

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 128);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.8);
  EXPECT_EQ(kv_cache_store_config.prefetch_timeout(), 120000u);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 10240);
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 200);
}

TEST(ConfigPrecedenceTest, CommandLineFlagOverridesJson) {
  // FlagSaver restores both flag values and their is_default bit, so the
  // simulated command-line flags below do not leak into other tests.
  google::FlagSaver flag_saver;

  // Simulate `--block_size=64 --max_tokens_per_batch=2048 --model_impl=native`.
  google::SetCommandLineOption("block_size", "64");
  google::SetCommandLineOption("max_memory_utilization", "0.7");
  google::SetCommandLineOption("max_tokens_per_batch", "2048");
  google::SetCommandLineOption("model_impl", "native");

  // kInlineConfig sets block_size=16, max_memory_utilization=0.5,
  // max_tokens_per_batch=8192, and model_impl="py": all conflict with the
  // command-line values above.
  const JsonReader json = config::parse_json_string(kInlineConfig);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  ModelConfig model_config;
  model_config.from_flags();
  model_config.from_json(json);

  // CLI > Config: the command-line value wins over the JSON entry.
  EXPECT_EQ(kv_cache_config.block_size(), 64);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.7);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 2048);
  EXPECT_EQ(model_config.model_impl(), "native");

  // The FLAGS_ writeback must not clobber the command-line value either.
  EXPECT_EQ(FLAGS_block_size, 64);
  EXPECT_EQ(FLAGS_max_tokens_per_batch, 2048);
  EXPECT_EQ(FLAGS_model_impl, "native");
}

TEST(ConfigPrecedenceTest, JsonOverridesDefaultWhenFlagUnspecified) {
  google::FlagSaver flag_saver;

  const JsonReader json = config::parse_json_string(kInlineConfig);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  // Config > Defaults.
  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.5);
  EXPECT_FALSE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 64);
}

TEST(ConfigPrecedenceTest, OmitsDefaultMemoryUtilizationFromSerializedConfig) {
  google::FlagSaver flag_saver;
  KVCacheConfig kv_cache_config;
  const JsonReader json = config::parse_json_string(R"json({})json");

  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  kv_cache_config.append_config_json(serialized);
  EXPECT_FALSE(serialized.contains("max_memory_utilization"));
}

TEST(ConfigPrecedenceTest, PreservesZeroMemoryUtilizationOnRoundTrip) {
  nlohmann::ordered_json serialized = nlohmann::ordered_json::object();
  {
    google::FlagSaver flag_saver;
    KVCacheConfig kv_cache_config;
    kv_cache_config.from_flags();
    kv_cache_config.from_json(
        config::parse_json_string(R"json({"max_memory_utilization":0})json"));
    kv_cache_config.append_config_json(serialized);
  }

  // Reload as a new startup, before JSON values have been written to gflags.
  google::FlagSaver flag_saver;
  KVCacheConfig restored;
  restored.from_flags();
  restored.from_json(config::parse_json_string(serialized.dump()));
  EXPECT_DOUBLE_EQ(restored.max_memory_utilization(), 0.0);
}

TEST(ConfigPrecedenceTest, KeepsDefaultWhenNeitherCliNorJson) {
  google::FlagSaver flag_saver;

  // Config flags are process-global; pin the flags asserted below to their
  // DEFINE_ defaults so this test is self-contained regardless of sibling
  // tests. FlagSaver reverts these resets when the test ends.
  FLAGS_enable_prefix_cache = true;
  FLAGS_max_seqs_per_batch = 200;
  FLAGS_priority_strategy = "fcfs";

  // kUpdatedConfig only carries block_size and max_tokens_per_batch, so
  // unrelated properties fall back to their defaults.
  const JsonReader json = config::parse_json_string(kUpdatedConfig);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  EXPECT_TRUE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 200);
  EXPECT_EQ(scheduler_config.priority_strategy(), "fcfs");
}

TEST(ConfigPrecedenceTest, InitializeAppliesCliOverConfigOverDefault) {
  google::FlagSaver flag_saver;

  // Pin the default-asserted flag so this test is self-contained regardless of
  // sibling tests; FlagSaver reverts it on exit.
  FLAGS_chunked_match_frequency = 2;

  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_precedence_test.json";
  write_config_file(config_path, kInlineConfig);

  // Command line overrides block_size; JSON still supplies the rest.
  google::SetCommandLineOption("block_size", "64");
  FLAGS_config_json_file = config_path.string();

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize(ParallelConfig{});

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 64);               // CLI    > Config
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);  // Config > Default
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 64);      // Config > Default
  EXPECT_EQ(scheduler_config.chunked_match_frequency(), 2);  // Default

  std::filesystem::remove(config_path);
}

TEST(SpeculativeConfigTest, ExplicitTokensOverrideCheckpoint) {
  google::FlagSaver flag_saver;
  const auto dir =
      std::filesystem::temp_directory_path() / "xllm_speculative_tokens_test";
  std::filesystem::create_directories(dir);
  const auto checkpoint = dir / "config.json";
  const auto config_path = dir / "startup.json";
  write_config_file(checkpoint,
                    /*config_json=*/R"({"dflash_config":{"block_size":8}})");
  write_config_file(config_path,
                    /*config_json=*/R"({"num_speculative_tokens":3})");

  FLAGS_config_json_file.clear();
  FLAGS_draft_model = dir.string();
  FLAGS_num_speculative_tokens = -1;
  FLAGS_speculative_algorithm = "MTP";
  const auto load = [] {
    return config::build_speculative_config(
        config::FlagInputSnapshot::capture(), config::get_parsed_json_config());
  };
  auto config = load();
  EXPECT_EQ(config.num_speculative_tokens(), 0);

  FLAGS_speculative_algorithm = "DFlash2";
  config = load();
  EXPECT_EQ(config.num_speculative_tokens(), 7);

  FLAGS_speculative_algorithm = "DSpark";
  config = load();
  EXPECT_EQ(config.num_speculative_tokens(), 0);
  write_config_file(checkpoint, /*config_json=*/R"({"dspark_block_size":5})");
  config = load();
  EXPECT_EQ(config.num_speculative_tokens(), 5);

  FLAGS_config_json_file = config_path.string();
  config = load();
  EXPECT_EQ(config.num_speculative_tokens(), 3);
  google::SetCommandLineOption(/*name=*/"num_speculative_tokens",
                               /*value=*/"0");
  config = load();
  EXPECT_EQ(config.num_speculative_tokens(), 0);
  nlohmann::ordered_json resolved;
  config.append_config_json(resolved);
  EXPECT_EQ(resolved.at(/*key=*/"num_speculative_tokens"), 0);

  std::filesystem::remove(config_path);
  std::filesystem::remove(checkpoint);
  std::filesystem::remove(dir);
}

TEST(VirtualMemoryConfigTest, JsonLoadsAndExportsIndependentMemoryModes) {
  for (const bool enable_kvcache : {false, true}) {
    for (const bool enable_weights : {false, true}) {
      google::FlagSaver flag_saver;
      SCOPED_TRACE(nlohmann::json({{"enable_vmm_kvcache", enable_kvcache},
                                   {"enable_vmm_weights", enable_weights}})
                       .dump());
      const JsonReader json = config::parse_json_string(
          nlohmann::json(
              {{"enable_vmm_kvcache", enable_kvcache},
               {"enable_vmm_weights", enable_weights},
               {"worker_memory_master_node_addr", "192.0.2.1:19889"}})
              .dump());
      KVCacheConfig kv_cache_config;
      LoadConfig load_config;
      DistributedConfig distributed_config;

      kv_cache_config.from_json(json);
      load_config.from_json(json);
      distributed_config.from_json(json);

      EXPECT_EQ(kv_cache_config.enable_vmm_kvcache(), enable_kvcache);
      EXPECT_EQ(load_config.enable_vmm_weights(), enable_weights);
      EXPECT_EQ(distributed_config.worker_memory_master_node_addr(),
                "192.0.2.1:19889");

      nlohmann::ordered_json exported = nlohmann::ordered_json::object();
      kv_cache_config.append_config_json(exported);
      load_config.append_config_json(exported);
      distributed_config.append_config_json(exported);
      EXPECT_EQ(exported.value("enable_vmm_kvcache", false), enable_kvcache);
      EXPECT_EQ(exported.value("enable_vmm_weights", false), enable_weights);
      EXPECT_EQ(exported.contains("enable_vmm_kvcache"), enable_kvcache);
      EXPECT_EQ(exported.contains("enable_vmm_weights"), enable_weights);
      EXPECT_EQ(
          exported.at("worker_memory_master_node_addr").get<std::string>(),
          "192.0.2.1:19889");
      EXPECT_FALSE(exported.contains("enable_virtual_memory"));
      EXPECT_FALSE(exported.contains("enable_xtensor"));
      EXPECT_FALSE(exported.contains("xtensor_master_node_addr"));
      EXPECT_FALSE(exported.contains("virtual_memory_master_node_addr"));
    }
  }
}

TEST(VirtualMemoryConfigTest, JsonPreservesExplicitFalseAndEmptyValues) {
  google::FlagSaver flag_saver;
  const JsonReader json = config::parse_json_string(R"json({
    "enable_vmm_kvcache": false,
    "enable_vmm_weights": false,
    "worker_memory_master_node_addr": ""
  })json");
  KVCacheConfig kv_cache_config;
  kv_cache_config.enable_vmm_kvcache(true);
  LoadConfig load_config;
  load_config.enable_vmm_weights(true);
  DistributedConfig distributed_config;

  kv_cache_config.from_json(json);
  load_config.from_json(json);
  distributed_config.from_json(json);

  EXPECT_FALSE(kv_cache_config.enable_vmm_kvcache());
  EXPECT_FALSE(load_config.enable_vmm_weights());
  EXPECT_TRUE(distributed_config.worker_memory_master_node_addr().empty());
}

TEST(VirtualMemoryConfigTest, CommandLineOptionsOverrideJsonIndependently) {
  for (const bool enable_kvcache : {false, true}) {
    for (const bool enable_weights : {false, true}) {
      google::FlagSaver flag_saver;
      ASSERT_FALSE(google::SetCommandLineOption(
                       "enable_vmm_kvcache", enable_kvcache ? "true" : "false")
                       .empty());
      ASSERT_FALSE(google::SetCommandLineOption(
                       "enable_vmm_weights", enable_weights ? "true" : "false")
                       .empty());
      ASSERT_FALSE(google::SetCommandLineOption(
                       "worker_memory_master_node_addr", "192.0.2.2:19889")
                       .empty());
      const JsonReader json = config::parse_json_string(
          nlohmann::json(
              {{"enable_vmm_kvcache", !enable_kvcache},
               {"enable_vmm_weights", !enable_weights},
               {"worker_memory_master_node_addr", "192.0.2.1:19889"}})
              .dump());
      KVCacheConfig kv_cache_config;
      LoadConfig load_config;
      DistributedConfig distributed_config;

      kv_cache_config.from_flags();
      load_config.from_flags();
      distributed_config.from_flags();
      kv_cache_config.from_json(json);
      load_config.from_json(json);
      distributed_config.from_json(json);

      EXPECT_EQ(kv_cache_config.enable_vmm_kvcache(), enable_kvcache);
      EXPECT_EQ(load_config.enable_vmm_weights(), enable_weights);
      EXPECT_EQ(distributed_config.worker_memory_master_node_addr(),
                "192.0.2.2:19889");
    }
  }
}

TEST(VirtualMemoryConfigTest, RegistersMemoryOptionsWithoutLegacyAliases) {
  google::CommandLineFlagInfo flag_info;
  for (const std::string& name : {"enable_vmm_kvcache", "enable_vmm_weights"}) {
    ASSERT_TRUE(google::GetCommandLineFlagInfo(name.c_str(), &flag_info));
    EXPECT_EQ(flag_info.default_value, "false");
  }
  EXPECT_FALSE(
      google::GetCommandLineFlagInfo("enable_virtual_memory", &flag_info));
  ASSERT_TRUE(google::GetCommandLineFlagInfo("worker_memory_master_node_addr",
                                             &flag_info));
  EXPECT_EQ(flag_info.default_value, "127.0.0.1:19889");
  EXPECT_FALSE(google::GetCommandLineFlagInfo("enable_xtensor", &flag_info));
  EXPECT_FALSE(
      google::GetCommandLineFlagInfo("xtensor_master_node_addr", &flag_info));
  EXPECT_FALSE(google::GetCommandLineFlagInfo("virtual_memory_master_node_addr",
                                              &flag_info));
  const KVCacheConfig kv_cache_config;
  const LoadConfig load_config;
  EXPECT_FALSE(kv_cache_config.enable_vmm_kvcache());
  EXPECT_FALSE(load_config.enable_vmm_weights());
  const std::vector<std::string>& kv_options =
      KVCacheConfig::option_category().option_names;
  EXPECT_NE(
      std::find(kv_options.begin(), kv_options.end(), "enable_vmm_kvcache"),
      kv_options.end());
  EXPECT_EQ(
      std::find(kv_options.begin(), kv_options.end(), "enable_vmm_weights"),
      kv_options.end());
  EXPECT_EQ(
      std::find(kv_options.begin(), kv_options.end(), "enable_virtual_memory"),
      kv_options.end());
  EXPECT_EQ(std::find(kv_options.begin(), kv_options.end(), "enable_xtensor"),
            kv_options.end());
  const std::vector<std::string>& load_options =
      LoadConfig::option_category().option_names;
  EXPECT_NE(
      std::find(load_options.begin(), load_options.end(), "enable_vmm_weights"),
      load_options.end());
  EXPECT_EQ(
      std::find(load_options.begin(), load_options.end(), "enable_vmm_kvcache"),
      load_options.end());
  EXPECT_EQ(
      std::find(
          load_options.begin(), load_options.end(), "enable_virtual_memory"),
      load_options.end());
  const std::vector<std::string>& distributed_options =
      DistributedConfig::option_category().option_names;
  EXPECT_NE(std::find(distributed_options.begin(),
                      distributed_options.end(),
                      "worker_memory_master_node_addr"),
            distributed_options.end());
  EXPECT_EQ(std::find(distributed_options.begin(),
                      distributed_options.end(),
                      "xtensor_master_node_addr"),
            distributed_options.end());
  EXPECT_EQ(std::find(distributed_options.begin(),
                      distributed_options.end(),
                      "virtual_memory_master_node_addr"),
            distributed_options.end());
}

TEST(ConfigJsonTest, DumpStartupConfigSkipsWhenDisabled) {
  const std::filesystem::path dump_path =
      std::filesystem::temp_directory_path() /
      "xllm_dump_config_json_test_disabled.json";
  std::filesystem::remove(dump_path);
  google::FlagSaver flag_saver;
  FLAGS_dump_config_json_file = dump_path.string();
  FLAGS_enable_dump_config_json = false;

  config::dump_startup_config();

  EXPECT_FALSE(std::filesystem::exists(dump_path));
}

TEST(ConfigJsonTest, DumpStartupConfigWritesNonDefaultValuesOnly) {
  const std::filesystem::path dump_path =
      std::filesystem::temp_directory_path() /
      "xllm_dump_config_json_test_non_default.json";
  std::filesystem::remove(dump_path);
  google::FlagSaver flag_saver;
  FLAGS_dump_config_json_file = dump_path.string();
  StartupConfigGuard startup_config_guard;

  ModelConfig::get_instance().model_impl("python").python_model_path(
      "/tmp/xllm-python-model");
  ExecutionConfig::get_instance()
      .enable_torch_compile(/*value=*/true)
      .enable_fia_decode(true);
  KVCacheConfig::get_instance().block_size(256).enable_prefix_cache(false);
  SchedulerConfig::get_instance()
      .max_tokens_per_batch(2048)
      .max_seqs_per_batch(128)
      .enable_chunked_prefill(false);
  FLAGS_enable_dump_config_json = true;

  config::dump_startup_config();

  ASSERT_TRUE(std::filesystem::exists(dump_path));
  const nlohmann::ordered_json config_json = read_json_file(dump_path);
  EXPECT_EQ(config_json.at("model_impl").get<std::string>(), "python");
  EXPECT_TRUE(config_json.at(/*key=*/"enable_torch_compile").get<bool>());
  EXPECT_TRUE(config_json.at("enable_fia_decode").get<bool>());
  EXPECT_EQ(config_json.at("block_size").get<int32_t>(), 256);
  EXPECT_FALSE(config_json.at("enable_prefix_cache").get<bool>());
  EXPECT_EQ(config_json.at("max_tokens_per_batch").get<int32_t>(), 2048);
  EXPECT_EQ(config_json.at("max_seqs_per_batch").get<int32_t>(), 128);
  EXPECT_FALSE(config_json.at("enable_chunked_prefill").get<bool>());

  // model and python_model_path are command-line-only: never dumped, even when
  // set to a non-default value.
  EXPECT_FALSE(config_json.contains("model"));
  EXPECT_FALSE(config_json.contains("python_model_path"));
  EXPECT_FALSE(config_json.contains("max_cache_size"));
  EXPECT_FALSE(config_json.contains("kv_cache_dtype"));
  EXPECT_FALSE(config_json.contains("indexer_cache_dtype"));
  EXPECT_FALSE(config_json.contains("priority_strategy"));

  std::filesystem::remove(dump_path);
}

}  // namespace
}  // namespace xllm
