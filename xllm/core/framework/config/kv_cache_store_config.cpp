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

#include "core/framework/config/kv_cache_store_config.h"

#include <glog/logging.h>

#include <limits>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_uint32(
    prefetch_timeout,
    120000,
    "Stop KV cache Store prefetch after this timeout in milliseconds; "
    "stalled prefetch streams are closed.");

DEFINE_uint32(prefetch_batch_size,
              2,
              "Prefetch from kvcache store copy batch size.");

DEFINE_uint32(layers_wise_copy_batchs, 4, "Layer wise H2D copy batchs.");

DEFINE_double(host_blocks_factor,
              0.0,
              "Host block factor, e.g. host block num = host_blocks_factor * "
              "hbm block num.");

DEFINE_bool(
    enable_fabric_host_kv,
    false,
    "Use Ascend Fabric block transfers for Host KV offload and restore.");

DEFINE_bool(enable_fabric_prefill_offload,
            true,
            "Write Fabric Host prefixes as their prefill layers finish.");

DEFINE_string(kv_store_config,
              "",
              "Enable Global KV Store with a JSON object containing backend "
              "(mooncake or lmcache) and endpoint.");

DEFINE_bool(enable_control_h2d_block_num,
            false,
            "Whether to control h2d copy block num.");

namespace xllm {

void KVCacheStoreConfig::apply_store_config(const nlohmann::json& settings) {
  CHECK(settings.is_object()) << "kv_store_config must be a JSON object";
  for (const auto& [key, value] : settings.items()) {
    if (key == "max_inflight_lookups") {
      CHECK(value.is_number_unsigned() && value > 0 &&
            value <= std::numeric_limits<uint32_t>::max())
          << "kv_store_config.max_inflight_lookups must be a positive uint32";
      continue;
    }
    CHECK(value.is_string())
        << "kv_store_config." << key << " must be a string";
    CHECK(key == "backend" || key == "endpoint" || key == "protocol" ||
          key == "rdma_devices" || key == "metadata_server" ||
          key == "local_hostname")
        << "Unknown kv_store_config key: " << key;
  }

  const std::string backend = settings.value("backend", "mooncake");
  CHECK(backend == "mooncake" || backend == "lmcache")
      << "kv_store_config.backend must be mooncake or lmcache";
  const std::string endpoint = settings.value("endpoint", "");
  CHECK(!endpoint.empty()) << "kv_store_config requires a nonempty endpoint";
  const std::string protocol = settings.value("protocol", "tcp");
  CHECK(protocol == "tcp" || protocol == "rdma")
      << "kv_store_config.protocol must be tcp or rdma";

  if (backend == "lmcache") {
    CHECK(!settings.contains("metadata_server") &&
          !settings.contains("local_hostname"))
        << "kv_store_config.metadata_server and local_hostname are Mooncake "
           "Store options";
    CHECK(protocol == "rdma" || !settings.contains("rdma_devices"))
        << "kv_store_config.rdma_devices requires protocol=rdma";
  } else {
    CHECK(!settings.contains("max_inflight_lookups"))
        << "kv_store_config.max_inflight_lookups requires backend=lmcache";
  }

  store_backend(backend);
  store_master_server_address(endpoint);
  store_protocol(protocol);
  store_rdma_devices(settings.value("rdma_devices", ""));
  max_inflight_lookups(
      settings.value("max_inflight_lookups", kDefaultMaxInflightLookups));
  store_metadata_server(settings.value("metadata_server", ""));
  store_local_hostname(settings.value("local_hostname", ""));
}

void KVCacheStoreConfig::from_flags() {
  *this = KVCacheStoreConfig{};
  XLLM_CONFIG_ASSIGN_FROM_FLAG(prefetch_timeout);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(prefetch_batch_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(layers_wise_copy_batchs);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(host_blocks_factor);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_fabric_host_kv);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_fabric_prefill_offload);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_control_h2d_block_num);
  if (config::is_flag_specified("kv_store_config")) {
    apply_store_config(
        nlohmann::json::parse(FLAGS_kv_store_config, nullptr, false));
  }
}

void KVCacheStoreConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(prefetch_timeout);
  XLLM_CONFIG_ASSIGN_FROM_JSON(prefetch_batch_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(layers_wise_copy_batchs);
  XLLM_CONFIG_ASSIGN_FROM_JSON(host_blocks_factor);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_fabric_host_kv);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_fabric_prefill_offload);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_control_h2d_block_num);
  // Unknown file keys are otherwise ignored, which would silently disable
  // Store.
  for (const char* key : {"enable_kvcache_store",
                          "store_backend",
                          "store_protocol",
                          "store_rdma_devices",
                          "store_master_server_address",
                          "store_metadata_server",
                          "store_local_hostname"}) {
    CHECK(!json.contains(key)) << "Replace " << key << " with kv_store_config";
  }
  if (!config::is_flag_specified("kv_store_config")) {
    if (const auto* settings = json.resolve("kv_store_config")) {
      apply_store_config(*settings);
    }
  }
}

void KVCacheStoreConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const KVCacheStoreConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, prefetch_timeout);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, prefetch_batch_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, layers_wise_copy_batchs);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, host_blocks_factor);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_fabric_host_kv);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_fabric_prefill_offload);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_control_h2d_block_num);
  if (enable_kvcache_store()) {
    auto& store = config_json["kv_store_config"];
    store["backend"] = store_backend();
    store["endpoint"] = store_master_server_address();
    APPEND_JSON_VALUE_IF_NOT_DEFAULT(
        store, "protocol", store_protocol(), "tcp");
    APPEND_JSON_VALUE_IF_NOT_DEFAULT(
        store, "rdma_devices", store_rdma_devices(), "");
    APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
        store, default_config, max_inflight_lookups);
    APPEND_JSON_VALUE_IF_NOT_DEFAULT(
        store, "metadata_server", store_metadata_server(), "");
    APPEND_JSON_VALUE_IF_NOT_DEFAULT(
        store, "local_hostname", store_local_hostname(), "");
  }
}

KVCacheStoreConfig& KVCacheStoreConfig::get_instance() {
  static KVCacheStoreConfig config;
  return config;
}

void KVCacheStoreConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
}

}  // namespace xllm
