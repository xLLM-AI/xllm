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

#include <glog/logging.h>
#include <pybind11/pybind11.h>

#include <memory>

#include "xllm-omni/api_service/dit_api_service.h"
#include "xllm-omni/core/distributed_runtime/dit_master.h"
#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm-omni/core/framework/model_loader/dit_model_loader.h"
#include "xllm/core/common/native_library.h"
#include "xllm/core/framework/config/model_config.h"
#include "xllm/server/server_backend.h"

DEFINE_NATIVE_LIBRARY()

namespace xllm_omni {
namespace {
namespace py = pybind11;

bool startup(bool selected) {
  const auto& model_config = xllm::ModelConfig::get_instance();
  const auto& dit_config = DiTConfig::get_instance();
  CHECK(selected || dit_config.dit_vae_decode_dtype() == "fp32")
      << "Non-default dit_vae_decode_dtype requires the DiT backend";
  const bool rainfusion = dit_config.dit_sparse_attention_enabled() &&
                          dit_config.dit_sparse_attention_sparsity() > 0.0;
  if (selected &&
      xllm::ModelConfig::is_python_model_impl(model_config.model_impl()) &&
      (dit_config.dit_laser_attention_enabled() || rainfusion)) {
    try {
      py::module_::import("xllm.python.dit").attr("configure_mindiesd_ops")();
    } catch (const py::error_already_set& error) {
      LOG(ERROR) << error.what();
      return false;
    }
  }
  return true;
}

std::unique_ptr<xllm::Master> make_master(const xllm::Options& options) {
  return std::make_unique<DiTMaster>(options);
}

std::unique_ptr<xllm::APIService> make_service(
    xllm::Master* master,
    const std::vector<std::string>& names,
    const std::vector<std::string>& repositories,
    const std::vector<std::string>& versions) {
  return std::make_unique<DiTAPIService>(
      static_cast<DiTMaster*>(master), names, repositories, versions);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) const xllm::ServerBackend*
xllm_server_backend() {
  static const xllm::ServerBackend backend{
      .name = "dit",
      .options = DiTConfig::option_category(),
      .supports = is_dit_checkpoint,
      .initialize_config = [] { DiTConfig::get_instance().initialize(); },
      .append_config =
          [](nlohmann::ordered_json& config) {
            DiTConfig::get_instance().append_config_json(config);
          },
      .startup = startup,
      .create_master = make_master,
      .create_service = make_service};
  return &backend;
}

}  // namespace xllm_omni
