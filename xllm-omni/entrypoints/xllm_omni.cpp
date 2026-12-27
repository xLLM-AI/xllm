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
#include <pybind11/stl.h>

#include <cstdint>
#include <string>
#include <vector>

#include "xllm-omni/core/distributed_runtime/dit_master.h"
#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm-omni/core/framework/model/dit_model_policy.h"
#include "xllm-omni/server/xllm_omni_server.h"
#include "xllm/core/framework/config/config_utils.h"
#include "xllm/core/framework/config/model_config.h"
#include "xllm/server/server_startup.h"

namespace xllm_omni {
namespace {
namespace py = pybind11;

bool configure_attention(const DiTConfig& config) {
  const bool rainfusion = config.dit_sparse_attention_enabled() &&
                          config.dit_sparse_attention_sparsity() > 0.0;
  if (!config.dit_laser_attention_enabled() && !rainfusion) {
    return true;
  }

  py::gil_scoped_acquire gil;
  try {
    py::module_::import("xllm_omni.python.dit")
        .attr("configure_mindiesd_ops")();
  } catch (const py::error_already_set& error) {
    LOG(ERROR) << error.what();
    return false;
  }
  return true;
}

int32_t serve_diffusion_model() {
  const auto& model = xllm::ModelConfig::get_instance();
  if (!model.backend().empty()) {
    LOG(ERROR)
        << "Use the xllm executable for language and vision-language models.";
    return 1;
  }
  const auto status = validate_dit_checkpoint(model.model(), model.model_id());
  if (!status.ok()) {
    LOG(ERROR) << status.message();
    return 1;
  }
  auto& config = DiTConfig::get_instance();
  config.initialize();
  if (xllm::ModelConfig::is_python_model_impl(model.model_impl()) &&
      !configure_attention(config)) {
    return 1;
  }

  auto options = xllm::prepare_server_options(/*model_type=*/"");
  if (!options) {
    return 1;
  }
  if (options->node_rank() == 0) {
    xllm::config::dump_startup_config([](nlohmann::ordered_json& json) {
      DiTConfig::get_instance().append_config_json(json);
    });
  }

  DiTMaster master(*options);
  master.run();
  if (options->node_rank() != 0) {
    master.wait();
    return 0;
  }
  XllmOmniServer server(master);
  return server.run() ? 0 : 1;
}

int32_t serve(std::vector<std::string> args) {
  // gflags accepts a mutable, null-terminated argv and may reorder its entries.
  char program[] = "xllm";
  std::vector<char*> argv;
  argv.reserve(args.size() + 2);
  argv.push_back(program);
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);
  return xllm::server_main(static_cast<int>(args.size() + 1),
                           argv.data(),
                           serve_diffusion_model,
                           &DiTConfig::option_category());
}

}  // namespace
}  // namespace xllm_omni

PYBIND11_MODULE(libxllm_omni, module) {
  module.def("serve", &xllm_omni::serve);
}
