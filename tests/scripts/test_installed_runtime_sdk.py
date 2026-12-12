# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify an installed SDK shares runtime state across native consumers."""

import importlib.metadata
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.environ.get("XLLM_SDK_PREFIX"), "Requires an installed xLLM SDK")
class InstalledRuntimeSdkTest(unittest.TestCase):
    def test_consumers_share_runtime_state_and_embed_python_on_workers(self) -> None:
        prefix = Path(os.environ["XLLM_SDK_PREFIX"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "consumer.cpp").write_text(
                """#include <pybind11/embed.h>
#include "core/framework/config/model_config.h"
#include "models/model_registry.h"
extern "C" const void* config_address() {
  return &xllm::ModelConfig::get_instance();
}
extern "C" void register_schema() {
  xllm::ModelRegistry::register_model_args_loader("sdk_consumer_fixture",
      [](const xllm::JsonReader&, xllm::ModelArgs* args) {
        args->hidden_size(8);
        return true;
      });
}
extern "C" bool python_schema_is_usable() {
  pybind11::gil_scoped_acquire gil;
  auto schema = pybind11::module_::import("dataclasses").attr("make_dataclass")(
      "SdkValue", pybind11::make_tuple("value"));
  return schema(8).attr("value").cast<int32_t>() == 8;
}
""",
                encoding="utf-8",
            )
            (root / "host.cpp").write_text(
                """#include <cstdlib>
#include <dlfcn.h>
#include <thread>
#include "core/framework/config/model_config.h"
#include "models/model_registry.h"
#include "models/py_model_helper.h"
int main(int argc, char* argv[]) {
  if (argc != 2) { return 1; }
  void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) { return 2; }
  using Address = const void* (*)();
  using Register = void (*)();
  using PythonSchema = bool (*)();
  const auto address = reinterpret_cast<Address>(dlsym(library, "config_address"));
  const auto register_schema = reinterpret_cast<Register>(dlsym(library, "register_schema"));
  const auto python_schema = reinterpret_cast<PythonSchema>(dlsym(library, "python_schema_is_usable"));
  if (address == nullptr || register_schema == nullptr || python_schema == nullptr ||
      address() != &xllm::ModelConfig::get_instance()) { return 3; }
  register_schema();
  const auto schema = xllm::ModelRegistry::get_model_args_loader("sdk_consumer_fixture");
  if (!schema) { return 4; }
  xllm::ModelArgs args;
  xllm::JsonReader json;
  if (!schema(json, &args) || args.hidden_size() != 8) { return 5; }
  // The shared runtime owns CPython; consumers first use it on worker threads.
  xllm::ensure_embedded_python();
  bool python_ok = false;
  std::thread worker([&]() { python_ok = python_schema(); });
  worker.join();
  // Match the server's exit boundary for embedded Torch's static objects.
  std::_Exit(python_ok ? 0 : 6);
}
""",
                encoding="utf-8",
            )
            (root / "CMakeLists.txt").write_text(
                """cmake_minimum_required(VERSION 3.27)
project(installed_sdk_consumer LANGUAGES CXX)
find_package(XLLM CONFIG REQUIRED)
add_library(consumer SHARED consumer.cpp)
target_link_libraries(consumer PRIVATE XLLM::core)
add_executable(host host.cpp)
target_link_libraries(host PRIVATE XLLM::core ${CMAKE_DL_LIBS})
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
""",
                encoding="utf-8",
            )
            build = root / "build"
            torch_prefix = importlib.metadata.distribution("torch").locate_file("torch/share/cmake")
            commands = [
                [
                    "cmake",
                    "-S",
                    str(root),
                    "-B",
                    str(build),
                    f"-DXLLM_DIR={prefix / 'lib/cmake/XLLM'}",
                    f"-DCMAKE_PREFIX_PATH={torch_prefix}",
                    f"-DXLLMKernel_DIR={prefix.parent / 'xllm_kernel/lib/cmake/XLLMKernel'}",
                ],
                ["cmake", "--build", str(build), "--parallel", "2"],
                [str(build / "host"), str(build / "libconsumer.so")],
            ]
            for command in commands:
                # Two cold LibTorch translation units can take several minutes on shared builders.
                timeout = 300 if "--build" in command else 120
                result = subprocess.run(
                    command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout
                )
                self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
