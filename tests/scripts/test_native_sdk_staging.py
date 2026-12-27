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

"""Install the real SDK component without building device dependencies."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.build_support.utils import load_setup_module as _load_setup_module


@unittest.skipUnless(shutil.which("cmake"), "CMake is required")
class NativeSdkStagingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.setup = _load_setup_module()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "source"
        self.build = self.root / "build"
        self.package = self.root / "wheel" / "xllm"
        repo = Path(__file__).resolve().parents[2]
        fixtures = {
            "xllm/core/common/native_library.h": "#pragma once\n",
            "xllm/ignored.cpp": "not a header\n",
            "vcpkg/include/xxhash.h": "#define XLLM_SDK_XXHASH_HEADER 1\n",
            "xllm-kernel/csrc/npu/atb_adapter/ops_api.h": "#pragma once\n",
            "xllm-kernel/csrc/npu/triton_adapter/kernel_registry.h": "#pragma once\n",
            "runtime.txt": "not part of the SDK\n",
            "cmake/XLLMNativeConfig.cmake.in": (repo / "cmake/XLLMNativeConfig.cmake.in").read_text(),
            "sdk_fixture.cpp": """#include <xxhash.h>

#include <cstdint>

#ifndef XLLM_SDK_XXHASH_HEADER
#error The extension must use the selected xxHash header.
#endif

#ifndef XLLM_SDK_LOGGING_HEADERS
#error Logging compile requirements must reach the extension.
#endif

extern "C" int32_t sdk_fixture() {
  return 1;
}
""",
            "CMakeLists.txt": f"""cmake_minimum_required(VERSION 3.27)
project(sdk_fixture LANGUAGES CXX)
set(USE_CXX11_ABI 1)
foreach(dependency torch glog::glog gflags::gflags Folly::folly Boost::boost
    protobuf::libprotobuf absl::flat_hash_map absl::strings nlohmann_json::nlohmann_json)
  add_library(${{dependency}} INTERFACE IMPORTED)
endforeach()
add_library(xxHash::xxhash INTERFACE IMPORTED)
target_include_directories(xxHash::xxhash INTERFACE "${{CMAKE_CURRENT_SOURCE_DIR}}/vcpkg/include")
target_compile_definitions(glog::glog INTERFACE XLLM_SDK_LOGGING_HEADERS)
target_link_options(glog::glog INTERFACE -Wl,--xllm-sdk-must-not-link-host-dependencies)
include("{repo}/cmake/native_extension.cmake")
add_library(xllm_proto INTERFACE "${{CMAKE_CURRENT_BINARY_DIR}}/xllm/proto/example.pb.h")
xllm_install_proto_headers(xllm_proto xllm/proto)
add_library(sdk_fixture SHARED sdk_fixture.cpp)
target_link_libraries(sdk_fixture PRIVATE XLLM::native_extension)
install(FILES runtime.txt DESTINATION bin)
""",
        }
        for name, contents in fixtures.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")
        for name in (
            "core/common/native_library_build_info.h",
            "core/common/xllm_build_info.h",
            "proto/example.pb.h",
            "proto/retired.pb.h",
        ):
            path = self.build / "xllm" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#pragma once\n", encoding="utf-8")

    def _configure(self, npu: bool = False) -> None:
        subprocess.check_call(
            [
                "cmake",
                "-S",
                str(self.source),
                "-B",
                str(self.build),
                "-DCMAKE_INSTALL_LIBDIR=lib",
                f"-DUSE_NPU={'ON' if npu else 'OFF'}",
            ]
        )

    def _stage(self) -> None:
        self.setup._stage_native_sdk("cmake", str(self.build), str(self.package), os.environ.copy())

    def test_installs_headers_and_relocatable_cmake_package_only(self) -> None:
        for npu in (False, True):
            with self.subTest(npu=npu):
                self._configure(npu=npu)
                self._stage()
                expected = [
                    "include/xllm/core/common/native_library.h",
                    "include/xllm/core/common/native_library_build_info.h",
                    "include/xllm/core/common/xllm_build_info.h",
                    "include/xllm/proto/example.pb.h",
                    "lib/cmake/XLLMNative/XLLMNativeConfig.cmake",
                    "lib/cmake/XLLMNative/XLLMNativeTargets.cmake",
                    "lib/cmake/XLLMNative/cc_library.cmake",
                ]
                for name in expected:
                    self.assertTrue((self.package / name).is_file(), name)
                self.assertEqual(
                    (self.package / "include/xllm/xxhash.h").read_bytes(),
                    (self.source / "vcpkg/include/xxhash.h").read_bytes(),
                )
                for adapter, header in (
                    ("atb_adapter", "ops_api.h"),
                    ("triton_adapter", "kernel_registry.h"),
                ):
                    path = self.package / "include/xllm/xllm-kernel/csrc/npu" / adapter / header
                    self.assertEqual(path.is_file(), npu)
                self.assertFalse((self.package / "include/xllm/proto/retired.pb.h").exists())
                self.assertFalse((self.package / "include/xllm/ignored.cpp").exists())
                self.assertFalse((self.package / "bin").exists())
                for path in (self.package / "lib/cmake/XLLMNative").glob("*.cmake"):
                    contents = path.read_text(encoding="utf-8")
                    self.assertNotIn(str(self.source), contents)
                    self.assertNotIn(str(self.build), contents)

        stale_omni_header = self.package / "include/xllm-omni/proto/retired.pb.h"
        stale_omni_header.parent.mkdir(parents=True)
        stale_omni_header.touch()
        (self.source / "xllm/core/common/native_library.h").unlink()
        self._configure()
        self._stage()
        self.assertFalse(stale_omni_header.exists())
        self.assertFalse((self.package / "include/xllm/core/common/native_library.h").exists())
        self.assertFalse((self.package / "include/xllm/xllm-kernel/csrc/npu").exists())

    def test_installed_library_rules_share_one_runtime_with_a_dlopen_backend(self) -> None:
        self._configure()
        self._stage()
        consumer = self.root / "consumer"
        consumer.mkdir()
        (consumer / "CMakeLists.txt").write_text(
            """cmake_minimum_required(VERSION 3.27)
project(sdk_consumer LANGUAGES CXX)
include("${SDK}/lib/cmake/XLLMNative/cc_library.cmake")
# An enclosing project's BUILD_SHARED_LIBS must not change the default.
set(BUILD_SHARED_LIBS ON)
cc_library(NAME value SRCS value.cpp)
set(BUILD_SHARED_LIBS OFF)
cc_library(NAME core TYPE SHARED SRCS core.cpp DEPS :value)
cc_library(NAME registration TYPE OBJECT SRCS registration.cpp DEPS :core)
add_library(backend MODULE)
target_link_libraries(backend PRIVATE :registration)
add_executable(host host.cpp)
target_link_libraries(host PRIVATE :core ${CMAKE_DL_LIBS})
enable_testing()
add_test(NAME shared_registration COMMAND host $<TARGET_FILE:backend>)
""",
            encoding="utf-8",
        )
        sources = {
            "value.cpp": "#include <cstdint>\nint32_t value() { return 42; }\n",
            "core.cpp": """#include <cstdint>
int32_t value();
int32_t& registry() {
  static int32_t state = value();
  return state;
}
""",
            "registration.cpp": """#include <cstdint>
int32_t& registry();
namespace {
const int32_t registered = ++registry();
}
""",
            "host.cpp": """#include <dlfcn.h>

#include <cstdint>

int main(int argc, char** argv) {
  extern int32_t& registry();
  if (argc != 2 || registry() != 42 || !dlopen(argv[1], RTLD_NOW | RTLD_LOCAL)) {
    return 1;
  }
  return registry() != 43;
}
""",
        }
        for filename, source in sources.items():
            (consumer / filename).write_text(source, encoding="utf-8")
        build = consumer / "build"
        subprocess.check_call(["cmake", "-S", str(consumer), "-B", str(build), f"-DSDK={self.package}"])
        subprocess.check_call(["cmake", "--build", str(build)])
        self.assertTrue((build / "libvalue.a").is_file())
        subprocess.check_call(["ctest", "--test-dir", str(build), "--output-on-failure"])

    def test_missing_generated_header_fails_packaging(self) -> None:
        self._configure()
        (self.build / "xllm/core/common/native_library_build_info.h").unlink()
        with self.assertRaises(subprocess.CalledProcessError):
            self._stage()

    def test_propagates_compile_requirements_without_linking_host_dependencies(self) -> None:
        self._configure()
        subprocess.check_call(["cmake", "--build", str(self.build)])


if __name__ == "__main__":
    unittest.main()
