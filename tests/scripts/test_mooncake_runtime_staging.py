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

"""Staging of Mooncake runtime libraries into the xLLM wheel."""

import os
import tempfile
import unittest

from scripts.build_support.utils import load_setup_module as _load_setup_module


class MooncakeRuntimeStagingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.setup = _load_setup_module()

    def test_stages_asio_and_liburing_soname(self) -> None:
        with (
            tempfile.TemporaryDirectory() as cmake_dir,
            tempfile.TemporaryDirectory() as library_dir,
            tempfile.TemporaryDirectory() as extdir,
        ):
            asio_dir = os.path.join(cmake_dir, "mooncake-common")
            os.makedirs(asio_dir)
            with open(os.path.join(asio_dir, "libasio.so"), "w", encoding="utf-8") as library:
                library.write("asio")

            versioned_uring = os.path.join(library_dir, "liburing.so.2.5")
            with open(versioned_uring, "w", encoding="utf-8") as library:
                library.write("uring")
            uring_link = os.path.join(library_dir, "liburing.so")
            os.symlink(os.path.basename(versioned_uring), uring_link)
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={uring_link}\n")

            with open(os.path.join(cmake_dir, "mooncake_runtime_libraries.txt"), "w", encoding="utf-8") as manifest:
                manifest.write(f"libasio.so\t{asio_dir}/libasio.so\n")

            self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

            with open(os.path.join(extdir, "libasio.so"), encoding="utf-8") as library:
                self.assertEqual(library.read(), "asio")
            with open(os.path.join(extdir, "liburing.so.2"), encoding="utf-8") as library:
                self.assertEqual(library.read(), "uring")

    def test_fails_when_cmake_did_not_resolve_liburing(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write("MOONCAKE_LIBURING_LIBRARY:FILEPATH=MOONCAKE_LIBURING_LIBRARY-NOTFOUND\n")

            with self.assertRaisesRegex(RuntimeError, "CMake did not resolve MOONCAKE_LIBURING_LIBRARY"):
                self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

    def test_stages_configured_shared_libraries_with_sonames(self) -> None:
        with (
            tempfile.TemporaryDirectory() as cmake_dir,
            tempfile.TemporaryDirectory() as library_dir,
            tempfile.TemporaryDirectory() as extdir,
        ):
            uring = os.path.join(library_dir, "liburing.so.2.5")
            open(uring, "w", encoding="utf-8").close()
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={uring}\n")
            with open(os.path.join(cmake_dir, "mooncake_runtime_libraries.txt"), "w", encoding="utf-8") as manifest:
                for soname, filename in (
                    ("libglog.so.1", "libglog.so.0.6.0"),
                    ("libgflags.so.2.2", "libgflags.so.2.2.2"),
                    ("ascend_allocator.so", "ascend_allocator.so"),
                ):
                    source = os.path.join(library_dir, filename)
                    with open(source, "w", encoding="utf-8") as library:
                        library.write(soname)
                    manifest.write(f"{soname}\t{source}\n")

            self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

            for soname in ("libglog.so.1", "libgflags.so.2.2", "ascend_allocator.so"):
                with open(os.path.join(extdir, soname), encoding="utf-8") as library:
                    self.assertEqual(library.read(), soname)

    def test_accepts_shared_library_already_in_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            uring = os.path.join(extdir, "liburing.so.2")
            source = os.path.join(extdir, "libmooncake_store.so")
            open(uring, "w", encoding="utf-8").close()
            open(source, "w", encoding="utf-8").close()
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={uring}\n")
            with open(os.path.join(cmake_dir, "mooncake_runtime_libraries.txt"), "w", encoding="utf-8") as manifest:
                manifest.write(f"libmooncake_store.so\t{source}\n")

            self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

            self.assertTrue(os.path.isfile(source))

    def test_fails_when_resolved_liburing_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as cmake_dir, tempfile.TemporaryDirectory() as extdir:
            asio_dir = os.path.join(cmake_dir, "mooncake-common")
            os.makedirs(asio_dir)
            open(os.path.join(asio_dir, "libasio.so"), "w", encoding="utf-8").close()
            missing_library = os.path.join(cmake_dir, "liburing.so.2")
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={missing_library}\n")

            with open(os.path.join(cmake_dir, "mooncake_runtime_libraries.txt"), "w", encoding="utf-8") as manifest:
                manifest.write(f"libasio.so\t{asio_dir}/libasio.so\n")

            with self.assertRaisesRegex(RuntimeError, missing_library):
                self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)

    def test_rejects_incompatible_liburing_soname(self) -> None:
        with (
            tempfile.TemporaryDirectory() as cmake_dir,
            tempfile.TemporaryDirectory() as library_dir,
            tempfile.TemporaryDirectory() as extdir,
        ):
            incompatible_library = os.path.join(library_dir, "liburing.so.1")
            open(incompatible_library, "w", encoding="utf-8").close()
            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as cache:
                cache.write(f"MOONCAKE_LIBURING_LIBRARY:FILEPATH={incompatible_library}\n")

            with self.assertRaisesRegex(RuntimeError, "incompatible library"):
                self.setup._stage_mooncake_runtime_binaries(cmake_dir, extdir)


if __name__ == "__main__":
    unittest.main()
