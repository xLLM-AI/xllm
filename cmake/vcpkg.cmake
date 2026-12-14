#
# Copyright 2026 The xLLM Authors.
#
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
#
# ==============================================================================

# Both the engine and the standalone service need the toolchain before project().
if(DEFINED ENV{VCPKG_ROOT})
  set(vcpkg_SOURCE_DIR "$ENV{VCPKG_ROOT}")
else()
  include(FetchContent)
  if(DEFINED ENV{DEPENDENCES_ROOT})
    set(VCPKG_SOURCE_DIR "$ENV{DEPENDENCES_ROOT}/vcpkg-src")
  else()
    set(VCPKG_SOURCE_DIR "${FETCHCONTENT_BASE_DIR}/vcpkg-src")
  endif()

  FetchContent_Declare(vcpkg
    GIT_REPOSITORY "https://github.com/microsoft/vcpkg.git"
    GIT_TAG "2026.10.16"
    SOURCE_DIR "${VCPKG_SOURCE_DIR}"
  )
  FetchContent_MakeAvailable(vcpkg)
endif()

# The vcpkg toolchain caches overlay paths across CMake reconfigurations.
set(_xllm_legacy_triplets "${CMAKE_CURRENT_LIST_DIR}/vcpkg-triplets/legacy-abi")
list(REMOVE_ITEM VCPKG_OVERLAY_TRIPLETS "${_xllm_legacy_triplets}")
if(NOT USE_CXX11_ABI)
  list(APPEND VCPKG_OVERLAY_TRIPLETS "${_xllm_legacy_triplets}")
endif()

message(STATUS "Using vcpkg at ${vcpkg_SOURCE_DIR}")
set(CMAKE_TOOLCHAIN_FILE "${vcpkg_SOURCE_DIR}/scripts/buildsystems/vcpkg.cmake"
    CACHE FILEPATH "Vcpkg toolchain file")
