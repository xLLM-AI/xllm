# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

set(VCPKG_HASH_ADDITIONAL_FILES "${CMAKE_CURRENT_LIST_FILE}")
set(VCPKG_CMAKE_SYSTEM_NAME Linux)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)

# xLLM, Mooncake and the Python binding must share one flag registry.
if(PORT STREQUAL "gflags" OR PORT STREQUAL "glog")
  set(VCPKG_LIBRARY_LINKAGE dynamic)
  set(VCPKG_ENV_PASSTHROUGH XLLM_VCPKG_CXX11_ABI)
  if("$ENV{XLLM_VCPKG_CXX11_ABI}" STREQUAL "0")
    set(VCPKG_C_FLAGS "")
    set(VCPKG_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=0")
  endif()
endif()
