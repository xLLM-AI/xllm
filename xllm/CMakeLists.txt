include(cc_binary)

include_directories(.)

# Generate build-time version header from version.txt.
file(READ "${CMAKE_SOURCE_DIR}/version.txt" XLLM_BUILD_VERSION_RAW)
string(STRIP "${XLLM_BUILD_VERSION_RAW}" XLLM_BUILD_VERSION)
if(XLLM_BUILD_VERSION MATCHES "^v(.+)$")
  set(XLLM_BUILD_VERSION "${CMAKE_MATCH_1}")
endif()
if(XLLM_BUILD_VERSION STREQUAL "")
  set(XLLM_BUILD_VERSION "unknown")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/core/common")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/core/common/xllm_build_info.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/core/common/xllm_build_info.h"
  @ONLY)
include_directories("${CMAKE_CURRENT_BINARY_DIR}")

if(NOT DEFINED NATIVE_LIBRARY_BUILD_REVISION OR
   NATIVE_LIBRARY_BUILD_REVISION STREQUAL "")
  execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE NATIVE_LIBRARY_BUILD_REVISION
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
endif()
if(NOT NATIVE_LIBRARY_BUILD_REVISION MATCHES "^[0-9a-f]+$")
  set(NATIVE_LIBRARY_BUILD_REVISION "unknown")
endif()
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/core/common/native_library_build_info.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/core/common/native_library_build_info.h"
  @ONLY)

# Set warning-as-error for xllm code (third-party headers are marked as SYSTEM)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  if(USE_MUSA)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:-Wno-defaulted-function-deleted>
      $<$<COMPILE_LANGUAGE:CXX>:-Wno-sign-conversion>
      $<$<COMPILE_LANGUAGE:CXX>:-Wno-inconsistent-missing-override>
      $<$<COMPILE_LANGUAGE:CXX>:-Wno-conversion>
    )
  else()
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:-Werror>
      $<$<COMPILE_LANGUAGE:C>:-Werror>
    )
  endif()

  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:-Wno-macro-redefined>
      $<$<COMPILE_LANGUAGE:C>:-Wno-macro-redefined>
    )
  endif()
endif()

# Only production libraries in this directory belong to the shared runtime.
set(XLLM_COLLECT_CORE_LIBRARIES ON)
add_subdirectory(api_service)
add_subdirectory(compiler)
add_subdirectory(core)
add_subdirectory(function_call)
add_subdirectory(models)
add_subdirectory(parser)
add_subdirectory(processors)
add_subdirectory(proto)
add_subdirectory(server)

if(USE_NPU OR USE_CUDA OR USE_MUSA OR USE_MLU OR USE_DCU)
  add_subdirectory(entrypoints/spawn_worker)
endif()

cc_library(
  NAME server_application
  SRCS server/server_application.cpp
  HDRS server/server_application.h
  DEPS :api_service :master :config :kv_cache_store_config_validation
       :distributed_vmm_coordinator :worker_memory_resources :util
       $<$<BOOL:${USE_NPU}>:npu_startup>
)

unset(XLLM_COLLECT_CORE_LIBRARIES)
include(xllm_core)

add_subdirectory(pybind)
cc_binary(NAME xllm SRCS entrypoints/xllm.cpp DEPS XLLM::core)
set(_runtime_consumers xllm xllm_export)
if(TARGET spawn_worker_runtime)
  cc_binary(NAME spawn_worker SRCS entrypoints/spawn_worker/spawn_worker_main.cpp DEPS XLLM::core)
  add_dependencies(export_module spawn_worker)
  list(APPEND _runtime_consumers spawn_worker)
endif()
foreach(_target IN LISTS _runtime_consumers)
  set_target_properties(${_target} PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN/lib;$ORIGIN/../lib"
    INSTALL_RPATH_USE_LINK_PATH TRUE)
  xllm_export_native_host(${_target})
endforeach()

# install xllm
install(TARGETS xllm RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Install all dependencies for xllm
install(CODE [[
  file(GET_RUNTIME_DEPENDENCIES
        RESOLVED_DEPENDENCIES_VAR DEPENDENCIES
        UNRESOLVED_DEPENDENCIES_VAR UNRESOLVED_DEPENDENCIES
        EXECUTABLES
        $<TARGET_FILE:xllm>)

  file(INSTALL
        DESTINATION "${CMAKE_INSTALL_PREFIX}/lib"
        FILES ${DEPENDENCIES}
        FOLLOW_SYMLINK_CHAIN)

  # This should not be possible, but error out when a dependency cannot
  # be resolved.
  list(LENGTH UNRESOLVED_DEPENDENCIES UNRESOLVED_LENGTH)
  if(${UNRESOLVED_LENGTH} GREATER 0)
      message(FATAL_ERROR "Unresolved dependencies: ${UNRESOLVED_DEPENDENCIES}")
  endif()
]])
