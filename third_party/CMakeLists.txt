include(cc_library)

# Mooncake creates an imported target from a library path. Use the same
# vcpkg headers and binary as xLLM, even with a cached system xxHash.
get_target_property(MOONCAKE_XXHASH_INCLUDE_DIR xxHash::xxhash INTERFACE_INCLUDE_DIRECTORIES)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  get_target_property(MOONCAKE_XXHASH_LIBRARY xxHash::xxhash IMPORTED_LOCATION_DEBUG)
else()
  get_target_property(MOONCAKE_XXHASH_LIBRARY xxHash::xxhash IMPORTED_LOCATION_RELEASE)
endif()
# The first FetchContent declaration wins. Only reuse a development image's
# sources when its Mooncake download recipe matches this checkout.
if(DEFINED ENV{XLLM_YLT_CACHE})
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/Mooncake/mooncake-common/FindYLT.cmake" ylt_recipe)
  set(ylt_source "$ENV{XLLM_YLT_CACHE}/${ylt_recipe}")
  if(EXISTS "${ylt_source}/CMakeLists.txt")
    include(FetchContent)
    FetchContent_Declare(yalantinglibs SOURCE_DIR "${ylt_source}")
  endif()
endif()

set(BUILD_UNIT_TESTS OFF)
add_subdirectory(Mooncake)

# Mooncake puts Asio in a separate directory. Keep it beside the other
# runtime libraries so the linker's $ORIGIN lookup works before wheel staging.
if(TARGET asio_shared AND CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set_property(TARGET asio_shared PROPERTY LIBRARY_OUTPUT_DIRECTORY
               "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
endif()

# Go starts its runtime in the shared library constructor, before an NPU
# process can reserve the driver's address range. Keep the lazy loader
# private even where Mooncake normally exports its Go dependency.
if(USE_NPU AND TARGET build_etcd_wrapper)
  foreach(target transfer_metadata_plugin mooncake_store metastore_etcd)
    if(NOT TARGET ${target})
      continue()
    endif()
    get_target_property(libraries ${target} LINK_LIBRARIES)
    if(NOT libraries MATCHES "/libetcd_wrapper[.]so(;|$)")
      continue()
    endif()
    foreach(property LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
      get_target_property(links ${target} ${property})
      # OBJECT libraries propagate private dependencies via $<LINK_ONLY:...>.
      list(FILTER links EXCLUDE REGEX "/libetcd_wrapper[.]so>?$")
      set_property(TARGET ${target} PROPERTY ${property} "${links}")
    endforeach()
    target_link_libraries(${target} PRIVATE xllm_mooncake_etcd_loader)
  endforeach()
endif()

target_include_directories(mooncake_store PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/Mooncake/mooncake-transfer-engine/include
)

if(TARGET ascend_transport)
  target_link_libraries(ascend_transport PUBLIC yalantinglibs::yalantinglibs)
endif()

if(USE_ILU)
  if(TARGET transfer_engine)
    target_compile_options(transfer_engine PRIVATE -std=c++20)
    set_target_properties(transfer_engine PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    message(STATUS "Set C++20 for transfer_engine target")
  endif()
endif()

## The order of static libraries is important in the CMake build system because the linker processes them strictly from left to right. 
## -> The linker scans each library only once and extracts object files solely to resolve currently undefined symbols.
## -> In modern CMake, the best practice is to explicitly declare a target's dependencies, allowing CMake to automatically determine the correct linking order. 
## -> The following code is added to prevent symbol resolution errors when xllm links against mooncake-related static libraries.
target_link_libraries(mooncake_store PUBLIC transfer_engine cachelib_memory_allocator)
# Keep the bundled static OpenSSL from interposing Python's system OpenSSL.
target_link_options(mooncake_store PRIVATE
  "LINKER:--exclude-libs,libssl.a:libcrypto.a")
# Mooncake's standalone Folly/fmt shims must not shadow xLLM's full Folly.
# Mixing their configuration headers turns weak allocator symbols into strong
# references and breaks consumers of the vcpkg Folly library.
foreach(include_property INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(cachelib_includes cachelib_memory_allocator ${include_property})
  list(FILTER cachelib_includes EXCLUDE
       REGEX "/cachelib_memory_allocator/(include|fake_include)$")
  set_property(TARGET cachelib_memory_allocator PROPERTY ${include_property}
               ${cachelib_includes})
endforeach()
target_link_libraries(cachelib_memory_allocator PUBLIC Folly::folly PRIVATE glog::glog)
