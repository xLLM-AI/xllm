include(cc_library)

# Mooncake uses find_path/find_library. Supply the same vcpkg target and
# headers even when an older system xxHash is installed or cached.
unset(XXHASH_INCLUDE_DIR CACHE)
unset(XXHASH_LIBRARY CACHE)
get_target_property(XXHASH_INCLUDE_DIR xxHash::xxhash INTERFACE_INCLUDE_DIRECTORIES)
set(XXHASH_LIBRARY xxHash::xxhash)
set(BUILD_UNIT_TESTS OFF)
add_subdirectory(Mooncake)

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
