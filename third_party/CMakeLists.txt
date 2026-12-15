include(cc_library)

add_subdirectory(sentencepiece)
add_subdirectory(minja)
include(cpprestsdk)
if(USE_MUSA AND TARGET cpprest)
  # mcc_wrapper diagnoses signed conversions in cpprestsdk headers more
  # aggressively than the host compiler. Keep the suppression local to the
  # third-party target instead of muting warnings for the whole build.
  target_compile_options(cpprest PRIVATE
    -Wno-sign-conversion
    -Wno-error=sign-conversion
  )
endif()
set(CPPREST_LIB ${CMAKE_BINARY_DIR}/third_party/cpprestsdk/Release/Binaries/libcpprest.a)

add_subdirectory(etcd_cpp_apiv3)
add_subdirectory(spdlog)

# Mooncake uses find_path/find_library. Supply the same vcpkg target and
# headers even when an older system xxHash is installed or cached.
unset(XXHASH_INCLUDE_DIR CACHE)
unset(XXHASH_LIBRARY CACHE)
get_target_property(XXHASH_INCLUDE_DIR xxHash::xxhash INTERFACE_INCLUDE_DIRECTORIES)
set(XXHASH_LIBRARY xxHash::xxhash)
# Mooncake and cpprestsdk both define a utils_test target.
set(BUILD_UNIT_TESTS OFF)
add_subdirectory(Mooncake)

target_include_directories(mooncake_store PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/Mooncake/mooncake-transfer-engine/include
)

find_package(yalantinglibs CONFIG REQUIRED)
if(TARGET ascend_transport)
  target_link_libraries(ascend_transport PUBLIC yalantinglibs::yalantinglibs)
endif()

if(USE_ILU)
  if(TARGET cpprest)
      set_target_properties(cpprest PROPERTIES
          CXX_STANDARD 20
          CXX_STANDARD_REQUIRED ON
          CXX_EXTENSIONS OFF
      )
  endif()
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
target_link_libraries(cachelib_memory_allocator PRIVATE Folly::folly glog::glog)
