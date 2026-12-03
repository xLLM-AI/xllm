include(cc_library)

add_subdirectory(sentencepiece)
add_subdirectory(minja)
add_subdirectory(brpc)
add_subdirectory(smhasher/src)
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
add_subdirectory(xxHash)
add_subdirectory(spdlog)

if(USE_NPU)
  add_subdirectory(torch_npu_ops)
  # These internal ATB caches have incompatible namesakes in torch_npu's
  # libop_plugin_atb. Keep their instances and methods local to each binary.
  set_target_properties(torch_npu_kernels PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
  )
endif()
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
  if(TARGET SMHasherSupport)
      set_target_properties(SMHasherSupport PROPERTIES
          CXX_STANDARD 11
          CXX_STANDARD_REQUIRED ON
          CXX_EXTENSIONS OFF
      )
      message(STATUS "SMHasherSupport target found and configured")
  else()
      message(WARNING "SMHasherSupport target not found after adding smhasher")
  endif()
endif()

## The order of static libraries is important in the CMake build system because the linker processes them strictly from left to right. 
## -> The linker scans each library only once and extracts object files solely to resolve currently undefined symbols.
## -> In modern CMake, the best practice is to explicitly declare a target's dependencies, allowing CMake to automatically determine the correct linking order. 
## -> The following code is added to prevent symbol resolution errors when xllm links against mooncake-related static libraries.
target_link_libraries(mooncake_store PUBLIC transfer_engine cachelib_memory_allocator)
target_link_libraries(cachelib_memory_allocator PRIVATE Folly::folly glog::glog)
