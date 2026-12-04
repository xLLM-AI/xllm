include(cc_binary)
include(cc_library)

cc_library(
  NAME
    block_hasher
  HDRS
    block_hasher.h
  SRCS
    block_hasher.cpp
  DEPS
    :config
    :multimodal
    util
    absl::inlined_vector
    glog::glog
    torch
    xxHash
)

cc_library(
  NAME
    prefix_cache
  HDRS
    prefix_cache.h
    prefix_cache_producer.h
    linear_state_prefix_cache.h
    prefix_cache_factory.h
  SRCS
    prefix_cache.cpp
    linear_state_prefix_cache.cpp
    prefix_cache_factory.cpp
  DEPS
    :kv_cache_events
    :block_hasher
    :config
    :kv_cache_block_types
    :multimodal
    :common
    glog::glog
    absl::strings
    absl::time
    Boost::serialization
    SMHasherSupport
    torch
    xxHash
)

# Cross-tier reuse depends on partition allocation. Keep it separate from the
# prefix index used by the resource leaves to avoid a reverse dependency.
cc_library(
  NAME
    prefix_cache_reuse
  HDRS
    host_prefix_cache.h
    remote_prefix_loader.h
  SRCS
    host_prefix_cache.cpp
    remote_prefix_loader.cpp
  DEPS
    :composite_block_manager
    :cache_restore
    :batch
    :request
    :kv_transfer_completion
    :common
    glog::glog
    Folly::folly
    torch
)

cc_binary(
  NAME
    prefix_cache_benchmark
  SRCS
    prefix_cache_benchmark.cpp
  DEPS
    torch_python
    :kv_cache
    :prefix_cache
    :kv_cache_block
    benchmark::benchmark
    benchmark::benchmark_main
    :xllm_server
    SMHasherSupport
    xxHash
)

target_link_libraries(prefix_cache_benchmark PRIVATE brpc OpenSSL::SSL OpenSSL::Crypto)
add_dependencies(prefix_cache_benchmark brpc-static)
