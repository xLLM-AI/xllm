# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Generate the client from the unmodified LMCache v0.5.9 MP descriptors.
# xLLM also has a common.proto. Qualify the imported filename in the build
# tree so the two files have distinct protobuf descriptor names.
set(proto_dir "${CMAKE_CURRENT_BINARY_DIR}/lmcache")
file(MAKE_DIRECTORY "${proto_dir}")
foreach(name IN ITEMS common lookup_service engine_driven_service management_service p2p_service)
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${name}.proto")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
  file(READ "${src}" schema)
  string(REPLACE "import \"common.proto\";" "import \"lmcache/common.proto\";" schema "${schema}")
  file(CONFIGURE OUTPUT "${proto_dir}/${name}.proto" CONTENT "${schema}" @ONLY)
  list(APPEND lmcache_schemas "${proto_dir}/${name}.proto")
  list(APPEND lmcache_generated
    "${proto_dir}/${name}.pb.cc" "${proto_dir}/${name}.pb.h"
    "${proto_dir}/${name}.grpc.pb.cc" "${proto_dir}/${name}.grpc.pb.h")
endforeach()

add_custom_command(
  OUTPUT ${lmcache_generated}
  COMMAND protobuf::protoc
  ARGS --proto_path=${CMAKE_CURRENT_BINARY_DIR}
       --cpp_out=${CMAKE_CURRENT_BINARY_DIR}
       --grpc_out=${CMAKE_CURRENT_BINARY_DIR}
       --plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>
       ${lmcache_schemas}
  DEPENDS ${lmcache_schemas} protobuf::protoc gRPC::grpc_cpp_plugin
  VERBATIM
)
add_library(lmcache_rpc STATIC ${lmcache_generated})
target_include_directories(lmcache_rpc PUBLIC "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(lmcache_rpc PUBLIC protobuf::libprotobuf gRPC::grpc++)
