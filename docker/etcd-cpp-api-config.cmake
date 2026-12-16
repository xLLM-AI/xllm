# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.

include(CMakeFindDependencyMacro)
find_dependency(OpenSSL)
find_dependency(Protobuf CONFIG)
find_dependency(gRPC CONFIG)

# SyncClient.hpp must use the same grpc::Channel type as the compiled library.
add_library(etcd-cpp-api-core STATIC IMPORTED)
set_target_properties(etcd-cpp-api-core PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_LIST_DIR}/../../libetcd-cpp-api-core.a"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../../../include"
    INTERFACE_COMPILE_DEFINITIONS WITH_GRPC_CHANNEL_CLASS
    INTERFACE_LINK_LIBRARIES "gRPC::grpc++;protobuf::libprotobuf;OpenSSL::SSL;OpenSSL::Crypto")
