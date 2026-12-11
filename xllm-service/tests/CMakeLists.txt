if(NOT BUILD_TESTING)
  return()
endif()

add_subdirectory(xllm_service)

include(cc_binary)
cc_binary(
  NAME
    service_migration_baseline
  SRCS
    migration_baseline.cpp
  DEPS
    :chat_template
    :tokenizer
    :common
    glog::glog
    nlohmann_json::nlohmann_json
)
target_link_libraries(service_migration_baseline PRIVATE
  brpc-static leveldb::leveldb ZLIB::ZLIB protobuf::libprotobuf
  OpenSSL::SSL OpenSSL::Crypto)
