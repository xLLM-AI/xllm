include(cc_binary)
include(cc_library)
include(cc_test)

add_subdirectory(proto)
add_subdirectory(common)
add_subdirectory(request)
add_subdirectory(rpc_service)
add_subdirectory(tokenizer)
add_subdirectory(chat_template)
add_subdirectory(http_service)
add_subdirectory(kv_indexer)
add_subdirectory(scheduler)

cc_binary(
  NAME
    xllm_master_serving
  HDRS
    master.h
  SRCS
    master.cpp
  DEPS
    :xllm_http_service
    :xllm_rpc_service
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # DT_RPATH also resolves indirect dependencies such as tcmalloc's libunwind.
  target_link_options(xllm_master_serving PRIVATE "LINKER:--disable-new-dtags")
  set_target_properties(xllm_master_serving PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  install(TARGETS xllm_master_serving RUNTIME DESTINATION bin)
  install(CODE [[
    file(GET_RUNTIME_DEPENDENCIES
      EXECUTABLES "$<TARGET_FILE:xllm_master_serving>"
      RESOLVED_DEPENDENCIES_VAR libraries
      PRE_EXCLUDE_REGEXES
        "^ld-linux-"
        "^lib(c|dl|m|pthread|resolv|rt|util|gcc_s|stdc[+][+])[.]so[.]"
    )
    # Wheels flatten symlinks. Copy each library once under its loader name.
    foreach(library IN LISTS libraries)
      get_filename_component(soname "${library}" NAME)
      file(REAL_PATH "${library}" source)
      file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" FILES "${source}" RENAME "${soname}")
    endforeach()
  ]])
endif()
