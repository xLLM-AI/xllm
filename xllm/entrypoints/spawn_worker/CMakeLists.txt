include(cc_binary)

cc_binary(
  NAME
    spawn_worker
  HDRS
    spawn_worker_server.h
  SRCS
    spawn_worker_server.cpp
    spawn_worker_server_process.cpp
  DEPS
    :xllm_core
    glog::glog
    torch
    pybind11::embed
)

add_dependencies(export_module spawn_worker)
