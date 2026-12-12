include(cc_library)
cc_library(
  NAME spawn_worker_runtime
  HDRS spawn_worker_server.h spawn_worker_main.h
  SRCS spawn_worker_server.cpp spawn_worker_server_process.cpp
  DEPS :distributed_runtime $<$<BOOL:${USE_NPU}>:npu_startup> pybind11::embed
)
