include(pybind_extension)

pybind_extension(
  NAME
    xllm_export
  COPTS
    -DPY_MODULE_NAME=xllm_export
  SRCS
    bind.cpp
  DEFINES
    PYBIND11_DETAILED_ERROR_MESSAGES=1
  LINKDIRS
    ${TORCH_INSTALL_PREFIX}/lib
  DEPS
    :config
    :master
    :request
    :util
    absl::strings
    unofficial::brpc::brpc
    gflags::gflags
    glog::glog
    Python::Module
    torch_python
    torch
    c10
)
target_link_options(xllm_export PRIVATE -Wl,-Bsymbolic)
