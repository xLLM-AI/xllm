// SPDX-License-Identifier: MIT
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "block_transfer.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace xllm_kernel::fabric_transfer {
namespace {

template <CopyDirection Direction>
void submit(const at::Tensor& buffer,
            const c10::intrusive_ptr<Transfer>& transfer,
            int64_t slot) {
  const c10::OptionalDeviceGuard guard(buffer.device());
  const auto stream = c10_npu::getCurrentNPUStream(buffer.device().index());
  const auto args =
      transfer->copy_launch(buffer, slot, Direction, stream.stream(true));
  if constexpr (Direction == CopyDirection::H2D) {
    launch_h2d(args);
  } else {
    launch_d2h(args);
  }
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.class_<SharedHostStorage>("FabricSharedHostStorage")
      .def(torch::init<int64_t>())
      .def("handle", &SharedHostStorage::handle);
  m.class_<HostPool>("FabricHostPool")
      .def(torch::init<int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       const std::string&,
                       int64_t>(),
           "",
           {torch::arg("device"),
            torch::arg("block_bytes"),
            torch::arg("block_num"),
            torch::arg("numa_node"),
            torch::arg("page_bytes"),
            torch::arg("allocation") = std::string("hugetlb"),
            torch::arg("shared_handle") = -1})
      .def("tensor", &HostPool::tensor)
      .def("block_bytes", &HostPool::block_bytes)
      .def("block_num", &HostPool::block_num)
      .def("device", &HostPool::device)
      .def("memory_info", &HostPool::memory_info)
      .def("close", &HostPool::close);
  m.class_<DevicePool>("FabricDevicePool")
      .def(torch::init<const at::Tensor&, int64_t>())
      .def("tensor", &DevicePool::tensor)
      .def("block_bytes", &DevicePool::block_bytes)
      .def("block_num", &DevicePool::block_num)
      .def("device", &DevicePool::device)
      .def("memory_info", &DevicePool::memory_info);
  m.class_<Transfer>("FabricBlockTransfer")
      .def(torch::init<c10::intrusive_ptr<HostPool>,
                       c10::intrusive_ptr<DevicePool>,
                       int64_t,
                       int64_t,
                       int64_t>())
      .def("set_h2d_pairs", &Transfer::set_h2d_pairs)
      .def("set_d2h_pairs", &Transfer::set_d2h_pairs)
      .def("memory_info", &Transfer::memory_info)
      .def("close", &Transfer::close);
  m.def(
      "fabric_h2d(Tensor(a!) device_buffer, "
      "__torch__.torch.classes.xllm_kernel.FabricBlockTransfer transfer, "
      "int slot=0) -> ()");
  m.def(
      "fabric_d2h(Tensor device_buffer, "
      "__torch__.torch.classes.xllm_kernel.FabricBlockTransfer transfer, "
      "int slot=0) -> ()");
}
TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("fabric_h2d", &submit<CopyDirection::H2D>);
  m.impl("fabric_d2h", &submit<CopyDirection::D2H>);
}

}  // namespace
}  // namespace xllm_kernel::fabric_transfer
