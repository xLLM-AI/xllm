// SPDX-License-Identifier: MIT
#include "fabric_transfer/memory.h"
#include "fabric_transfer/layout.h"
#include "fabric_transfer/launch.h"
#include "fabric_transfer/device_pool.h"
#include "fabric_transfer/shared_host.h"

#include <cstring>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <acl/acl.h>
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace xllm_kernel::fabric_transfer {
namespace {
namespace drv = xllm_kernel::fabric_h2d::driver;
using xllm_kernel::fabric::align_up;
using xllm_kernel::fabric::check;
using xllm_kernel::fabric::check_driver;
using xllm_kernel::fabric::free_window;
using xllm_kernel::fabric::kAliasGranularity;
using xllm_kernel::fabric::kDescriptorBytes;
using xllm_kernel::fabric::reserve_window;
using xllm_kernel::fabric::ShareDescriptor;

constexpr int64_t kMaxPairs = 16 * 1024;
constexpr int64_t kMaxWorld = 16;
// One mapping of a shared physical allocation. The address always comes from the
// REMOTE_MAP reservation window so every participant can reach it.
struct Mapping {
  void* address = nullptr;
  void* handle = nullptr;
  bool mapped = false;

  void close() {
    if (mapped) {
      check_driver(drv::halMemUnmap(address), "halMemUnmap");
      mapped = false;
    }
    if (address) {
      check_driver(free_window(address), "halMemAddressFree");
      address = nullptr;
    }
    if (handle) {
      check_driver(drv::halMemRelease(handle), "halMemRelease");
      handle = nullptr;
    }
  }

  ~Mapping() {
    if (mapped) drv::halMemUnmap(address);
    if (address) free_window(address);
    if (handle) drv::halMemRelease(handle);
  }
};
}  // namespace

class Context : public torch::CustomClassHolder {
 public:
  Context(const at::Tensor& workspace, const c10::intrusive_ptr<xllm_kernel::fabric_h2d::DevicePool>& output,
          int64_t host_bytes, int64_t max_pairs,
          int64_t numa_node, int64_t page_bytes, int64_t plan_slots, int64_t rank,
          int64_t world_size)
      : workspace_(workspace), output_(output), host_bytes_(host_bytes),
        block_bytes_(output->block_bytes()), max_pairs_(max_pairs), numa_node_(numa_node),
        page_bytes_(page_bytes), plan_slots_(plan_slots), rank_(rank),
        world_(world_size), host_owner_(rank == 0), host_(std::make_shared<HostPool>()) {
    TORCH_CHECK(workspace.device().type() == c10::DeviceType::PrivateUse1 &&
                    workspace.scalar_type() == at::kByte && workspace.is_contiguous() &&
                    workspace.numel() > 0 && !workspace.requires_grad(),
                "workspace must be a nonempty contiguous NPU UINT8 tensor");
    TORCH_CHECK(at_npu::native::get_npu_format(workspace) == ACL_FORMAT_ND,
                "workspace must use ND storage");
    TORCH_CHECK(host_bytes > 0, "host_bytes must be positive");
    TORCH_CHECK(host_bytes >= block_bytes_,
                "the Host payload must contain at least one complete block");
    TORCH_CHECK(plan_slots > 0, "plan_slots must be positive");
    TORCH_CHECK(max_pairs > 0 && max_pairs <= kMaxPairs,
                "max_pairs per plan must be in 1..16384");
    TORCH_CHECK(numa_node >= -1 && numa_node <= std::numeric_limits<uint32_t>::max(),
                "invalid Host NUMA node");
    TORCH_CHECK(page_bytes == 2097152 || page_bytes == 1073741824,
                "page_bytes must explicitly select 2 MiB or 1 GiB pages");
    TORCH_CHECK(world_size >= 2 && world_size <= kMaxWorld && rank >= 0 && rank < world_size,
                "rank must belong to a world_size of 2..16");
    TORCH_CHECK(output->device() == workspace.device().index(),
                "device pool must be on the workspace device");
    const c10::OptionalDeviceGuard guard(workspace.device());
    device_ = workspace.device().index();
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(soc && (std::strcmp(soc, "Ascend910B2") == 0 ||
                         std::strcmp(soc, "Ascend910_9382") == 0 ||
                         std::strcmp(soc, "Ascend910_9392") == 0),
                "Fabric H2D AllGather requires Ascend910B2 or Ascend910_9382/9392");
    // The workspace only carries the signal region now: one epoch slot per lane,
    // then two channels of one signal per (source rank, lane).
    const uint64_t signal_bytes =
        static_cast<uint64_t>(kA3Lanes) * kSignalBytes +
        2 * static_cast<uint64_t>(world_) * kA3Lanes * kSignalBytes;
    control_bytes_ = align_up(signal_bytes, 512);
    TORCH_CHECK(static_cast<uint64_t>(workspace.numel()) >= control_bytes_,
                "workspace must hold the signal region");
    output_blocks_ = output->block_num();

    a2_ = std::strcmp(soc, "Ascend910B2") == 0;
    if (a2_) {
      TORCH_CHECK(numa_node_ == -1 && page_bytes_ == 2097152,
                  "A2 shared Host storage requires numa_node=-1 and page_bytes=2 MiB");
      allocation_bytes_ = align_up(payload_offset() + static_cast<uint64_t>(host_bytes_), page_bytes_);
      reservation_bytes_ = align_up(allocation_bytes_, kAliasGranularity);
      if (host_owner_) {
        host_->shared = std::make_unique<SharedHost>(device_);
        host_->shared->create(allocation_bytes_);
        const auto descriptor = host_->shared->descriptor();
        std::memcpy(&handle_, &descriptor, sizeof(descriptor));
        for (int64_t slot = 0; slot < plan_slots_; ++slot)
          std::memset(static_cast<uint8_t*>(host_->cpu()) + slot * slot_stride(), 0, kHeaderBytes);
      }
      return;
    }
    drv::PhysicalProperties prop{};
    prop.side = drv::kHostNuma;
    prop.device = static_cast<uint32_t>(numa_node_);
    prop.page_type = page_bytes_ == 2097152 ? drv::kHugePage : drv::kGiantPage;
    prop.memory_type = drv::kP2PDDR;
    size_t granularity = 0;
    check_driver(drv::halMemGetAllocationGranularity(&prop, 0, &granularity),
                 "halMemGetAllocationGranularity");
    TORCH_CHECK(granularity > 0, "Host allocation granularity is zero");
    allocation_bytes_ = align_up(payload_offset() + static_cast<uint64_t>(host_bytes_),
                                 granularity);
    reservation_bytes_ = align_up(allocation_bytes_, kAliasGranularity);
    int32_t logical_device = 0;
    check(aclrtGetLogicDevIdByUserDevId(device_, &logical_device),
          "aclrtGetLogicDevIdByUserDevId");
    logical_device_ = static_cast<uint32_t>(logical_device);
    if (host_owner_) {
      auto& host = host_->mapping;
      check_driver(drv::halMemCreate(&host.handle, allocation_bytes_, &prop, 0),
                   "halMemCreate(host)");
      host.address = reserve_window(reservation_bytes_, "halMemAddressReserve(host)");
      check_driver(drv::halMemMap(host.address, allocation_bytes_, 0, host.handle, 0),
                   "halMemMap(host)");
      host.mapped = true;
      check_driver(drv::halMemExportToShareableHandleV2(
                       host.handle, drv::kFabricHandle, 0, &handle_),
                   "halMemExportToShareableHandleV2");
      check_driver(drv::halMemTransShareableHandle(drv::kFabricHandle, &handle_,
                                                   &server_, &shareable_),
                   "halMemTransShareableHandle");
      for (int64_t slot = 0; slot < plan_slots_; ++slot)
        std::memset(static_cast<uint8_t*>(host.address) + slot * slot_stride(), 0,
                    kHeaderBytes);
    }
  }

  at::Tensor host_export() const {
    require_alive();
    TORCH_CHECK(host_owner_,
                "only the Host payload owner exports the Fabric handle");
    ShareDescriptor descriptor;
    descriptor.handle = handle_;
    descriptor.allocation_bytes = allocation_bytes_;
    descriptor.reservation_bytes = reservation_bytes_;
    descriptor.rank = static_cast<uint64_t>(rank_);
    auto result = at::empty({static_cast<int64_t>(kDescriptorBytes)},
                            at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(result.data_ptr(), &descriptor, sizeof(descriptor));
    return result;
  }

  void host_authorize(const at::Tensor& pids) {
    require_alive();
    TORCH_CHECK(host_owner_,
                "only the Host payload owner authorizes importer PIDs");
    TORCH_CHECK(pids.device().is_cpu() && pids.scalar_type() == at::kInt &&
                    pids.dim() == 1 && pids.is_contiguous() && pids.numel() > 0,
                "pids must be a contiguous CPU INT32 vector");
    if (a2_) {
      TORCH_CHECK(pids.min().item<int32_t>() > 0, "Host PIDs must be positive");
      // Linux permissions restrict the memfd to the owner's UID. Importers
      // share its PID namespace; the driver PID whitelist applies only to A3.
      return;
    }
    std::vector<int32_t> owned(pids.const_data_ptr<int32_t>(),
                               pids.const_data_ptr<int32_t>() + pids.numel());
    check_driver(drv::halMemSetPidToShareableHandle(shareable_, owned.data(),
                                                    static_cast<uint32_t>(owned.size())),
                 "halMemSetPidToShareableHandle");
  }

  void attach_host(const at::Tensor& descriptor) {
    require_alive();
    TORCH_CHECK(descriptor.device().is_cpu() &&
                    descriptor.scalar_type() == at::kByte &&
                    descriptor.is_contiguous() &&
                    descriptor.numel() == static_cast<int64_t>(kDescriptorBytes),
                "Host share descriptor must be a CPU UINT8 tensor of ",
                kDescriptorBytes, " bytes");
    ShareDescriptor share;
    std::memcpy(&share, descriptor.const_data_ptr(), sizeof(share));
    TORCH_CHECK(share.allocation_bytes >= payload_offset() +
                                              static_cast<uint64_t>(host_bytes_) &&
                    share.reservation_bytes == reservation_bytes_,
                "Host share descriptor does not match this context's layout");
    if (attached_) {
      TORCH_CHECK(std::memcmp(&share.handle, &handle_, sizeof(handle_)) == 0,
                  "Host share descriptor differs from the attached mapping");
      return;
    }
    if (a2_) {
      if (!host_owner_) {
        host_->shared = std::make_unique<SharedHost>(device_);
        SharedHost::Descriptor descriptor;
        std::memcpy(&descriptor, &share.handle, sizeof(descriptor));
        host_->shared->attach(descriptor, share.allocation_bytes);
      } else {
        TORCH_CHECK(std::memcmp(&share.handle, &handle_, sizeof(handle_)) == 0,
                    "Host owner descriptor does not match its allocation");
      }
      host_->shared->register_device();
      handle_ = share.handle;
      attached_ = true;
      return;
    }
    auto& device = host_->device;
    check_driver(drv::halMemImportFromShareableHandleV2(
                     drv::kFabricHandle, &share.handle, logical_device_,
                     &device.handle),
                 "halMemImportFromShareableHandleV2");
    device.address = reserve_window(reservation_bytes_, "halMemAddressReserve(host)");
    check_driver(drv::halMemMap(device.address, share.allocation_bytes, 0,
                                device.handle, 0),
                 "halMemMap(host)");
    device.mapped = true;
    handle_ = share.handle;
    attached_ = true;
  }

  at::Tensor host_buffer() const {
    require_alive();
    TORCH_CHECK(host_owner_ && host_->cpu() != nullptr,
                "only the Host payload owner keeps a CPU view");
    return at::from_blob(host_view_payload(), {host_bytes_},
                         [pool = host_](void*) {},
                         at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  }

  void write_plan(const at::Tensor& pairs, int64_t plan) {
    require_alive();
    TORCH_CHECK(host_owner_ && host_->cpu() != nullptr,
                "only the Host payload owner publishes plans");
    TORCH_CHECK(pairs.device().is_cpu() && pairs.scalar_type() == at::kLong &&
                    pairs.dim() == 2 && pairs.size(1) == 2 && pairs.is_contiguous(),
                "pairs must be a contiguous CPU INT64 [count, 2] tensor");
    TORCH_CHECK(pairs.size(0) <= max_pairs_,
                "pair count exceeds initialized control capacity");
    const uint64_t offset = control_offset(plan);
    const int64_t host_blocks = host_bytes_ / block_bytes_;
    const int64_t* ids = pairs.const_data_ptr<int64_t>();
    std::unordered_set<int64_t> destinations;
    destinations.reserve(pairs.size(0));
    for (int64_t row = 0; row < pairs.size(0); ++row) {
      TORCH_CHECK(ids[row * 2] >= 0 && ids[row * 2] < host_blocks,
                  "source block ID outside the Host payload");
      TORCH_CHECK(ids[row * 2 + 1] >= 0 &&
                      ids[row * 2 + 1] < static_cast<int64_t>(output_blocks_),
                  "destination block ID outside the output region");
      TORCH_CHECK(destinations.insert(ids[row * 2 + 1]).second,
                  "destination block IDs must be unique within one invocation");
    }
    auto* control = static_cast<uint8_t*>(host_->cpu()) + offset;
    if (pairs.numel() > 0)
      std::memcpy(control + kHeaderBytes, ids, pairs.numel() * sizeof(int64_t));
    __atomic_store_n(reinterpret_cast<uint64_t*>(control),
                     static_cast<uint64_t>(pairs.size(0)), __ATOMIC_RELEASE);
  }

  void initialize_workspace() {
    require_alive();
    const c10::OptionalDeviceGuard guard(workspace_.device());
    workspace_.narrow(0, 0, static_cast<int64_t>(control_bytes_)).zero_();
    // Complete locally before the caller's cross-rank initialization barrier;
    // otherwise this clear could erase a peer's first published generation.
    c10_npu::getCurrentNPUStream(device_).synchronize();
  }

  void allgather(const at::Tensor& workspace, int64_t chunk_bytes, int64_t plan) {
    launch_allgather(prepare(workspace, chunk_bytes, plan));
  }

  c10::Dict<std::string, int64_t> memory_info() const {
    require_alive();
    c10::Dict<std::string, int64_t> info;
    info.insert("allocation_bytes", static_cast<int64_t>(allocation_bytes_));
    info.insert("reservation_bytes", static_cast<int64_t>(reservation_bytes_));
    info.insert("payload_offset", static_cast<int64_t>(payload_offset()));
    info.insert("control_stride", static_cast<int64_t>(slot_stride()));
    info.insert("plan_slots", plan_slots_);
    info.insert("host_payload_bytes", host_bytes_);
    info.insert("max_pairs_per_plan", max_pairs_);
    info.insert("block_bytes", block_bytes_);
    info.insert("lanes", static_cast<int64_t>(kA3Lanes));
    info.insert("world_size", world_);
    info.insert("rank", rank_);
    info.insert("control_bytes", static_cast<int64_t>(control_bytes_));
    info.insert("output_blocks", static_cast<int64_t>(output_blocks_));
    info.insert("output_bytes", output_->bytes());
    info.insert("output_base", reinterpret_cast<int64_t>(output_->base()));
    info.insert("host_owner", host_owner_ ? 1 : 0);
    info.insert("device", device_);
    if (host_->alias() != nullptr)
      info.insert("device_address", static_cast<int64_t>(
                                        reinterpret_cast<uintptr_t>(
                                            host_->alias())));
    if (host_->cpu() != nullptr)
      info.insert("host_address", static_cast<int64_t>(
                                      reinterpret_cast<uintptr_t>(
                                          host_->cpu())));
    return info;
  }

  void close() {
    if (closed_) return;
    const c10::OptionalDeviceGuard guard(workspace_.device());
    host_->close();
    closed_ = true;
  }

 private:
  struct HostPool {
    Mapping mapping;
    Mapping device;
    std::unique_ptr<SharedHost> shared;

    void* cpu() const { return shared ? shared->host() : mapping.address; }
    void* alias() const { return shared ? shared->device() : device.address; }
    void close() {
      if (shared) shared->close();
      device.close();
      mapping.close();
    }
  };

  AllgatherLaunch prepare(const at::Tensor& workspace, int64_t chunk_bytes,
                     int64_t plan) const {
    require_alive();
    const c10::OptionalDeviceGuard guard(workspace_.device());
    TORCH_CHECK(workspace.data_ptr() == workspace_.data_ptr() &&
                    workspace.numel() == workspace_.numel() &&
                    workspace.device() == workspace_.device() &&
                    workspace.scalar_type() == at::kByte &&
                    workspace.is_contiguous(),
                "workspace must be the tensor bound during initialization");
    TORCH_CHECK(chunk_bytes > 0 && chunk_bytes % 32 == 0 && chunk_bytes <= 81920,
                "chunk_bytes must be a positive 32-byte multiple, at most 81920");
    TORCH_CHECK(host_->alias() != nullptr,
                "the shared Host payload has not been attached on this rank");
    const uint64_t offset = control_offset(plan);
    AllgatherLaunch args;
    args.lanes = kA3Lanes;
    args.stream = c10_npu::getCurrentNPUStream(device_).stream(true);
    args.control = static_cast<uint8_t*>(host_->alias()) + offset;
    args.source = device_payload();
    args.destination = workspace.data_ptr();
    args.outputs = output_->peer_addresses(rank_, world_);
    args.block_bytes = static_cast<uint32_t>(block_bytes_);
    args.chunk_bytes = static_cast<uint32_t>(chunk_bytes);
    args.rank = static_cast<uint32_t>(rank_);
    args.world = static_cast<uint32_t>(world_);
    return args;
  }

  uint64_t slot_stride() const {
    return align_up(kHeaderBytes + static_cast<uint64_t>(max_pairs_) * sizeof(Pair), 512);
  }

  uint64_t payload_offset() const {
    return slot_stride() * static_cast<uint64_t>(plan_slots_);
  }

  uint64_t control_offset(int64_t plan) const {
    TORCH_CHECK(plan >= 0 && plan < plan_slots_,
                "plan index outside initialized control slots");
    return static_cast<uint64_t>(plan) * slot_stride();
  }

  void* device_payload() const {
    return static_cast<uint8_t*>(host_->alias()) + payload_offset();
  }

  void* host_view_payload() const {
    return static_cast<uint8_t*>(host_->cpu()) + payload_offset();
  }

  void require_alive() const {
    TORCH_CHECK(!closed_, "Fabric H2D AllGather context is closed");
  }

  at::Tensor workspace_;
  c10::intrusive_ptr<xllm_kernel::fabric_h2d::DevicePool> output_;
  int64_t host_bytes_, block_bytes_, max_pairs_, numa_node_, page_bytes_,
      plan_slots_, rank_, world_;
  bool host_owner_;
  int32_t device_ = 0;
  uint32_t logical_device_ = 0;
  uint64_t allocation_bytes_ = 0, reservation_bytes_ = 0, control_bytes_ = 0,
           output_blocks_ = 0;
  bool a2_ = false;
  bool attached_ = false;
  bool closed_ = false;
  uint32_t server_ = 0;
  uint64_t shareable_ = 0;
  drv::FabricHandle handle_{};
  std::shared_ptr<HostPool> host_;
};

namespace {

at::Tensor host_pid() {
  const int32_t pid = static_cast<int32_t>(drv::drvDeviceGetBareTgid());
  TORCH_CHECK(pid > 0, "drvDeviceGetBareTgid failed to obtain the Host PID");
  return at::tensor({pid}, at::TensorOptions().dtype(at::kInt));
}
}  // namespace

void register_allgather(torch::Library& m) {
  m.class_<xllm_kernel::fabric_transfer::Context>("FabricGroupH2DAllGatherContext")
      .def(torch::init<const at::Tensor&,
                       const c10::intrusive_ptr<xllm_kernel::fabric_h2d::DevicePool>&,
                       int64_t, int64_t, int64_t, int64_t, int64_t,
                       int64_t, int64_t>(),
           "",
           {torch::arg("workspace"), torch::arg("output"), torch::arg("host_bytes"),
            torch::arg("max_pairs"),
            torch::arg("numa_node"), torch::arg("page_bytes"),
            torch::arg("plan_slots") = int64_t{1}, torch::arg("rank") = int64_t{0},
            torch::arg("world_size") = int64_t{1}})
      .def("host_export", &xllm_kernel::fabric_transfer::Context::host_export)
      .def("host_authorize", &xllm_kernel::fabric_transfer::Context::host_authorize)
      .def("attach_host", &xllm_kernel::fabric_transfer::Context::attach_host)
      .def("host_buffer", &xllm_kernel::fabric_transfer::Context::host_buffer)
      .def("write_plan", &xllm_kernel::fabric_transfer::Context::write_plan)
      .def("initialize_workspace",
           &xllm_kernel::fabric_transfer::Context::initialize_workspace)
      .def("copy", &xllm_kernel::fabric_transfer::Context::allgather)
      .def("memory_info", &xllm_kernel::fabric_transfer::Context::memory_info)
      .def("close", &xllm_kernel::fabric_transfer::Context::close);
  m.def("fabric_h2d_allgather_host_pid() -> Tensor");
}
}  // namespace xllm_kernel::fabric_transfer

TORCH_LIBRARY_IMPL(xllm_kernel, CompositeExplicitAutograd, m) {
  m.impl("fabric_h2d_allgather_host_pid", &xllm_kernel::fabric_transfer::host_pid);
}
