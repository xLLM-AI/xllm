// SPDX-License-Identifier: MIT
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <sys/mman.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "csrc/ascendc/fabric_block_copy/launch.h"
#include "csrc/ascendc/fabric_block_copy/layout.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace xllm_kernel::fabric_h2d {
namespace {
using xllm_kernel::fabric_transfer::CopyLaunch;
using xllm_kernel::fabric_transfer::kA3Lanes;
using xllm_kernel::fabric_transfer::kHeaderBytes;
using xllm_kernel::fabric_transfer::Pair;

constexpr int64_t kMaxPairs = 16 * 1024;

// Decimal 4 GB leaves room for the largest chunk in UINT32 ceiling division.
constexpr int64_t kMaxBlockBytes = 4'000'000'000;

inline void check_block_bytes(int64_t block_bytes) {
  TORCH_CHECK(
      block_bytes > 0 && block_bytes % 32 == 0 && block_bytes <= kMaxBlockBytes,
      "block_bytes must be a positive 32-byte multiple, at most 4 GB "
      "(4000000000 bytes)");
}

inline void check(aclError status, const char* operation) {
  TORCH_CHECK(
      status == ACL_SUCCESS, operation, " failed with ACL status ", status);
}

enum class HostAllocation { Sdk, HugeTlb };

// Both platforms use MAPPED registration. Allocation is chosen explicitly
// before touching storage; registration failure never switches allocators.
struct RegisteredMapping {
  RegisteredMapping(int32_t device_id, HostAllocation allocation)
      : device_id(device_id), allocation(allocation) {}

  int32_t device_id;
  HostAllocation allocation;
  void* host = nullptr;
  void* device = nullptr;
  void* mapping = nullptr;
  uint64_t mapping_bytes = 0;

  void allocate(uint64_t bytes, uint64_t page_bytes) {
    if (allocation == HostAllocation::Sdk) {
      check(aclrtMallocHost(&host, bytes), "aclrtMallocHost");
    } else {
      // Explicit HugeTLB pages require reserved backing. Omitting
      // MAP_NORESERVE makes insufficient huge-page capacity fail at mmap.
      constexpr int kHuge2MiB = 21 << MAP_HUGE_SHIFT;
      constexpr int kHuge1GiB = 30 << MAP_HUGE_SHIFT;
      const int huge_flag = page_bytes == 2097152 ? kHuge2MiB : kHuge1GiB;
      void* address =
          mmap(nullptr,
               bytes,
               PROT_READ | PROT_WRITE,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | huge_flag,
               -1,
               0);
      TORCH_CHECK(address != MAP_FAILED,
                  "mmap HugeTLB Host storage failed: ",
                  std::strerror(errno),
                  "; reserve ",
                  page_bytes,
                  "-byte HugeTLB pages before allocating Host pools");
      mapping = address;
      mapping_bytes = bytes;
      host = address;
      TORCH_CHECK(madvise(host, bytes, MADV_DONTFORK) == 0,
                  "madvise Host DONTFORK failed: ",
                  std::strerror(errno));
      // Fault in the reserved physical pages before device registration.
      std::memset(host, 0, bytes);
    }
    check(aclrtHostRegister(host, bytes, ACL_HOST_REGISTER_MAPPED, &device),
          "aclrtHostRegister(MAPPED)");
    TORCH_CHECK(device != nullptr,
                "Host registration returned a null device alias");
  }

  void close() {
    if (device) {
      check(aclrtHostUnregister(host), "aclrtHostUnregister");
      device = nullptr;
    }
    if (host) {
      if (allocation == HostAllocation::Sdk) {
        check(aclrtFreeHost(host), "aclrtFreeHost");
      } else {
        TORCH_CHECK(munmap(mapping, mapping_bytes) == 0,
                    "munmap Host storage failed: ",
                    std::strerror(errno));
        mapping = nullptr;
      }
      host = nullptr;
    }
  }

  ~RegisteredMapping() {
    if (!host) return;
    const c10::OptionalDeviceGuard guard(
        c10::Device(c10::DeviceType::PrivateUse1, device_id));
    if (device && aclrtHostUnregister(host) != ACL_SUCCESS) {
      TORCH_WARN("Host automatic unregister failed");
      return;
    }
    if (allocation == HostAllocation::Sdk) {
      if (aclrtFreeHost(host) != ACL_SUCCESS)
        TORCH_WARN("Host automatic free failed");
    } else if (munmap(mapping, mapping_bytes) != 0) {
      TORCH_WARN("Host automatic unmap failed");
    }
  }
};

// Shared by payload and control arenas. SDK allocation owns its page policy;
// HugeTLB allocation reserves the selected physical page size explicitly.
struct FabricMemory {
  RegisteredMapping registered;
  uint64_t physical_bytes = 0;
  uint64_t page_bytes;

  FabricMemory(int32_t device_id,
               uint64_t requested,
               HostAllocation allocation,
               uint64_t page_bytes)
      : registered(device_id, allocation), page_bytes(page_bytes) {
    const c10::OptionalDeviceGuard guard(
        c10::Device(c10::DeviceType::PrivateUse1, device_id));
    const uint64_t arena_granularity = page_bytes;
    TORCH_CHECK(
        requested <= std::numeric_limits<int64_t>::max() - arena_granularity,
        "Host allocation size overflow");
    physical_bytes = (requested + arena_granularity - 1) / arena_granularity *
                     arena_granularity;
    registered.allocate(physical_bytes, page_bytes);
  }

  void close(int32_t device_id) {
    const c10::OptionalDeviceGuard guard(
        c10::Device(c10::DeviceType::PrivateUse1, device_id));
    registered.close();
  }

  void* host_address() const { return registered.host; }
  void* device_address() const { return registered.device; }
  bool is_open() const { return registered.device != nullptr; }

  c10::Dict<std::string, int64_t> memory_info() const {
    c10::Dict<std::string, int64_t> info;
    info.insert("host_address", reinterpret_cast<int64_t>(host_address()));
    info.insert("device_address", reinterpret_cast<int64_t>(device_address()));
    info.insert("host_register_mapped", true);
    info.insert("host_pinned_allocation",
                registered.allocation == HostAllocation::Sdk);
    info.insert(
        "host_hugetlb_page_bytes",
        registered.allocation == HostAllocation::HugeTlb ? page_bytes : 0);
    info.insert("physical_bytes", physical_bytes);
    info.insert("device_reservation_bytes", 0);
    info.insert("host_reservation_bytes", 0);
    return info;
  }
};

struct ControlRegion {
  FabricMemory* memory;
  uint64_t offset;
  uint64_t bytes;
  bool in_use = false;
};

struct ControlArena {
  std::unique_ptr<FabricMemory> memory;
  std::vector<std::unique_ptr<ControlRegion>> regions;
};

ControlRegion* claim_controls(ControlArena& arena, uint64_t bytes) {
  for (size_t i = 0; i < arena.regions.size(); ++i) {
    auto& region = *arena.regions[i];
    if (region.in_use) continue;
    // Coalesce returned regions at allocation time. Returning a region only
    // flips its state, so transfer destruction needs no allocation or driver
    // call.
    while (i + 1 < arena.regions.size() && !arena.regions[i + 1]->in_use) {
      region.bytes += arena.regions[i + 1]->bytes;
      arena.regions.erase(arena.regions.begin() + i + 1);
    }
    if (region.bytes < bytes) continue;
    if (region.bytes > bytes) {
      auto rest = std::make_unique<ControlRegion>(ControlRegion{
          region.memory, region.offset + bytes, region.bytes - bytes});
      arena.regions.insert(arena.regions.begin() + i + 1, std::move(rest));
      region.bytes = bytes;
    }
    region.in_use = true;
    return &region;
  }
  return nullptr;
}

// The kernel reads the published plan from the device alias of the Host
// control slot; both payload endpoints already carry device aliases.
CopyLaunch copy_launch(uint32_t lanes,
                       void* stream,
                       void* control,
                       void* source,
                       void* output,
                       int64_t block_bytes,
                       int64_t chunk_bytes) {
  CopyLaunch args;
  args.lanes = lanes;
  args.stream = stream;
  args.control = control;
  args.source = source;
  args.output = output;
  args.block_bytes = static_cast<uint32_t>(block_bytes);
  args.chunk_bytes = static_cast<uint32_t>(chunk_bytes);
  return args;
}
}  // namespace

class DevicePool : public torch::CustomClassHolder {
 public:
  DevicePool(const at::Tensor& tensor, int64_t block_bytes);
  at::Tensor tensor() const;
  int64_t block_bytes() const { return block_bytes_; }
  int64_t block_num() const { return block_num_; }
  int64_t bytes() const { return block_num_ * block_bytes_; }
  int64_t device() const { return buffer_.device().index(); }
  void* base() const { return buffer_.data_ptr(); }

  c10::Dict<std::string, int64_t> memory_info() const;

 private:
  at::Tensor buffer_;
  int64_t block_bytes_, block_num_;
};

DevicePool::DevicePool(const at::Tensor& tensor, int64_t block_bytes)
    : block_bytes_(block_bytes) {
  check_block_bytes(block_bytes);
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                  tensor.is_contiguous() && tensor.numel() > 0 &&
                  !tensor.requires_grad(),
              "device pool requires a nonempty contiguous NPU tensor without "
              "gradients");
  TORCH_CHECK(at_npu::native::get_npu_format(tensor) == ACL_FORMAT_ND,
              "device pool tensor must use ND storage");
  TORCH_CHECK(tensor.numel() <=
                  std::numeric_limits<int64_t>::max() / tensor.element_size(),
              "device pool bytes must fit int64");
  const int64_t bytes = tensor.numel() * tensor.element_size();
  TORCH_CHECK(bytes % block_bytes == 0,
              "device tensor bytes must contain whole blocks");
  // A separate TensorImpl retains storage even if the caller changes metadata.
  buffer_ = tensor.detach().view(at::kByte).reshape(
      {bytes / block_bytes, block_bytes});
  block_num_ = bytes / block_bytes;
}

at::Tensor DevicePool::tensor() const {
  return buffer_.view({block_num_, block_bytes_});
}

c10::Dict<std::string, int64_t> DevicePool::memory_info() const {
  c10::Dict<std::string, int64_t> info;
  info.insert("bytes", bytes());
  info.insert("block_bytes", block_bytes_);
  info.insert("block_num", block_num_);
  info.insert("device", device());
  info.insert("address", reinterpret_cast<int64_t>(base()));
  return info;
}

class HostPool : public torch::CustomClassHolder {
 public:
  HostPool(int64_t device,
           int64_t block_bytes,
           int64_t block_num,
           int64_t numa_node,
           int64_t page_bytes,
           const std::string& allocation)
      : block_bytes_(block_bytes),
        block_num_(block_num),
        numa_node_(numa_node) {
    check_block_bytes(block_bytes);
    TORCH_CHECK(
        block_num > 0 &&
            block_num <= std::numeric_limits<int64_t>::max() / block_bytes,
        "block_num must be positive and pool bytes must fit int64");
    TORCH_CHECK(
        device >= 0 && device <= std::numeric_limits<c10::DeviceIndex>::max(),
        "invalid NPU device index");
    TORCH_CHECK(allocation == "sdk" || allocation == "hugetlb",
                "Host allocation must be sdk or hugetlb");
    allocation_ =
        allocation == "sdk" ? HostAllocation::Sdk : HostAllocation::HugeTlb;
    TORCH_CHECK(numa_node == -1,
                "Registered Host allocation requires numa_node=-1");
    TORCH_CHECK(
        page_bytes == 2097152 || (allocation_ == HostAllocation::HugeTlb &&
                                  page_bytes == 1073741824),
        "page_bytes must be 2097152, or 1073741824 with hugetlb allocation");
    device_ = static_cast<int32_t>(device);
    const c10::OptionalDeviceGuard guard(
        c10::Device(c10::DeviceType::PrivateUse1, device_));
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(soc && (std::strcmp(soc, "Ascend910_9382") == 0 ||
                        std::strcmp(soc, "Ascend910_9392") == 0 ||
                        std::strcmp(soc, "Ascend910B2") == 0),
                "Fabric transfers require Ascend910_9382/9392 or Ascend910B2");
    if (std::strcmp(soc, "Ascend910B2") == 0) {
      int64_t cores = 0;
      check(aclrtGetDeviceInfo(device_, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores),
            "aclrtGetDeviceInfo(VECTOR_CORE_NUM)");
      TORCH_CHECK(cores > 0, "device has no vector cores");
      copy_lanes_ = static_cast<uint32_t>(cores);
    }
    memory_ = std::make_shared<FabricMemory>(
        device_, block_bytes * block_num, allocation_, page_bytes);
  }

  at::Tensor tensor() const {
    require_open();
    return at::from_blob(
        memory_->host_address(),
        {block_num_, block_bytes_},
        [owner = memory_](void*) {},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  }
  c10::Dict<std::string, int64_t> memory_info() const {
    require_open();
    auto info = memory_->memory_info();
    info.insert("block_bytes", block_bytes_);
    info.insert("block_num", block_num_);
    info.insert("host_payload_bytes", block_bytes_ * block_num_);
    info.insert("device", device_);
    int64_t control_physical = 0;
    int64_t control_active = 0;
    for (const auto& arena : controls_) {
      control_physical += arena->memory->physical_bytes;
      for (const auto& region : arena->regions)
        if (region->in_use) control_active += region->bytes;
    }
    info.insert("control_physical_bytes", control_physical);
    info.insert("control_active_bytes", control_active);
    info.insert("total_physical_bytes",
                memory_->physical_bytes + control_physical);
    return info;
  }
  int64_t block_bytes() const { return block_bytes_; }
  int64_t block_num() const { return block_num_; }
  int64_t device() const { return device_; }
  int64_t numa_node() const { return numa_node_; }
  uint32_t copy_lanes() const { return copy_lanes_; }
  void* device_base() const {
    require_open();
    return memory_->device_address();
  }
  void require_open() const {
    TORCH_CHECK(memory_->is_open(), "Fabric Host pool is closed");
  }
  ControlRegion* allocate_controls(uint64_t bytes) {
    require_open();
    for (auto& arena : controls_)
      if (auto* region = claim_controls(*arena, bytes)) return region;
    auto arena = std::make_unique<ControlArena>();
    arena->memory =
        std::make_unique<FabricMemory>(device_, bytes, allocation_, 2097152);
    arena->regions.push_back(std::make_unique<ControlRegion>(
        ControlRegion{arena->memory.get(), 0, arena->memory->physical_bytes}));
    controls_.push_back(std::move(arena));
    return claim_controls(*controls_.back(), bytes);
  }
  void release_controls(ControlRegion* region) { region->in_use = false; }
  void close() {
    for (auto& arena : controls_) arena->memory->close(device_);
    memory_->close(device_);
  }

 private:
  int64_t block_bytes_, block_num_, numa_node_;
  HostAllocation allocation_;
  int32_t device_ = 0;
  uint32_t copy_lanes_ = kA3Lanes;
  std::shared_ptr<FabricMemory> memory_;
  std::vector<std::unique_ptr<ControlArena>> controls_;
};

class Transfer : public torch::CustomClassHolder {
 public:
  Transfer(c10::intrusive_ptr<HostPool> host_pool,
           c10::intrusive_ptr<DevicePool> device_pool,
           int64_t slots_per_direction,
           int64_t max_pairs,
           int64_t chunk_bytes)
      : host_(std::move(host_pool)),
        device_(std::move(device_pool)),
        slots_(slots_per_direction),
        max_pairs_(max_pairs),
        chunk_bytes_(chunk_bytes) {
    host_->require_open();
    TORCH_CHECK(host_->block_bytes() == device_->block_bytes(),
                "Host and device pools must have the same block_bytes");
    TORCH_CHECK(host_->device() == device_->device(),
                "pools must target the same NPU device");
    TORCH_CHECK(slots_ > 0, "slots_per_direction must be positive");
    TORCH_CHECK(max_pairs_ > 0 && max_pairs_ <= kMaxPairs,
                "max_pairs per slot must be in 1..16384");
    TORCH_CHECK(
        chunk_bytes > 0 && chunk_bytes % 32 == 0 && chunk_bytes <= 81920,
        "chunk_bytes must be a positive 32-byte multiple, at most 81920");
    stride_ = (kHeaderBytes + max_pairs_ * sizeof(Pair) + 511) / 512 * 512;
    TORCH_CHECK(slots_ <= std::numeric_limits<int64_t>::max() / 2 / stride_,
                "control storage must fit int64");
    controls_ = host_->allocate_controls(stride_ * slots_ * 2);
    for (int64_t slot = 0; slot < slots_ * 2; ++slot)
      std::memset(static_cast<uint8_t*>(controls_->memory->host_address()) +
                      controls_->offset + slot * stride_,
                  0,
                  kHeaderBytes);
  }
  ~Transfer() { close(); }

  void set_h2d_pairs(const at::Tensor& pairs, int64_t slot) {
    set_pairs(pairs, slot, false);
  }
  void set_d2h_pairs(const at::Tensor& pairs, int64_t slot) {
    set_pairs(pairs, slot, true);
  }
  void submit(const at::Tensor& buffer, int64_t slot, bool to_host) const {
    require_open();
    const uint64_t offset = control_offset(slot, to_host);
    TORCH_CHECK(
        buffer.device().index() == device_->device() &&
            buffer.scalar_type() == at::kByte && buffer.is_contiguous() &&
            buffer.data_ptr() == device_->base() &&
            buffer.numel() == device_->block_num() * device_->block_bytes(),
        "device buffer must be the bound pool's byte view");
    const c10::OptionalDeviceGuard guard(buffer.device());
    const auto stream = c10_npu::getCurrentNPUStream(device_->device());
    const CopyLaunch args =
        copy_launch(host_->copy_lanes(),
                    stream.stream(true),
                    static_cast<uint8_t*>(controls_->memory->device_address()) +
                        controls_->offset + offset,
                    to_host ? device_->base() : host_->device_base(),
                    to_host ? host_->device_base() : device_->base(),
                    host_->block_bytes(),
                    chunk_bytes_);
    if (to_host)
      xllm_kernel::fabric_transfer::launch_d2h(args);
    else
      xllm_kernel::fabric_transfer::launch_h2d(args);
  }
  c10::Dict<std::string, int64_t> memory_info() const {
    require_open();
    c10::Dict<std::string, int64_t> info;
    info.insert("host_address",
                reinterpret_cast<int64_t>(controls_->memory->host_address()) +
                    controls_->offset);
    info.insert("device_address",
                reinterpret_cast<int64_t>(controls_->memory->device_address()) +
                    controls_->offset);
    info.insert("slots_per_direction", slots_);
    info.insert("control_stride", stride_);
    info.insert("h2d_control_offset", 0);
    info.insert("d2h_control_offset", stride_ * slots_);
    info.insert("control_bytes", stride_ * slots_ * 2);
    info.insert("max_pairs_per_slot", max_pairs_);
    info.insert("total_pair_capacity", max_pairs_ * slots_ * 2);
    return info;
  }
  void close() {
    if (controls_) {
      host_->release_controls(controls_);
      controls_ = nullptr;
    }
  }

 private:
  void set_pairs(const at::Tensor& pairs, int64_t slot, bool to_host) {
    require_open();
    const uint64_t offset = control_offset(slot, to_host);
    TORCH_CHECK(pairs.device().is_cpu() && pairs.scalar_type() == at::kLong &&
                    pairs.dim() == 2 && pairs.size(1) == 2 &&
                    pairs.is_contiguous(),
                "pairs must be a contiguous CPU INT64 [count, 2] tensor");
    TORCH_CHECK(pairs.size(0) <= max_pairs_,
                "pair count exceeds initialized control capacity");
    const auto* ids = pairs.const_data_ptr<int64_t>();
    const int64_t source_blocks =
        to_host ? device_->block_num() : host_->block_num();
    const int64_t destination_blocks =
        to_host ? host_->block_num() : device_->block_num();
    std::unordered_set<int64_t> destinations;
    destinations.reserve(pairs.size(0));
    for (int64_t row = 0; row < pairs.size(0); ++row) {
      TORCH_CHECK(ids[row * 2] >= 0 && ids[row * 2] < source_blocks,
                  "source block ID outside ",
                  to_host ? "HBM buffer" : "Host buffer");
      TORCH_CHECK(
          ids[row * 2 + 1] >= 0 && ids[row * 2 + 1] < destination_blocks,
          "destination block ID outside ",
          to_host ? "Host buffer" : "HBM buffer");
      TORCH_CHECK(destinations.insert(ids[row * 2 + 1]).second,
                  "destination block IDs must be unique within one invocation");
    }
    auto* control = static_cast<uint8_t*>(controls_->memory->host_address()) +
                    controls_->offset + offset;
    if (pairs.numel() > 0)
      std::memcpy(control + kHeaderBytes, ids, pairs.numel() * sizeof(int64_t));
    __atomic_store_n(reinterpret_cast<uint64_t*>(control),
                     static_cast<uint64_t>(pairs.size(0)),
                     __ATOMIC_RELEASE);
  }
  uint64_t control_offset(int64_t slot, bool to_host) const {
    TORCH_CHECK(slot >= 0 && slot < slots_,
                "slot index outside initialized control slots");
    return static_cast<uint64_t>((to_host ? slots_ : 0) + slot) * stride_;
  }
  void require_open() const {
    TORCH_CHECK(controls_ != nullptr, "Fabric transfer is closed");
    host_->require_open();
  }
  c10::intrusive_ptr<HostPool> host_;
  c10::intrusive_ptr<DevicePool> device_;
  int64_t slots_, max_pairs_, chunk_bytes_;
  uint64_t stride_ = 0;
  ControlRegion* controls_ = nullptr;
};

void submit_h2d(const at::Tensor& buffer,
                const c10::intrusive_ptr<Transfer>& transfer,
                int64_t slot) {
  transfer->submit(buffer, slot, false);
}
void submit_d2h(const at::Tensor& buffer,
                const c10::intrusive_ptr<Transfer>& transfer,
                int64_t slot) {
  transfer->submit(buffer, slot, true);
}

}  // namespace xllm_kernel::fabric_h2d

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.class_<xllm_kernel::fabric_h2d::HostPool>("FabricHostPool")
      .def(torch::init<int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       const std::string&>(),
           "",
           {torch::arg("device"),
            torch::arg("block_bytes"),
            torch::arg("block_num"),
            torch::arg("numa_node"),
            torch::arg("page_bytes"),
            torch::arg("allocation") = std::string("hugetlb")})
      .def("tensor", &xllm_kernel::fabric_h2d::HostPool::tensor)
      .def("block_bytes", &xllm_kernel::fabric_h2d::HostPool::block_bytes)
      .def("block_num", &xllm_kernel::fabric_h2d::HostPool::block_num)
      .def("device", &xllm_kernel::fabric_h2d::HostPool::device)
      .def("memory_info", &xllm_kernel::fabric_h2d::HostPool::memory_info)
      .def("close", &xllm_kernel::fabric_h2d::HostPool::close);
  m.class_<xllm_kernel::fabric_h2d::DevicePool>("FabricDevicePool")
      .def(torch::init<const at::Tensor&, int64_t>())
      .def("tensor", &xllm_kernel::fabric_h2d::DevicePool::tensor)
      .def("block_bytes", &xllm_kernel::fabric_h2d::DevicePool::block_bytes)
      .def("block_num", &xllm_kernel::fabric_h2d::DevicePool::block_num)
      .def("device", &xllm_kernel::fabric_h2d::DevicePool::device)
      .def("memory_info", &xllm_kernel::fabric_h2d::DevicePool::memory_info);
  m.class_<xllm_kernel::fabric_h2d::Transfer>("FabricBlockTransfer")
      .def(torch::init<c10::intrusive_ptr<xllm_kernel::fabric_h2d::HostPool>,
                       c10::intrusive_ptr<xllm_kernel::fabric_h2d::DevicePool>,
                       int64_t,
                       int64_t,
                       int64_t>())
      .def("set_h2d_pairs", &xllm_kernel::fabric_h2d::Transfer::set_h2d_pairs)
      .def("set_d2h_pairs", &xllm_kernel::fabric_h2d::Transfer::set_d2h_pairs)
      .def("memory_info", &xllm_kernel::fabric_h2d::Transfer::memory_info)
      .def("close", &xllm_kernel::fabric_h2d::Transfer::close);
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
  m.impl("fabric_h2d", &xllm_kernel::fabric_h2d::submit_h2d);
  m.impl("fabric_d2h", &xllm_kernel::fabric_h2d::submit_d2h);
}
