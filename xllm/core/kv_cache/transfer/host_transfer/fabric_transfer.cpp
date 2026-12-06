/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/kv_cache/transfer/host_transfer/fabric_transfer.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <glog/logging.h>
#include <pybind11/embed.h>
#include <torch/custom_class_detail.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/parallel_state/process_group.h"
#include "core/kv_cache/storage/cache_layout_builder.h"
#include "core/kv_cache/storage/kv_cache.h"
#include "core/kv_cache/storage/tensor_byte_size.h"
#include "core/kv_cache/transfer/host_transfer/transfer_utils.h"
#include "core/platform/device.h"
#include "core/platform/layer_synchronizer.h"

namespace xllm {
namespace {

constexpr int64_t kMaxPairs = 16384;
constexpr int64_t kChunkBytes = 32768;
constexpr int64_t kHugePageBytes = 2 * 1024 * 1024;

// Use the registered kernel ABI. Only initialization needs the Python package
// loader; transfers dispatch directly on the Worker's current NPU stream.
template <typename... Args>
torch::jit::Object make_fabric_object(const char* name, Args&&... args) {
  const auto type = torch::getCustomClass(
      std::string("__torch__.torch.classes.xllm_kernel.") + name);
  CHECK(type != nullptr) << "Fabric kernel class is not registered: " << name;
  torch::jit::Object object(nullptr, type);
  object.run_method("__init__", std::forward<Args>(args)...);
  return object;
}

// One control slot per direction binds this layer's device tensor to a role's
// Host pool. Host payload rows interleave all the layers in that group.
struct FabricTensorTransfer {
  int32_t group_id;
  int64_t host_layer_offset;
  int64_t host_block_stride;
  int64_t device_block_stride;
  int64_t units_per_block;
  int64_t max_pairs;
  bool write_owner;
  torch::jit::Object transfer;
  torch::Tensor buffer;
  StreamEventPtr h2d_done;
  StreamEventPtr d2h_done;

  void submit(const std::vector<HostKVMapping>& mappings,
              Stream& stream,
              bool load) {
    static const auto h2d = c10::Dispatcher::singleton().findSchemaOrThrow(
        "xllm_kernel::fabric_h2d", "");
    static const auto d2h = c10::Dispatcher::singleton().findSchemaOrThrow(
        "xllm_kernel::fabric_d2h", "");
    auto& done = load ? h2d_done : d2h_done;
    const int64_t total =
        static_cast<int64_t>(mappings.size()) * units_per_block;
    for (int64_t begin = 0; begin < total; begin += max_pairs) {
      const int64_t count = std::min(max_pairs, total - begin);
      auto pairs = torch::empty(
          {count, 2}, torch::dtype(torch::kInt64).device(torch::kCPU));
      auto ids = pairs.accessor<int64_t, 2>();
      for (int64_t n = 0; n < count; ++n) {
        const auto& mapping = mappings[(begin + n) / units_per_block];
        const int64_t unit = (begin + n) % units_per_block;
        const int64_t host = mapping.host_block_id * host_block_stride +
                             host_layer_offset + unit;
        const int64_t device =
            mapping.device_block_id * device_block_stride + unit;
        ids[n][0] = load ? host : device;
        ids[n][1] = load ? device : host;
      }
      // The kernel reads the mapped control table asynchronously. Only its
      // completion makes the slot writable by the CPU again.
      if (done) {
        CHECK(done->synchronize())
            << "Failed to retire the Fabric block table.";
      }
      transfer.run_method(load ? "set_h2d_pairs" : "set_d2h_pairs", pairs, 0);
      torch::jit::Stack stack{buffer, transfer._ivalue(), int64_t{0}};
      (load ? h2d : d2h).callBoxed(&stack);
      if (!done) {
        done = std::make_shared<StreamEvent>(buffer.device().type());
      }
      stream.record_event(*done);
    }
  }
};

class FabricHostKVTransfer final : public HostKVTransfer {
 public:
  FabricHostKVTransfer(HostKVLayout layout,
                       const Device& device,
                       const Stream& compute_stream,
                       uint32_t layer_copy_batches,
                       const FabricHostAllocator& allocator)
      : HostKVTransfer(std::move(layout)),
        compute_stream_(compute_stream),
        load_stream_(device.unwrap()),
        offload_stream_(device.unwrap()),
        layers_per_event_(get_layers_per_event(this->layout().num_layers(),
                                               layer_copy_batches)),
        ranges_(
            build_layer_ranges(this->layout().num_layers(), layers_per_event_)),
        layers_(this->layout().num_layers()) {
    for (const auto& group : this->layout().groups()) {
      for (const auto& layer : group.layers) {
        for (const auto& [role, tensor] : layer.device_roles) {
          const auto& host = group.host_roles.at(role);
          const auto& binding = allocator.binding(host);
          auto host_pool = binding.pool;
          const int64_t unit_bytes =
              host_pool.run_method("block_bytes").toInt();
          const int64_t unit_elements = unit_bytes / tensor.element_size();
          const int64_t row_elements = tensor[0].numel();
          CHECK_EQ(row_elements % unit_elements, 0);
          CHECK_EQ(tensor.stride(0) % unit_elements, 0)
              << "Fabric cannot address the device block stride for "
              << KVCacheTensorRole(role).to_string();
          const int64_t units_per_block = row_elements / unit_elements;
          // A checkpoint contains the leading Conv/SSM rows of a physical
          // slot. Borrow the full span so each block ID retains its stride.
          const int64_t span =
              (tensor.size(0) - 1) * tensor.stride(0) + row_elements;
          CHECK_EQ(at_npu::native::get_npu_format(tensor), ACL_FORMAT_ND)
              << "Fabric Host KV requires ND device storage.";
          auto storage =
              tensor.is_contiguous() ? tensor : tensor.as_strided({span}, {1});
          auto device_pool =
              make_fabric_object("FabricDevicePool", storage, unit_bytes);
          const int64_t max_pairs = std::min(
              kMaxPairs,
              std::max(host.size(0), tensor.size(0)) * units_per_block);
          auto transfer = make_fabric_object("FabricBlockTransfer",
                                             host_pool._ivalue(),
                                             device_pool._ivalue(),
                                             /*slots_per_direction=*/1,
                                             max_pairs,
                                             kChunkBytes);
          layers_[layer.absolute_layer_id].push_back(
              {group.group_id,
               layer.group_layer_slot * units_per_block,
               host.size(1) * units_per_block,
               tensor.stride(0) / unit_elements,
               units_per_block,
               max_pairs,
               binding.write_owner,
               std::move(transfer),
               device_pool.run_method("tensor").toTensor(),
               {},
               {}});
        }
      }
    }
    LOG(INFO) << "Using Fabric Host KV transfer on device " << device.index();
  }

  ~FabricHostKVTransfer() override { drain(); }

  HostKVLoadHandle prepare_load(const HostKVRequest& request) override {
    HostKVLoadHandle handle = HostKVTransfer::prepare_load(request);
    handle.producer_ready = compute_stream_.record_event();
    CHECK(handle.producer_ready)
        << "Could not record Fabric H2D producer event.";
    return handle;
  }

  void drain() override {
    if (!drained_) {
      CHECK_EQ(load_stream_.synchronize(), 0);
      CHECK_EQ(offload_stream_.synchronize(), 0);
      drained_ = true;
    }
  }

 private:
  uint32_t layers_per_event() const override { return layers_per_event_; }
  uint32_t load_event_count() const override {
    return static_cast<uint32_t>(ranges_.size());
  }

  void copy_range(const GroupedHostKVMappings& groups,
                  LayerRange range,
                  bool load) {
    Stream& stream = load ? load_stream_ : offload_stream_;
    for (int64_t layer = range.begin; layer < range.end; ++layer) {
      for (auto& binding : layers_[layer]) {
        const auto group = groups.find(binding.group_id);
        if (group != groups.end() && (load || binding.write_owner)) {
          binding.submit(group->second, stream, load);
        }
      }
    }
  }

  bool load_impl(const HostKVRequest& request,
                 const HostKVLoadHandle& handle) override {
    std::lock_guard lock(load_mutex_);
    const auto guard = load_stream_.set_stream_guard();
    if (!load_stream_.wait_event(handle.producer_ready)) {
      return false;
    }
    const auto target = group_mappings(request.target_mappings);
    for (size_t i = 0; i < ranges_.size(); ++i) {
      copy_range(target, ranges_[i], /*load=*/true);
      if (!handle.synchronizer->record_stream(i, &load_stream_)) {
        CHECK_EQ(load_stream_.synchronize(), 0);
        return false;
      }
    }
    if (!request.draft_mappings.empty()) {
      copy_range(group_mappings(request.draft_mappings),
                 {0, layout().num_layers()},
                 /*load=*/true);
      if (!handle.synchronizer->record_stream(load_event_count(),
                                              &load_stream_)) {
        CHECK_EQ(load_stream_.synchronize(), 0);
        return false;
      }
    }
    return true;
  }

  // The model may expose each layer, a group of layers, or only the forward
  // boundary. Copy each group on the first event which certifies its contents.
  class PrefillWriteback final : public FabricPrefillWriteback {
   public:
    PrefillWriteback(FabricHostKVTransfer& owner,
                     const HostKVRequest& request,
                     const Stream& producer,
                     std::shared_ptr<NPULayerEventRecorder> other)
        : owner_(owner),
          lock_(owner.offload_mutex_),
          producer_(producer),
          other_(std::move(other)) {
      GroupedHostKVMappings checkpoints;
      for (const auto& block : request.target_mappings) {
        (block.before_forward ? checkpoints : output_)[block.group_id]
            .emplace_back(block);
      }
      if (!checkpoints.empty()) {
        // The old checkpoint may still be the live write slot of this chunk.
        // Fence the copy in both directions before any model kernel overwrites
        // it.
        const auto guard = owner_.offload_stream_.set_stream_guard();
        owner_.offload_stream_.wait_stream(producer_);
        owner_.copy_range(
            checkpoints, {0, owner_.layout().num_layers()}, false);
        const auto copied = owner_.offload_stream_.record_event();
        CHECK(copied && producer_.wait_event(copied))
            << "Could not fence the old Host checkpoint before Prefill";
      }
    }

    bool record_event(int64_t layer, int32_t device) override {
      if (other_ && !other_->record_event(layer, device)) {
        return false;
      }
      copy_through(layer + 1);
      return true;
    }

    void finish() override {
      // An executor that submits a fused group exposes that group's output
      // when it returns. Only the suffix without layer events remains here.
      copy_through(owner_.layout().num_layers());
      lock_.unlock();
    }

   private:
    void copy_through(int64_t end) {
      if (output_.empty() || end <= next_layer_) {
        return;
      }
      CHECK_LE(end, owner_.layout().num_layers());
      const auto guard = owner_.offload_stream_.set_stream_guard();
      owner_.offload_stream_.wait_stream(producer_);
      owner_.copy_range(output_, {next_layer_, end}, false);
      next_layer_ = end;
    }

    FabricHostKVTransfer& owner_;
    std::unique_lock<std::mutex> lock_;
    const Stream& producer_;
    std::shared_ptr<NPULayerEventRecorder> other_;
    GroupedHostKVMappings output_;
    int64_t next_layer_ = 0;
  };

  std::shared_ptr<FabricPrefillWriteback> start_prefill_writeback(
      const HostKVRequest& request,
      const Stream& producer,
      std::shared_ptr<NPULayerEventRecorder> other) override {
    CHECK(valid_request(request, /*is_load=*/false));
    return std::make_shared<PrefillWriteback>(
        *this, request, producer, std::move(other));
  }

  std::shared_ptr<StreamEvent> record_writeback_completion() override {
    std::lock_guard lock(offload_mutex_);
    auto event = offload_stream_.record_event();
    CHECK(event) << "Could not record Fabric D2H completion";
    return event;
  }

  bool offload_impl(const HostKVRequest& request) override {
    std::lock_guard lock(offload_mutex_);
    const auto guard = offload_stream_.set_stream_guard();
    offload_stream_.wait_stream(compute_stream_);
    const LayerRange all{0, layout().num_layers()};
    copy_range(group_mappings(request.target_mappings), all, /*load=*/false);
    copy_range(group_mappings(request.draft_mappings), all, /*load=*/false);
    CHECK_EQ(offload_stream_.synchronize(), 0)
        << "Fabric Host KV writeback failed.";
    return true;
  }

  const Stream& compute_stream_;
  Stream load_stream_;
  Stream offload_stream_;
  std::mutex load_mutex_;
  std::mutex offload_mutex_;
  uint32_t layers_per_event_;
  std::vector<LayerRange> ranges_;
  std::vector<std::vector<FabricTensorTransfer>> layers_;
  bool drained_ = false;
};

}  // namespace

FabricHostAllocator::FabricHostAllocator(int32_t device_index,
                                         ProcessGroup* world_group,
                                         int32_t workers_per_dp)
    : device_index_(device_index),
      world_group_(world_group),
      workers_per_dp_(workers_per_dp) {
  pybind11::gil_scoped_acquire gil;
  pybind11::module_::import("xllm_kernel.ops.kv_cache.fabric_block_copy")
      .attr("_load_binding")();
}

void FabricHostAllocator::set_shard_layout(
    const CacheTensorLayoutContext& context,
    int32_t split_rank,
    BlockType type,
    const std::vector<KVCache*>& layers) {
  split_rank_ = split_rank;
  tp_owners_.clear();
  for (const auto* layer : layers) {
    for (const auto& [role, tensor] : layer->get_block_type_tensors(type)) {
      if (tp_owners_.count(role)) continue;
      KVCacheTensor component{role, tensor};
      std::string error;
      CHECK(describe_cache_tensor(context, &component, &error))
          << KVCacheTensorRole(role).to_string() << ": " << error;
      // A packed component can contain several replica groups. Their intervals
      // all contain this TP rank, so their largest start owns the whole row.
      int32_t owner = 0;
      for (const auto& span : component.shard_descriptor->spans) {
        owner = std::max(owner, span.owner_tp_rank);
      }
      tp_owners_.emplace(role, owner);
    }
  }
}

std::pair<int64_t, bool> FabricHostAllocator::share_storage(int32_t tp_owner,
                                                            int64_t bytes) {
  const auto device = world_group_->device();
  const auto local =
      torch::tensor({int64_t{tp_owner}, int64_t{split_rank_}, bytes},
                    torch::kInt64)
          .to(device);
  const auto placement = world_group_->allgather_base_sync(local).cpu();
  const auto ranks = placement.accessor<int64_t, 2>();
  const int rank = world_group_->rank();
  const int world = world_group_->world_size();
  auto handles = torch::empty({world}, torch::kInt64);
  if (rank == 0) {
    std::map<std::pair<int64_t, int64_t>, int64_t> shards;
    auto ids = handles.accessor<int64_t, 1>();
    for (int i = 0; i < world; ++i) {
      CHECK_EQ(ranks[i][2], bytes)
          << "Inconsistent Fabric Host allocation size";
      auto [it, inserted] = shards.try_emplace({ranks[i][0], ranks[i][1]});
      if (inserted) {
        auto storage = make_fabric_object("FabricSharedHostStorage", bytes);
        it->second = storage.run_method("handle").toInt();
        storage_owners_.emplace_back(std::move(storage));
      }
      ids[i] = it->second;
    }
  }
  auto device_handles = handles.to(device);
  world_group_->broadcast(device_handles);
  handles = device_handles.cpu();
  const auto ids = handles.accessor<int64_t, 1>();
  const int dp_start = rank - rank % workers_per_dp_;
  bool write_owner = true;
  for (int i = dp_start; i < rank; ++i) {
    if (ids[i] == ids[rank]) {
      write_owner = false;
      break;
    }
  }
  return {ids[rank], write_owner};
}

void FabricHostAllocator::finish_registration() {
  if (is_shared()) {
    // Peers now own their mappings, including shards not used by rank zero.
    world_group_->barrier();
    storage_owners_.clear();
  }
}

torch::Tensor FabricHostAllocator::allocate(KVCacheTensorRole role,
                                            const std::vector<int64_t>& shape,
                                            torch::ScalarType dtype,
                                            const torch::Device& device) {
  CHECK(device.is_cpu());
  CHECK_GT(shape.size(), 2U);
  const size_t bytes = detail::get_tensor_nbytes(shape, dtype);
  CHECK_LE(bytes, static_cast<size_t>(std::numeric_limits<int64_t>::max()));
  CHECK_GT(bytes, 0U);
  int64_t blocks = shape[0] * shape[1];
  if (role == KVCacheTensorRole::CONV) {
    // The logical checkpoint drops speculative history rows. Use one Fabric
    // unit per history row so device and Host slots can have different strides.
    blocks *= shape[2];
  }
  const auto [shared_handle, write_owner] =
      is_shared()
          ? share_storage(tp_owners_.at(role), static_cast<int64_t>(bytes))
          : std::pair<int64_t, bool>{-1, true};
  auto pool = make_fabric_object("FabricHostPool",
                                 device_index_,
                                 static_cast<int64_t>(bytes) / blocks,
                                 blocks,
                                 /*numa_node=*/-1,
                                 kHugePageBytes,
                                 "hugetlb",
                                 shared_handle);
  if (is_shared()) {
    VLOG(1) << "Shared Fabric Host KV: rank=" << world_group_->rank()
            << ", component=" << role.to_string() << ", bytes=" << bytes
            << ", shmid=" << shared_handle << ", write_owner=" << write_owner;
  }
  auto tensor = pool.run_method("tensor").toTensor().view(dtype).view(shape);
  pools_.emplace(tensor.data_ptr(), Binding{std::move(pool), write_owner});
  return tensor;
}

const FabricHostAllocator::Binding& FabricHostAllocator::binding(
    const torch::Tensor& host) const {
  return pools_.at(host.data_ptr());
}

std::unique_ptr<HostKVTransfer> create_fabric_host_kv_transfer(
    HostKVLayout layout,
    const Device& device,
    const Stream& compute_stream,
    uint32_t layer_copy_batches,
    const FabricHostAllocator& allocator) {
  return std::make_unique<FabricHostKVTransfer>(
      std::move(layout), device, compute_stream, layer_copy_batches, allocator);
}

}  // namespace xllm
