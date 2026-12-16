/* Copyright 2026 The xLLM Authors.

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

#include <dlfcn.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "aclnn_row_col_int8_quant.h"
#include "core/kernels/npu/xllm_ops/row_col_int8_quant/op_host/binding.h"

namespace xllm::kernel::npu::row_col_int8_quant {
namespace {

constexpr uint64_t kSyncWorkspace = 16ULL * 1024 * 1024;
std::atomic<int64_t> last_workspace_bytes{0};

using Library = std::unique_ptr<void, decltype(&dlclose)>;
using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

// Other custom operators can install a library with the same soname.
class Api final {
 public:
  explicit Api(const std::string& path)
      : library_(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose) {
    CHECK(library_) << "Cannot load " << path << ": " << dlerror();
    get_ = reinterpret_cast<decltype(get_)>(
        dlsym(library_.get(), "aclnnRowColInt8QuantGetWorkspaceSize"));
    execute_ = reinterpret_cast<decltype(execute_)>(
        dlsym(library_.get(), "aclnnRowColInt8Quant"));
    CHECK(get_ && execute_) << "Missing RowColInt8Quant symbols in " << path;
  }

  void launch(const aclTensor* x,
              const aclTensor* qr,
              const aclTensor* qc,
              const aclTensor* r,
              const aclTensor* c,
              void* workspace,
              uint64_t capacity,
              aclrtStream stream) const {
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus status = get_(x, qr, qc, r, c, &bytes, &executor);
    CHECK_EQ(status, 0) << "aclnnRowColInt8QuantGetWorkspaceSize failed";
    CHECK(executor) << "Missing ACLNN executor";
    CHECK_LE(bytes, capacity)
        << "RowColInt8Quant workspace exceeds the Ascend910_9382 budget";
    last_workspace_bytes.store(static_cast<int64_t>(bytes));
    const aclnnStatus launched =
        execute_(bytes ? workspace : nullptr, bytes, executor, stream);
    CHECK_EQ(launched, 0) << "aclnnRowColInt8Quant failed";
  }

 private:
  Library library_;
  decltype(&aclnnRowColInt8QuantGetWorkspaceSize) get_;
  decltype(&aclnnRowColInt8Quant) execute_;
};

// CANN can provide an optional per-thread pool for temporary host descriptors.
class HostMemoryScope final {
 public:
  HostMemoryScope() {
    static const Library library(dlopen("libopapi.so", RTLD_NOW | RTLD_LOCAL),
                                 dlclose);
    if (!library) {
      return;
    }
    static const auto init =
        reinterpret_cast<Init>(dlsym(library.get(), "InitHugeMemThreadLocal"));
    static const auto release =
        reinterpret_cast<Finish>(dlsym(library.get(), "ReleaseHugeMem"));
    static const auto uninit = reinterpret_cast<Finish>(
        dlsym(library.get(), "UnInitHugeMemThreadLocal"));
    if (init && release && uninit) {
      init(nullptr, /*use_huge_page=*/false);
      release_ = release;
      uninit_ = uninit;
    }
  }

  ~HostMemoryScope() {
    if (release_) {
      release_(nullptr, /*use_huge_page=*/false);
      uninit_(nullptr, /*use_huge_page=*/false);
    }
  }

  HostMemoryScope(const HostMemoryScope&) = delete;
  HostMemoryScope& operator=(const HostMemoryScope&) = delete;

 private:
  using Init = int (*)(void*, bool);
  using Finish = void (*)(void*, bool);
  Finish release_ = nullptr;
  Finish uninit_ = nullptr;
};

class TensorInfo final {
 public:
  TensorInfo(const torch::Tensor& tensor, aclDataType dtype)
      : sizes_(tensor.sizes().vec()),
        strides_(tensor.strides().vec()),
        dtype_(dtype),
        data_(tensor.data_ptr()) {}

  Descriptor describe() const {
    // data_ptr() already accounts for the storage offset of an ND slice.
    Descriptor descriptor(aclCreateTensor(sizes_.data(),
                                          sizes_.size(),
                                          dtype_,
                                          strides_.data(),
                                          /*offset=*/0,
                                          ACL_FORMAT_ND,
                                          sizes_.data(),
                                          sizes_.size(),
                                          data_),
                          aclDestroyTensor);
    CHECK(descriptor) << "aclCreateTensor failed";
    return descriptor;
  }

 private:
  std::vector<int64_t> sizes_;
  std::vector<int64_t> strides_;
  aclDataType dtype_;
  void* data_;
};

Outputs run_aclnn(const torch::Tensor& x, const std::string& path) {
  validate_input(x);
  c10_npu::NPUGuard guard(x.device());
  const auto stream = c10_npu::getCurrentNPUStream(x.device().index());
  const auto raw_stream = stream.stream(false);
  static const Api api(path);
  Outputs out = allocate_outputs(x);
  const auto& [qr, qc, r, c] = out;

  // Allocate on the caller thread. A queue worker allocating NPU storage can
  // block waiting for its own queue. New outputs and scratch follow stream
  // FIFO.
  const uint64_t tiles = ((x.size(0) + 63) / 64) * ((x.size(1) + 255) / 256);
  const uint64_t capacity = kSyncWorkspace + sizeof(float) * tiles * (64 + 256);
  torch::Tensor scratch = torch::empty({static_cast<int64_t>(capacity)},
                                       x.options().dtype(torch::kUInt8));
  c10_npu::NPUCachingAllocator::recordStream(x.storage().data_ptr(), stream);

  auto submit = [device = x.device(),
                 raw_stream,
                 capacity,
                 workspace = scratch.data_ptr(),
                 input = TensorInfo(x, ACL_FLOAT16),
                 row = TensorInfo(qr, ACL_INT8),
                 col = TensorInfo(qc, ACL_INT8),
                 row_max = TensorInfo(r, ACL_FLOAT),
                 col_max = TensorInfo(c, ACL_FLOAT)]() -> int {
    c10_npu::NPUGuard guard(device);
    HostMemoryScope memory_scope;
    api.launch(input.describe().get(),
               row.describe().get(),
               col.describe().get(),
               row_max.describe().get(),
               col_max.describe().get(),
               workspace,
               capacity,
               raw_stream);
    return 0;
  };
  at_npu::native::OpCommand::RunOpApiV2("AclnnRowColInt8Quant", submit);
  return out;
}

TORCH_LIBRARY_FRAGMENT(cann_community, m) {
  m.def(
      "row_col_int8_quant_aclnn(Tensor x, str library) -> (Tensor, Tensor, "
      "Tensor, Tensor)");
  m.def("row_col_int8_quant_workspace_bytes() -> int",
        []() -> int64_t { return last_workspace_bytes.load(); });
}

TORCH_LIBRARY_IMPL(cann_community, PrivateUse1, m) {
  m.impl("row_col_int8_quant_aclnn", TORCH_FN(run_aclnn));
}

}  // namespace
}  // namespace xllm::kernel::npu::row_col_int8_quant
