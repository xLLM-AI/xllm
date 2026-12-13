/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/jd-opensource/xllm/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#pragma once

#include <acl/acl.h>
#include <glog/logging.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "csrc/npu/triton_adapter/args_builder.h"
#include "csrc/npu/triton_adapter/kernel_registry.h"

namespace xllm::kernel::npu {

inline bool is_ascend950_soc() {
  static const bool is_ascend950 = []() {
    const char* soc_name = aclrtGetSocName();
    return soc_name != nullptr &&
           std::string(soc_name).find("Ascend950") != std::string::npos;
  }();
  return is_ascend950;
}

inline bool is_auto_map_parallel_blocks_enabled() {
  const char* value = std::getenv("TRITON_ALL_BLOCKS_PARALLEL");
  return value == nullptr || std::string(value) == "true" ||
         std::string(value) == "1";
}

inline uint32_t get_physical_block_limit(const std::string& mix_mode) {
  static const uint32_t ai_core_count = []() {
    uint32_t count = 0;
    if (rtGetAiCoreCount(&count) != RT_ERROR_NONE) {
      return 0U;
    }
    return count;
  }();
  if (ai_core_count == 0) {
    return 0U;
  }
  return mix_mode == "aiv" ? ai_core_count * 2U : ai_core_count;
}

class OperationBase {
 public:
  explicit OperationBase(std::string kernel_name)
      : kernel_name_(std::move(kernel_name)) {}

  virtual ~OperationBase() = default;

  template <class BuildArgsFn>
  rtError_t execute(rtStream_t stream,
                    int32_t gridX,
                    int32_t gridY,
                    int32_t gridZ,
                    BuildArgsFn&& build_args) {
    aclmdlRICaptureStatus capture_status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model_ri = nullptr;
    (void)aclmdlRICaptureGetInfo(stream, &capture_status, &model_ri);
    if (!KernelRegistry::get_instance().register_kernel(kernel_name_)) {
      return static_cast<rtError_t>(-1);
    }

    const uint32_t block_num = static_cast<uint32_t>(gridX) *
                               static_cast<uint32_t>(gridY) *
                               static_cast<uint32_t>(gridZ);

    void* ffts_addr = nullptr;
    uint32_t ffts_len = 0;
    // Ascend950 Triton binaries omit the legacy hardware-sync argument.
    bool has_hardware_sync_arg = !is_ascend950_soc();
    rtError_t rt_ret = RT_ERROR_NONE;
    if (has_hardware_sync_arg) {
      rt_ret =
          rtGetC2cCtrlAddr(reinterpret_cast<uint64_t*>(&ffts_addr), &ffts_len);
      if (rt_ret != RT_ERROR_NONE) {
        const auto acl_sync_ret = aclrtGetHardwareSyncAddr(&ffts_addr);
        if (acl_sync_ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
          static std::once_flag warning_once;
          std::call_once(warning_once, [rt_ret]() {
            LOG(WARNING) << "Hardware sync address is unavailable; continuing "
                         << "without it (rtGetC2cCtrlAddr returned " << rt_ret
                         << ")";
          });
          ffts_addr = nullptr;
          has_hardware_sync_arg = false;
        } else if (acl_sync_ret != ACL_ERROR_NONE) {
          LOG(ERROR) << "Failed to get hardware sync address: rt=" << rt_ret
                     << ", acl=" << acl_sync_ret;
          return static_cast<rtError_t>(acl_sync_ret);
        }
      }
    }

    void* workspace = nullptr;
    void* lock = nullptr;
    const auto acl_ret = setup_workspace(block_num, &workspace, &lock);
    if (acl_ret != ACL_ERROR_NONE) {
      return static_cast<rtError_t>(acl_ret);
    }

    ArgsBuilder ab;
    if (has_hardware_sync_arg) {
      ab.add_aligned<void*>(ffts_addr, 8);
    }
    ab.add_aligned<void*>(lock, 8);
    ab.add_aligned<void*>(workspace, 8);
    build_args(ab);
    ab.add_aligned<int32_t>(gridX, 4);
    ab.add_aligned<int32_t>(gridY, 4);
    ab.add_aligned<int32_t>(gridZ, 4);

    KernelStubHandle stub =
        KernelRegistry::get_instance().get_kernel_stub(kernel_name_);
    if (stub == nullptr) {
      LOG(ERROR) << "Kernel stub is null for '" << kernel_name_ << "'";
      return static_cast<rtError_t>(-1);
    }

    // triton-ascend compiles non-blacklisted kernels with auto blockify when
    // TRITON_ALL_BLOCKS_PARALLEL is enabled (default on since 3.2.2): logical
    // blocks are packed into physical blocks and iterated inside the kernel.
    // Mirror the upstream triton-ascend launcher contract by clamping the
    // launch block count to the physical core limit (doubled for vector
    // kernels), while the trailing gridX/gridY/gridZ args keep the full grid
    // size for the in-kernel logical block iteration.
    uint32_t launch_block_num = block_num;
    std::string mix_mode;
    if (is_auto_map_parallel_blocks_enabled() &&
        KernelRegistry::get_instance().get_kernel_mix_mode(kernel_name_,
                                                           mix_mode) &&
        !KernelRegistry::get_instance().is_auto_blockify_blacklisted(
            kernel_name_)) {
      const uint32_t block_limit = get_physical_block_limit(mix_mode);
      if (block_limit > 0 && launch_block_num > block_limit) {
        LOG_EVERY_N(WARNING, 100)
            << "Clamping launch blocks for '" << kernel_name_ << "' from "
            << launch_block_num << " to physical core limit " << block_limit;
        launch_block_num = block_limit;
      }
    }

    rt_ret = rtKernelLaunch(stub,
                            launch_block_num,
                            const_cast<void*>(ab.data()),
                            static_cast<uint32_t>(ab.size()),
                            nullptr,
                            stream);
    return rt_ret;
  }

 protected:
  const std::string& kernel_name() const { return kernel_name_; }

  aclError setup_workspace(uint32_t block_num, void** workspace, void** lock) {
    *workspace = nullptr;
    *lock = nullptr;

    int64_t workspace_size = -1;
    int64_t lock_init_value = 0;
    int64_t lock_num = -1;

    auto& reg = KernelRegistry::get_instance();
    reg.get_kernel_workspace_config(
        kernel_name_, workspace_size, lock_init_value, lock_num);

    at::TensorOptions options =
        at::TensorOptions(torch_npu::utils::get_npu_device_type());
    if (workspace_size > 0) {
      workspace_size *= static_cast<int64_t>(block_num);
      *workspace = const_cast<void*>(
          at::empty({workspace_size}, options.dtype(at::kByte))
              .storage()
              .data());
    }

    if (lock_num > 0) {
      const uint64_t bytes = static_cast<uint64_t>(lock_num) * sizeof(int64_t);
      *lock = const_cast<void*>(
          at::empty({bytes}, options.dtype(at::kByte)).storage().data());

      std::vector<int64_t> init(static_cast<size_t>(lock_num), lock_init_value);
      auto ret = aclrtMemcpy(
          *lock, bytes, init.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
      if (ret != ACL_ERROR_NONE) {
        LOG(ERROR) << "aclrtMemcpy lock init failed for '" << kernel_name_
                   << "': " << ret;
        return ret;
      }
    }

    return ACL_ERROR_NONE;
  }

  void cleanup_workspace(void* workspace, void* lock) {
    if (workspace) {
      aclrtFree(workspace);
    }
    if (lock) {
      aclrtFree(lock);
    }
  }

  struct PendingRelease {
    void* workspace = nullptr;
    void* lock = nullptr;
    aclrtEvent event = nullptr;
  };

  void cleanup_completed_releases() {
    std::lock_guard<std::mutex> guard(pending_mu_);
    auto it = pending_releases_.begin();
    while (it != pending_releases_.end()) {
      if (it->event == nullptr) {
        // Already freed or fallback path
        it = pending_releases_.erase(it);
        continue;
      }

      aclrtEventStatus status = ACL_EVENT_STATUS_NOT_READY;
      auto ret = aclrtQueryEvent(it->event, &status);
      if (ret != ACL_ERROR_NONE) {
        LOG(WARNING) << "aclrtQueryEvent failed for '" << kernel_name_
                     << "': " << ret;
        ++it;
        continue;
      }

      if (status == ACL_EVENT_STATUS_COMPLETE) {
        if (it->workspace) {
          aclrtFree(it->workspace);
        }
        if (it->lock) {
          aclrtFree(it->lock);
        }
        aclrtDestroyEvent(it->event);
        it = pending_releases_.erase(it);
      } else {
        ++it;
      }
    }
  }

 private:
  std::string kernel_name_;
  std::mutex pending_mu_;
  std::vector<PendingRelease> pending_releases_;
};

}  // namespace xllm::kernel::npu
