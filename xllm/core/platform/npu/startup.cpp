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

#include "core/platform/npu/startup.h"

#include <absl/strings/str_join.h>
#include <absl/strings/str_split.h>
#include <acl/acl.h>
#include <dlfcn.h>
#include <driver/ascend_hal.h>
#include <fcntl.h>
#include <glog/logging.h>
#include <pybind11/embed.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/xattr.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/config/distributed_config.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/model_config.h"
#include "core/platform/device_name_utils.h"
#include "core/platform/npu/native_host_path.h"
#include "core/platform/npu/vendor_paths.h"

namespace py = pybind11;

namespace xllm {
namespace {
std::vector<int32_t> device_local_cpus(
    int32_t device_index,
    const std::vector<int32_t>& allowed_cpus) {
  int32_t driver_id = 0;
  CHECK_EQ(aclrtGetLogicDevIdByUserDevId(device_index, &driver_id), ACL_SUCCESS)
      << "Cannot map visible NPU " << device_index << " to its driver ID";
  const auto get_device_info = reinterpret_cast<decltype(&halGetDeviceInfo)>(
      dlsym(RTLD_DEFAULT, "halGetDeviceInfo"));
  CHECK(get_device_info != nullptr) << "halGetDeviceInfo is unavailable";
  int64_t bdf = 0;
  CHECK_EQ(get_device_info(static_cast<uint32_t>(driver_id),
                           MODULE_TYPE_PCIE,
                           INFO_TYPE_ID,
                           &bdf),
           DRV_ERROR_NONE)
      << "Cannot query PCI address for NPU " << device_index;
  char pci_address[16];
  std::snprintf(pci_address,
                sizeof(pci_address),
                "0000:%02x:%02x.%x",
                static_cast<uint32_t>((bdf >> 8) & 0xff),
                static_cast<uint32_t>((bdf >> 3) & 0x1f),
                static_cast<uint32_t>(bdf & 7));
  std::ifstream input(std::string("/sys/bus/pci/devices/") + pci_address +
                      "/local_cpulist");
  std::string cpu_list;
  CHECK(static_cast<bool>(input >> cpu_list))
      << "Cannot read local CPU topology for NPU " << device_index
      << "; specify --cpu_affinity or --enable_cpu_affinity=false";
  std::vector<int32_t> cpus;
  cpus.reserve(allowed_cpus.size());
  const std::vector<std::string> ranges = absl::StrSplit(cpu_list, ',');
  for (const std::string& range : ranges) {
    int32_t first = 0;
    int32_t last = 0;
    const int32_t fields = std::sscanf(range.c_str(), "%d-%d", &first, &last);
    CHECK_GT(fields, 0) << "Invalid CPU topology: " << cpu_list;
    if (fields == 1) {
      last = first;
    }
    for (int32_t cpu = first; cpu <= last; ++cpu) {
      if (std::binary_search(allowed_cpus.begin(), allowed_cpus.end(), cpu)) {
        cpus.emplace_back(cpu);
      }
    }
  }
  CHECK(!cpus.empty())
      << "No device-local CPU is allowed for NPU " << device_index
      << "; specify --cpu_affinity or --enable_cpu_affinity=false";
  return cpus;
}

bool configure_bundled_npu_ops() {
  static const int32_t kStartupAnchor = 0;
  std::error_code error;
  const std::filesystem::path host = native_host_path(&kStartupAnchor, error);
  if (error) {
    LOG(ERROR) << "cannot locate the native host for bundled NPU ops: "
               << error.message();
    return false;
  }
  namespace fs = std::filesystem;
  const fs::path bundle = host.parent_path() / "opp/vendors/custom_xllm_math";
  const bool has_bundle = fs::exists(bundle);
  const bool is_python = ModelConfig::is_python_model_impl(
      ModelConfig::get_instance().model_impl());
  // Native and Python operators both need the package registered before ACL
  // initializes.
  const fs::path kernel_opp =
      host.parent_path().parent_path() / "xllm_kernel/ascendc_opp";
  if (!has_bundle && !fs::is_directory(kernel_opp)) {
    return true;
  }
  if (has_bundle &&
      (!fs::is_regular_file(bundle / "op_api/lib/libcust_opapi.so") ||
       !fs::is_directory(bundle / "op_impl") ||
       fs::is_empty(bundle / "op_impl") ||
       !fs::is_directory(bundle / "op_proto") ||
       fs::is_empty(bundle / "op_proto"))) {
    LOG(ERROR) << "incomplete bundled NPU ops under " << bundle
               << "; reinstall the xllm wheel";
    return false;
  }
  std::vector<std::string> existing;
  const char* custom = std::getenv("ASCEND_CUSTOM_OPP_PATH");
  if (custom != nullptr) {
    existing = absl::StrSplit(custom, ':', absl::SkipEmpty());
  }
  for (const char* name : {"xllm_kernel", "xllm_kernel_math"}) {
    const fs::path vendor = kernel_opp / name;
    if (fs::is_directory(vendor) &&
        std::find(existing.begin(), existing.end(), vendor.string()) ==
            existing.end()) {
      existing.push_back(vendor.string());
    }
  }
  const char* opp = std::getenv("ASCEND_OPP_PATH");
  const fs::path system_vendors =
      opp == nullptr || *opp == '\0' ? fs::path{} : fs::path(opp) / "vendors";
  const std::string paths = absl::StrJoin(
      has_bundle ? bundled_npu_vendor_paths(
                       bundle, system_vendors, existing, is_python)
                 : existing,
      ":");
  if (::setenv("ASCEND_CUSTOM_OPP_PATH", paths.c_str(), /*overwrite=*/1) != 0) {
    LOG(ERROR) << "cannot register bundled NPU ops: " << std::strerror(errno);
    return false;
  }
  return true;
}

// Initialize Python interpreter and torch_npu runtime early, before any NPU
// tensor allocation. torch_npu (post4+) calls PyGILState_Ensure inside
// empty_with_format(), so Python must be alive before the first NPU op.
// All NPU processes go through this path for consistency — the build system
// links against the pip-installed torch_npu .so directly.
// The caller owns the interpreter and holds the GIL during initialization.
void init_npu_python_runtime(int32_t device_index) {
  const aclError acl_ret = aclInit(nullptr);
  CHECK(acl_ret == ACL_SUCCESS || acl_ret == ACL_ERROR_INTERNAL_ERROR)
      << "aclInit failed with error " << acl_ret;

  // Bind the ACL context before torch_npu creates its default runtime state.
  // Without this, every rank can briefly allocate on logical device 0 before
  // the worker selects its own card, leaving stray per-rank processes there.
  const aclError set_device_ret = aclrtSetDevice(device_index);
  CHECK_EQ(set_device_ret, ACL_SUCCESS)
      << "aclrtSetDevice failed for device " << device_index << " with error "
      << set_device_ret;

  // We own ACL initialization, so torch_npu will skip aclFinalize. Register
  // before importing torch_npu: Python runs exit hooks in reverse order,
  // releasing its groups, streams and devices before we finalize CANN.
  py::module_::import("atexit").attr("register")(py::cpp_function(
      []() {
        const aclError status = aclFinalize();
        if (status != ACL_SUCCESS) {
          LOG(ERROR) << "aclFinalize failed with error " << status;
        }
      },
      py::call_guard<py::gil_scoped_release>()));

  py::exec(
      "import os, sys\n"
      "os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'\n"
      "import torch\n"
      "orig = torch._C._get_accelerator\n"
      "try:\n"
      "    torch._C._get_accelerator = lambda: torch.device('cpu')\n"
      "    import torch_npu\n"
      "finally:\n"
      "    torch._C._get_accelerator = orig\n"
      "import torch_npu.npu as _npu_mod\n"
      "try:\n"
      "    torch_npu._C._npu_init()\n"
      "except RuntimeError as e:\n"
      "    if 'already initialized' not in str(e).lower():\n"
      "        raise\n"
      "_npu_mod._initialized = True\n"
      "_npu_mod._original_pid = os.getpid()\n"
      "torch_npu._C._npu_setDevice(" +
      std::to_string(device_index) + ")\n");
}

std::string build_priority_line(const std::vector<std::string>& desired_order,
                                const std::vector<std::string>& existing) {
  std::vector<std::string> vendors = desired_order;
  for (const std::string& v : existing) {
    if (v.empty()) {
      continue;
    }
    if (std::find(vendors.begin(), vendors.end(), v) == vendors.end()) {
      vendors.push_back(v);
    }
  }
  return "load_priority=" + absl::StrJoin(vendors, ",");
}

// Preserve the access ACL strictly; other xattrs are best-effort.
bool copy_xattrs_to_fd(const std::filesystem::path& src, int dst_fd) {
  static constexpr const char* kAcl = "system.posix_acl_access";

  ssize_t acl_sz = ::getxattr(src.c_str(), kAcl, nullptr, 0);
  if (acl_sz < 0) {
    if (errno == ENODATA || errno == ENOENT || errno == ENOTSUP) {
      return true;
    }
    LOG(WARNING) << "getxattr ACL " << src << " failed ("
                 << std::strerror(errno) << "); config.ini left unchanged";
    return false;
  }
  if (acl_sz == 0) {
    return true;
  }
  std::vector<char> acl(static_cast<size_t>(acl_sz));
  ssize_t got = ::getxattr(src.c_str(), kAcl, acl.data(), acl.size());
  if (got <= 0) {
    LOG(WARNING) << "read ACL " << src << " failed (" << std::strerror(errno)
                 << "); config.ini left unchanged";
    return false;
  }
  if (::fsetxattr(dst_fd, kAcl, acl.data(), static_cast<size_t>(got), 0) != 0) {
    LOG(WARNING) << "fsetxattr ACL on temp failed (" << std::strerror(errno)
                 << "); config.ini left unchanged";
    return false;
  }

  ssize_t list_sz = ::listxattr(src.c_str(), nullptr, 0);
  if (list_sz <= 0) {
    return true;
  }
  std::vector<char> names(static_cast<size_t>(list_sz));
  ssize_t actual = ::listxattr(src.c_str(), names.data(), names.size());
  if (actual <= 0) {
    return true;
  }
  size_t off = 0;
  const size_t end = static_cast<size_t>(actual);
  while (off < end) {
    const char* name = names.data() + off;
    const size_t name_len = std::strlen(name);
    off += name_len + 1;
    if (std::strcmp(name, kAcl) == 0) {
      continue;
    }
    ssize_t val_sz = ::getxattr(src.c_str(), name, nullptr, 0);
    if (val_sz <= 0) {
      continue;
    }
    std::vector<char> val(static_cast<size_t>(val_sz));
    if (::getxattr(src.c_str(), name, val.data(), val.size()) <= 0) {
      continue;
    }
    ::fsetxattr(dst_fd, name, val.data(), val.size(), 0);
  }
  return true;
}

// Atomic replacement must preserve ownership, permissions and the access ACL.
bool publish_config_ini(const std::filesystem::path& target,
                        const std::string& content) {
  namespace fs = std::filesystem;
  const fs::path dir = target.parent_path();
  std::string tmpl = (dir / "config.ini.xllm.tmp.XXXXXX").string();
  const int fd = ::mkstemp(tmpl.data());
  if (fd < 0) {
    LOG(WARNING) << "mkstemp in " << dir << " failed (" << std::strerror(errno)
                 << "); config.ini left unchanged";
    return false;
  }
  const fs::path tmp = tmpl;
  class PublishGuard {
   public:
    int fd;
    fs::path path;
    bool dismissed = false;
    ~PublishGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
      if (!dismissed) {
        std::error_code ec;
        fs::remove(path, ec);
      }
    }
  } guard{fd, tmp, false};

  size_t off = 0;
  while (off < content.size()) {
    const ssize_t n = ::write(fd, content.data() + off, content.size() - off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      LOG(WARNING) << "write " << tmp << " failed (" << std::strerror(errno)
                   << "); config.ini left unchanged";
      return false;
    }
    off += static_cast<size_t>(n);
  }
  if (::fsync(fd) != 0) {
    LOG(WARNING) << "fsync " << tmp << " failed (" << std::strerror(errno)
                 << "); config.ini left unchanged";
    return false;
  }
  struct stat st;
  mode_t mode = 0644;
  uid_t uid = static_cast<uid_t>(-1);
  gid_t gid = static_cast<gid_t>(-1);
  if (::stat(target.c_str(), &st) == 0) {
    mode = st.st_mode & 0777;
    uid = st.st_uid;
    gid = st.st_gid;
  } else if (errno != ENOENT) {
    LOG(WARNING) << "stat " << target << " failed (" << std::strerror(errno)
                 << "); config.ini left unchanged";
    return false;
  }
  if (::fchmod(fd, mode) != 0) {
    LOG(WARNING) << "fchmod " << tmp << " failed (" << std::strerror(errno)
                 << "); config.ini left unchanged";
    return false;
  }
  if ((uid != static_cast<uid_t>(-1) || gid != static_cast<gid_t>(-1)) &&
      ::fchown(fd, uid, gid) != 0) {
    LOG(WARNING) << "fchown " << tmp << " failed (" << std::strerror(errno)
                 << "); cannot preserve ownership, config.ini left unchanged";
    return false;
  }

  if (!copy_xattrs_to_fd(target, fd)) {
    return false;
  }
  const int close_ret = ::close(fd);
  guard.fd = -1;
  if (close_ret != 0) {
    LOG(WARNING) << "close " << tmp << " failed (" << std::strerror(errno)
                 << "); config.ini left unchanged";
    return false;
  }
  std::error_code rename_ec;
  fs::rename(tmp, target, rename_ec);
  if (rename_ec) {
    LOG(WARNING) << "rename " << tmp << " -> " << target << " failed ("
                 << rename_ec.message() << "); config.ini left unchanged";
    return false;
  }
  guard.dismissed = true;
  return true;
}

struct VendorConfigRead {
  std::vector<std::string> lines;
  int32_t priority_index = -1;
  std::vector<std::string> existing_vendors;
  bool bad = false;
  bool exists_unreadable = false;
};

bool priority_matches(const VendorConfigRead& config,
                      const std::string& desired_line) {
  // Cosmetic differences must not force a potentially failing rewrite.
  return config.priority_index >= 0 &&
         build_priority_line({}, config.existing_vendors) == desired_line;
}

VendorConfigRead read_vendor_config(const std::filesystem::path& target) {
  VendorConfigRead r;
  const std::string prefix = "load_priority=";
  std::ifstream ifs(target);
  if (!ifs) {
    std::error_code ec;
    if (std::filesystem::exists(target, ec)) {
      r.exists_unreadable = true;
    }
    return r;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind(prefix, 0) == 0) {
      r.priority_index = static_cast<int32_t>(r.lines.size());
      r.existing_vendors = std::vector<std::string>(
          absl::StrSplit(line.substr(prefix.size()), ','));
    }
    r.lines.push_back(line);
  }
  if (ifs.bad()) {
    r.bad = true;
  }
  return r;
}

bool ensure_priority_published(const std::filesystem::path& target,
                               const std::vector<std::string>& desired_order,
                               const VendorConfigRead& r,
                               bool& wrote) {
  wrote = false;
  const std::string new_priority =
      build_priority_line(desired_order, r.existing_vendors);

  if (priority_matches(r, new_priority)) {
    return true;
  }
  std::string content;
  for (size_t i = 0; i < r.lines.size(); ++i) {
    content +=
        i == static_cast<size_t>(r.priority_index) ? new_priority : r.lines[i];
    content += '\n';
  }
  if (r.priority_index < 0) {
    content += new_priority;
    content += '\n';
  }
  if (publish_config_ini(target, content)) {
    wrote = true;
    return true;
  }
  return false;
}

// Hold a shared lock through aclInit to prevent vendor changes during its read.
// Writers publish under an exclusive lock, then recheck after reacquiring
// shared.
class VendorConfigLock {
 public:
  VendorConfigLock() {
    const char* disable = std::getenv("XLLM_DISABLE_VENDOR_CONFIG_INI_WRITE");
    if (disable != nullptr && std::string(disable) == "1") {
      return;
    }
    const char* opp_path_env = std::getenv("ASCEND_OPP_PATH");
    if (opp_path_env == nullptr || std::string(opp_path_env).empty()) {
      LOG(WARNING) << "ASCEND_OPP_PATH is not set; skip vendor config lock";
      return;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path config_file =
        fs::canonical(fs::path(opp_path_env) / "vendors" / "config.ini", ec);
    target_ =
        ec ? fs::path(opp_path_env) / "vendors" / "config.ini" : config_file;
    compute_desired();
    if (desired_order_.empty()) {
      LOG(WARNING) << "no target vendor for " << backend_label_
                   << " backend is installed under " << target_.parent_path()
                   << "; vendor config hook is a no-op (proceeding with the "
                      "existing config, no lock, no write)";
      return;
    }
    const fs::path lockfile = target_.parent_path() / ".xllm_vendor.flock";

    fd_ = ::open(lockfile.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (fd_ >= 0) {
      ::fchmod(fd_, 0666);
    } else if (errno == EACCES) {
      // flock also permits a read-only fd for a lockfile owned by another UID.
      fd_ = ::open(lockfile.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd_ < 0) {
      LOG(WARNING) << "open lockfile " << lockfile << " failed ("
                   << std::strerror(errno)
                   << "); vendor lock unavailable, skip write (leave "
                      "config.ini as-is)";
      return;
    }

    acquire_with_retry();
  }
  ~VendorConfigLock() {
    if (fd_ >= 0) {
      ::flock(fd_, LOCK_UN);
      ::close(fd_);
      fd_ = -1;
    }
  }
  VendorConfigLock(const VendorConfigLock&) = delete;
  VendorConfigLock& operator=(const VendorConfigLock&) = delete;

  bool unsettled() const { return state_ == State::kUnsettled; }

 private:
  enum class State : int8_t { kIdle, kSettled, kUnsettled };
  State state_ = State::kIdle;
  int fd_ = -1;
  std::filesystem::path target_;
  std::vector<std::string> desired_order_;
  std::string backend_label_;

  static std::vector<std::string> desired_order_for(bool is_python) {
    return is_python ? std::vector<std::string>{"glm_next_transformer",
                                                "custom_transformer",
                                                "custom_xllm_math"}
                     : std::vector<std::string>{"custom_xllm_math",
                                                "custom_transformer",
                                                "glm_next_transformer"};
  }

  void compute_desired() {
    const bool is_python = ModelConfig::is_python_model_impl(
        ModelConfig::get_instance().model_impl());
    desired_order_ = desired_order_for(is_python);
    backend_label_ = is_python ? "python" : "native";

    // Missing vendor libraries stop CANN's search, hiding later usable vendors.
    namespace fs = std::filesystem;
    const fs::path vendors_dir = target_.parent_path();
    std::error_code ec;
    std::vector<std::string> installed;
    installed.reserve(desired_order_.size());
    for (const std::string& v : desired_order_) {
      const fs::path so =
          vendors_dir / v / "op_api" / "lib" / "libcust_opapi.so";
      if (fs::exists(so, ec)) {
        installed.push_back(v);
      } else {
        LOG(WARNING) << "vendor " << v << " has no libcust_opapi.so under "
                     << vendors_dir << "; dropping from " << backend_label_
                     << " load_priority to avoid breaking the vendor search";
      }
    }
    desired_order_ = std::move(installed);
  }

  enum class PublishResult : int8_t {
    kPublished,
    kMatched,

    kPublishFailedUnreadable,  // Leave an unknown order unchanged.

    kPublishFailedStale,  // Refuse aclInit on a known conflicting order.
  };

  enum class CheckResult : int8_t {
    kCheckSettled,
    kCheckMismatch,
    kCheckAbort,
  };

  // Caller holds LOCK_EX.
  PublishResult publish_under_exclusive() {
    VendorConfigRead w = read_vendor_config(target_);
    if (w.bad || w.exists_unreadable) {
      return PublishResult::kPublishFailedUnreadable;
    }
    bool wrote = false;
    if (!ensure_priority_published(target_, desired_order_, w, wrote)) {
      return PublishResult::kPublishFailedStale;
    }
    if (wrote) {
      LOG(INFO) << "wrote " << target_ << " "
                << build_priority_line(desired_order_, w.existing_vendors)
                << " for " << backend_label_ << " backend";
      return PublishResult::kPublished;
    }
    return PublishResult::kMatched;
  }

  CheckResult check_match_under_shared() {
    if (::flock(fd_, LOCK_SH) != 0) {
      LOG(WARNING) << "flock LOCK_SH failed (" << std::strerror(errno) << ")";
      return CheckResult::kCheckAbort;
    }
    VendorConfigRead r = read_vendor_config(target_);
    if (r.bad) {
      LOG(WARNING) << "read " << target_ << " failed mid-stream";
      ::flock(fd_, LOCK_UN);
      return CheckResult::kCheckAbort;
    }
    if (r.exists_unreadable) {
      LOG(WARNING) << target_ << " exists but cannot be read; skip lock";
      ::flock(fd_, LOCK_UN);
      return CheckResult::kCheckAbort;
    }

    const std::string want =
        build_priority_line(desired_order_, r.existing_vendors);
    if (priority_matches(r, want)) {
      LOG(INFO) << "vendors/config.ini load_priority matches (" << want
                << "); holding shared lock through aclInit for "
                << backend_label_ << " backend";
      state_ = State::kSettled;
      return CheckResult::kCheckSettled;
    }
    ::flock(fd_, LOCK_UN);
    return CheckResult::kCheckMismatch;
  }

  // Probe first so same-backend readers can initialize concurrently.
  void acquire_with_retry() {
    for (int32_t round = 0; round < 4; ++round) {
      PublishResult pr = PublishResult::kMatched;
      bool did_publish = false;
      for (int32_t probe = 0; probe < 200; ++probe) {
        const CheckResult c = check_match_under_shared();
        if (c == CheckResult::kCheckSettled) {
          return;
        }
        if (c == CheckResult::kCheckAbort) {
          return;
        }

        if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
          pr = publish_under_exclusive();
          ::flock(fd_, LOCK_UN);
          did_publish = true;
          break;
        }
        if (errno != EWOULDBLOCK && errno != EAGAIN) {
          LOG(WARNING) << "flock LOCK_EX|NB failed (" << std::strerror(errno)
                       << ")";
          return;
        }

        ::usleep(1000);
      }

      if (!did_publish) {
        if (::flock(fd_, LOCK_EX) != 0) {
          LOG(WARNING) << "flock LOCK_EX failed (" << std::strerror(errno)
                       << ")";
          return;
        }
        pr = publish_under_exclusive();
        ::flock(fd_, LOCK_UN);
      }

      if (pr == PublishResult::kPublishFailedUnreadable) {
        LOG(WARNING) << "vendor config unreadable; config.ini left as-is, "
                     << "proceeding without a lock";
        return;
      }
      if (pr == PublishResult::kPublishFailedStale) {
        LOG(ERROR) << "config.ini is at a different-backend order and we "
                      "cannot rewrite it (permission/IO); refusing to aclInit "
                      "on a wrong order";
        state_ = State::kUnsettled;
        return;
      }

      // Another writer may win the exclusive-to-shared transition.
      const CheckResult c = check_match_under_shared();
      if (c == CheckResult::kCheckSettled) {
        return;
      }
      if (c == CheckResult::kCheckAbort) {
        return;
      }
    }

    LOG(ERROR) << "could not settle vendor config order to " << backend_label_
               << " backend under cross-backend contention; refusing to "
                  "aclInit on a different-backend order";
    state_ = State::kUnsettled;
  }
};
}  // namespace

std::vector<int32_t> default_npu_cpu_affinity(int32_t node_rank,
                                              int32_t nnodes) {
  CHECK_GE(node_rank, 0);
  CHECK_LT(node_rank, nnodes);
  uint32_t visible_devices = 0;
  CHECK_EQ(aclrtGetDeviceCount(&visible_devices), ACL_SUCCESS);
  CHECK_GT(visible_devices, 0);
  const int32_t device_count = static_cast<int32_t>(visible_devices);
  const int32_t local_rank = node_rank % device_count;
  const int32_t local_ranks =
      std::min(device_count, nnodes - (node_rank - local_rank));
  cpu_set_t allowed;
  CHECK_EQ(sched_getaffinity(0, sizeof(allowed), &allowed), 0);
  std::vector<int32_t> allowed_cpus;
  allowed_cpus.reserve(CPU_COUNT(&allowed));
  for (int32_t cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &allowed)) {
      allowed_cpus.emplace_back(cpu);
    }
  }
  const auto cpus = device_local_cpus(local_rank, allowed_cpus);
  int32_t peers = 0;
  int32_t peer_index = 0;
  for (int32_t device = 0; device < local_ranks; ++device) {
    if (device_local_cpus(device, allowed_cpus) != cpus) {
      continue;
    }
    ++peers;
    if (device < local_rank) {
      ++peer_index;
    }
  }
  CHECK_GE(cpus.size(), static_cast<size_t>(peers))
      << "Not enough device-local CPUs; specify --cpu_affinity";
  // Partition a shared locality among this machine's participating ranks.
  const size_t first = cpus.size() * peer_index / peers;
  const size_t last = cpus.size() * (peer_index + 1) / peers;
  return {cpus.begin() + first, cpus.begin() + last};
}

bool initialize_npu_startup(std::optional<int32_t> device_index) {
  CHECK_GE(device_index.value_or(0), 0);
  const auto& model_config = ModelConfig::get_instance();
  const auto& dit_config = DiTConfig::get_instance();
  const bool rainfusion = dit_config.dit_sparse_attention_enabled() &&
                          dit_config.dit_sparse_attention_sparsity() > 0.0;
  if (model_config.backend() == "dit" &&
      ModelConfig::is_python_model_impl(model_config.model_impl()) &&
      (dit_config.dit_laser_attention_enabled() || rainfusion)) {
    try {
      // RainFusion requires the same MindIE-SD paths even with Ascend-C Laser.
      const char* configure_ops = rainfusion ? "configure_dit_rainfusion_ops"
                                             : "configure_dit_laser_ops";
      py::module_::import(/*name=*/"xllm.python").attr(configure_ops)();
    } catch (const py::error_already_set& error) {
      LOG(ERROR) << error.what();
      return false;
    }
  }
  if (!configure_bundled_npu_ops()) {
    return false;
  }
  VendorConfigLock vendor_lock;
  if (vendor_lock.unsettled()) {
    LOG(ERROR) << "refusing to start: vendor config rewrite failed or "
                  "backends are contending; see earlier errors. Check write "
                  "permissions or avoid concurrent launches of different "
                  "backends. Set XLLM_DISABLE_VENDOR_CONFIG_INI_WRITE=1 to "
                  "skip automatic vendor configuration";
    return false;
  }
  if (!device_index.has_value()) {
    // Match the serving worker's logical device before creating any context.
    const auto& distributed_config = DistributedConfig::get_instance();
    const int32_t visible_device_count =
        DeviceNameUtils::parse_devices("auto").size();
    device_index =
        DeviceNameUtils::get_device_idx(distributed_config.node_rank(),
                                        distributed_config.nnodes(),
                                        visible_device_count);
  }
  init_npu_python_runtime(*device_index);
  return true;
}

}  // namespace xllm
