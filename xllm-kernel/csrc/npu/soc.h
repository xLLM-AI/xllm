// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
#pragma once

#include <acl/acl.h>

#include <string_view>

namespace xllm::kernel::npu {

inline bool is_ascend950_soc() {
  const char* soc_name = aclrtGetSocName();
  return soc_name != nullptr &&
         std::string_view(soc_name).find("Ascend950") != std::string_view::npos;
}

}  // namespace xllm::kernel::npu
