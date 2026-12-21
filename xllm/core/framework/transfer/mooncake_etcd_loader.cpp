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
#include <libetcd_wrapper.h>

namespace {

void* load_etcd_symbol(const char* name) {
  // Keep Go and its background threads alive for the process lifetime.
  static void* const handle =
      dlopen("libetcd_wrapper.so", RTLD_NOW | RTLD_LOCAL);
  CHECK_NE(handle, nullptr) << "Cannot load libetcd_wrapper.so: " << dlerror();
  void* symbol = dlsym(handle, name);
  CHECK_NE(symbol, nullptr) << "Cannot resolve " << name << ": " << dlerror();
  return symbol;
}

}  // namespace

#include "mooncake_etcd_wrappers.inc"
