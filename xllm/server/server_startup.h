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

#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include "core/common/options.h"
#include "core/framework/config/option_category.h"

namespace xllm {

struct ResolvedModel;

// Both executables own their serving logic. Keep process setup, the embedded
// interpreter and device teardown around the entire lifetime of the server.
int32_t server_main(int argc,
                    char** argv,
                    int32_t (&serve)(),
                    std::span<const OptionCategory> extra_options = {});

std::optional<Options> prepare_server_options(const ResolvedModel& model);

}  // namespace xllm
