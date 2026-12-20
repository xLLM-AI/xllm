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

#include <optional>

#include "core/kv_cache/layout/model_cache_layout.h"

namespace xllm {

class KVCacheShape;
struct ParallelArgs;

namespace runtime {
class Options;
}

ModelCacheLayout create_worker_cache_layout(const ModelArgs& model_args,
                                            const runtime::Options& options,
                                            const ParallelArgs& parallel_args,
                                            const KVCacheShape& cache_shape,
                                            torch::ScalarType dtype);

// Check the requested storage format against the worker before binding it.
std::optional<ModelCacheLayout> try_create_worker_cache_layout(
    const ModelArgs& model_args,
    const runtime::Options& options,
    const ParallelArgs& parallel_args,
    const KVCacheShape& cache_shape,
    torch::ScalarType dtype);

}  // namespace xllm
