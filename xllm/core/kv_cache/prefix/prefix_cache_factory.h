#pragma once
#include <cstdint>
#include <memory>

#include "core/common/types.h"
#include "core/kv_cache/prefix/prefix_cache.h"

namespace xllm {

std::unique_ptr<PrefixCache> create_prefix_cache(uint32_t block_size,
                                                 size_t num_lookahead_tokens,
                                                 BlockType block_type);

}  // namespace xllm
