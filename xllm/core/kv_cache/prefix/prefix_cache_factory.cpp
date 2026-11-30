#include "core/kv_cache/prefix/prefix_cache_factory.h"

#include "core/kv_cache/prefix/linear_state_prefix_cache.h"

namespace xllm {

std::unique_ptr<PrefixCache> create_prefix_cache(uint32_t block_size,
                                                 size_t num_lookahead_tokens,
                                                 BlockType block_type) {
  if (block_type == BlockType::LINEAR || block_type == BlockType::SWA) {
    return std::make_unique<LinearStatePrefixCache>(block_size,
                                                    num_lookahead_tokens);
  }
  return std::make_unique<PrefixCache>(block_size, num_lookahead_tokens);
}

}  // namespace xllm
