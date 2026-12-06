/* Copyright 2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/batch/batch_state.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <numeric>
#include <utility>

#include "core/framework/batch/forward_input_builder.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/model/model_args.h"
#include "core/kv_cache/block/block_manager.h"

namespace xllm {

void BatchState::add(Sequence* sequence, uint32_t allowed_max_token) {
  CHECK(sequence != nullptr);
  CHECK(!sequence->finished());
  CHECK_GT(allowed_max_token, 0);

  set_batch_id();
  sequence_plan_.add(sequence, allowed_max_token);
  retain_host_restore_blocks(*sequence);

  if (sequence->has_input_embedding()) {
    input_embeddings_vec_.emplace_back(sequence->get_input_embedding());
  }

  update_forward_type(sequence);
}

void BatchState::retain_host_restore_blocks(Sequence& sequence) {
  // Building a batch borrows the restore. Until dispatch, an abandoned
  // batch must leave the sequence able to join another forward.
  auto retained = sequence.host_restore_blocks();
  if (retained != nullptr) {
    pending_cache_leases_.reserve(pending_cache_leases_.size() + 1);
    pending_cache_leases_.emplace_back(std::move(retained));
  }
}

void BatchState::update_forward_type(Sequence* sequence) {
  if (batch_forward_type_.value() == BatchForwardType::MIXED) {
    return;
  }
  const SequenceStage stage = sequence->stage();
  switch (batch_forward_type_.value()) {
    case BatchForwardType::PREFILL:
      if (stage == SequenceStage::CHUNKED_PREFILL) {
        batch_forward_type_ = BatchForwardType::CHUNKED_PREFILL;
      } else if (stage == SequenceStage::DECODE) {
        batch_forward_type_ = BatchForwardType::MIXED;
      }
      break;
    case BatchForwardType::CHUNKED_PREFILL:
      if (stage == SequenceStage::DECODE) {
        batch_forward_type_ = BatchForwardType::MIXED;
      }
      break;
    case BatchForwardType::DECODE:
      if (stage != SequenceStage::DECODE) {
        batch_forward_type_ = BatchForwardType::MIXED;
      }
      break;
    case BatchForwardType::MIXED:
      break;
    case BatchForwardType::EMPTY:
      batch_forward_type_ = BatchForwardType(static_cast<int32_t>(stage));
      break;
  }
}

void BatchState::reserve(size_t sequence_count, size_t input_embedding_count) {
  sequence_plan_.reserve(sequence_count);
  pending_cache_leases_.reserve(sequence_count);
  input_embeddings_vec_.reserve(input_embedding_count);
}

void BatchState::submit_forward() {
  if (kv_transfers_) {
    kv_transfers_->submit();
  }
  if (forward_cache_lease_) {
    forward_cache_lease_->submit_forward();
  }
  for (const auto& lease : pending_cache_leases_) {
    lease->submit_forward();
  }
}

void BatchState::complete_forward() {
  if (kv_transfers_) {
    kv_transfers_->complete();
  }
  if (forward_cache_lease_) {
    forward_cache_lease_->complete_forward();
  }
  for (const auto& lease : pending_cache_leases_) {
    lease->complete_forward();
  }
  forward_cache_lease_.reset();
  pending_cache_leases_.clear();
  prefix_producer_.reset();
}

BatchInputData BatchState::prepare_batch_input() {
  if (prefix_producer_) {
    for (Sequence* sequence : sequence_plan_.sequences()) {
      sequence->kv_state().set_prefix_producer(prefix_producer_);
      sequence->kv_state().set_prefix_consumer(nullptr);
    }
  }
  if (forward_cache_lease_ == nullptr) {
    const auto needs_execution_lease = [](Slice<Block> blocks) {
      const auto block = std::find_if(
          blocks.begin(), blocks.end(), [](const Block& candidate) {
            return candidate.is_valid();
          });
      return block != blocks.end() && block->manager() != nullptr &&
             block->manager()->options().enable_vmm_kvcache();
    };
    std::vector<Block> retained_blocks;
    size_t block_count = 0;
    for (auto* sequence : sequence_plan_.sequences()) {
      const auto blocks = sequence->kv_state().blocks(BlockType::KV);
      if (!sequence->kv_state().pd_transfer() &&
          needs_execution_lease(blocks)) {
        block_count += blocks.size();
      }
    }
    retained_blocks.reserve(block_count);
    for (auto* sequence : sequence_plan_.sequences()) {
      const auto blocks = sequence->kv_state().blocks(BlockType::KV);
      if (sequence->kv_state().pd_transfer() ||
          !needs_execution_lease(blocks)) {
        continue;
      }
      // Static aliases affect recurrent copy-on-write and Host offload
      // eligibility. Only mapped KV needs an extra forward alias.
      retained_blocks.insert(
          retained_blocks.end(), blocks.begin(), blocks.end());
    }
    if (!retained_blocks.empty() || !pending_cache_leases_.empty()) {
      forward_cache_lease_ = std::make_shared<KVCacheBlockLease>(
          std::move(retained_blocks), std::move(pending_cache_leases_));
    }
  }
  return {sequence_plan_.sequences(),
          sequence_plan_.budgets(),
          input_embeddings_vec_,
          mm_data_vec_,
          batch_id_,
          batch_forward_type_};
}

template <typename Input>
Input BatchState::build_forward_input(const BatchInputData& data,
                                      const ModelArgs& args,
                                      ThreadPool* thread_pool,
                                      ForwardInputOptions options,
                                      SharedKVMappingTracker* mapping_tracker) {
  ForwardInputBuilder builder(
      data, &args, options, thread_pool, mapping_tracker);
  auto input = builder.build_forward_input<Input>();

  if (input.runtime.cache_lease) {
    std::vector<std::shared_ptr<KVCacheBlockLease>> leases;
    leases.reserve(2);
    leases.emplace_back(std::move(input.runtime.cache_lease));
    if (forward_cache_lease_) {
      leases.emplace_back(std::move(forward_cache_lease_));
    }
    forward_cache_lease_ = std::make_shared<KVCacheBlockLease>(
        std::vector<Block>{}, std::move(leases));
  }
  if (kv_transfers_) {
    input.input_params.meta.requires_host_restore =
        kv_transfers_->take_host_restore();
    input.input_params.meta.host_writeback = kv_transfers_->take_blocks();
    input.transfer_kv_infos = kv_transfers_->take_push();
  }
  input.runtime.cache_lease = forward_cache_lease_;
  return input;
}

template LlmForwardInput BatchState::build_forward_input<LlmForwardInput>(
    const BatchInputData&,
    const ModelArgs&,
    ThreadPool*,
    ForwardInputOptions,
    SharedKVMappingTracker*);
template VlmForwardInput BatchState::build_forward_input<VlmForwardInput>(
    const BatchInputData&,
    const ModelArgs&,
    ThreadPool*,
    ForwardInputOptions,
    SharedKVMappingTracker*);

}  // namespace xllm
