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

#include "core/framework/speculative/first_draft_cache.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <utility>

#include "core/framework/model/model_input_types.h"
#include "core/util/tensor_helper.h"

namespace xllm {

namespace {
using Proposal = FirstDraftCache::Proposal;
using IndexedProposal = std::pair<size_t, std::shared_ptr<const Proposal>>;

Proposal take_indexed_batch(std::span<const IndexedProposal> proposals,
                            bool in_order,
                            bool keep_logits) {
  const size_t batch_size = proposals.size();
  Proposal output = *proposals.front().second;
  if (!keep_logits) {
    output.logits_.reset();
  }
  auto& draft_input = output.input_;
  if (!in_order || static_cast<int64_t>(batch_size) !=
                       draft_input.token_ids_.size(/*dim=*/0)) {
    std::vector<int64_t> cached_indices;
    cached_indices.reserve(batch_size);
    for (const auto& proposal : proposals) {
      cached_indices.emplace_back(proposal.first);
    }
    const auto index =
        async_h2d_tensor(cached_indices, draft_input.token_ids_.device());
    draft_input.token_ids_ =
        draft_input.token_ids_.index_select(/*dim=*/0, index);
    if (draft_input.hidden_states_.defined()) {
      draft_input.hidden_states_ =
          draft_input.hidden_states_.index_select(/*dim=*/0, index);
    }
    if (output.logits_.defined()) {
      output.logits_ = output.logits_.index_select(/*dim=*/0, index);
    }
    if (output.topk_) {
      output.topk_ = output.topk_->index_select_rows(index);
    }
  }
  return output;
}

Proposal assemble_proposals(std::span<const IndexedProposal> proposals,
                            const Proposal& received,
                            bool keep_logits) {
  const size_t batch_size = proposals.size();
  std::vector<torch::Tensor> tokens, hidden, logits;
  std::vector<MtpTopkState::TopkSource> topk;
  tokens.reserve(batch_size);

  const auto with_logits = std::ranges::find_if(proposals, [](const auto& row) {
    return row.second && row.second->logits_.defined();
  });
  const bool collect_logits = keep_logits && with_logits != proposals.end();
  if (collect_logits) {
    logits.reserve(batch_size);
  }
  for (const auto& [proposal_index, batch] : proposals) {
    const auto& source = batch ? *batch : received;
    if (source.topk_) {
      topk.emplace_back(source.topk_.get(), proposal_index);
    }
    auto draft_input = source.input_.select(proposal_index);
    tokens.emplace_back(std::move(draft_input.token_ids_));
    if (draft_input.hidden_states_.defined()) {
      hidden.emplace_back(std::move(draft_input.hidden_states_));
    }
    if (collect_logits) {
      logits.emplace_back(
          source.logits_.defined()
              ? source.logits_.narrow(/*dim=*/0, proposal_index, /*length=*/1)
              : FirstDraftCache::deterministic_logits(
                    tokens.back(), with_logits->second->logits_));
    }
  }
  return {{torch::cat(tokens),
           hidden.size() == batch_size ? torch::cat(hidden) : torch::Tensor()},
          topk.size() == batch_size ? topk.front().first->gather_topk(topk)
                                    : nullptr,
          collect_logits ? torch::cat(logits) : torch::Tensor()};
}
}  // namespace

torch::Tensor FirstDraftCache::deterministic_logits(
    const torch::Tensor& tokens,
    const torch::Tensor& reference) {
  auto logits = torch::full({tokens.numel(), reference.size(/*dim=*/-1)},
                            -std::numeric_limits<float>::infinity(),
                            reference.options());
  logits.scatter_(
      /*dim=*/1,
      tokens.to(/*dtype=*/torch::kLong).reshape(/*shape=*/{-1, 1}),
      /*value=*/0.0);
  return logits;
}

void FirstDraftCache::index_latest_batch() {
  if (!latest_draft_.input_.defined()) {
    return;
  }
  auto batch = std::make_shared<Proposal>(std::exchange(latest_draft_, {}));
  indexed_draft_ = batch;
  for (size_t batch_index = 0; batch_index < latest_draft_ids_.size();
       ++batch_index) {
    const int32_t id = latest_draft_ids_[batch_index];
    if (id >= 0) {
      first_drafts_.insert_or_assign(
          id,
          CachedDraft{latest_request_ids_[batch_index], batch_index, batch});
    }
  }
}

void FirstDraftCache::release(std::span<const int32_t> ids) {
  if (ids.empty()) {
    return;
  }
  index_latest_batch();
  for (int32_t id : ids) {
    first_drafts_.erase(id);
  }
}

void FirstDraftCache::write(const EmbeddingInput& embedding,
                            Proposal draft,
                            std::span<const size_t> failed_sequence_indices) {
  index_latest_batch();
  if (!first_drafts_.empty()) {
    for (const int32_t id : embedding.embedding_ids) {
      first_drafts_.erase(id);
    }
  }
  if (auto previous = indexed_draft_.lock()) {
    // A retained row must not pin an old batch's storage.
    for (size_t proposal_index = 0; proposal_index < latest_draft_ids_.size();
         ++proposal_index) {
      auto found = first_drafts_.find(latest_draft_ids_[proposal_index]);
      if (found == first_drafts_.end()) {
        continue;
      }
      auto draft_input = previous->input_.select(proposal_index);
      Proposal retained{{draft_input.token_ids_.clone(),
                         draft_input.hidden_states_.defined()
                             ? draft_input.hidden_states_.clone()
                             : torch::Tensor()},
                        nullptr,
                        {}};
      if (previous->topk_) {
        const MtpTopkState::TopkSource row{
            previous->topk_.get(), static_cast<int64_t>(proposal_index)};
        retained.topk_ =
            previous->topk_->gather_topk(std::span(&row, /*count=*/1));
      }
      if (previous->logits_.defined()) {
        retained.logits_ =
            previous->logits_.narrow(/*dim=*/0, proposal_index, /*length=*/1)
                .clone();
      }
      found->second.batch_ = std::make_shared<Proposal>(std::move(retained));
      found->second.batch_index_ = 0;
    }
  }
  latest_draft_ = std::move(draft);
  latest_draft_ids_ = embedding.embedding_ids;
  latest_request_ids_ = embedding.request_ids;
  for (const size_t batch_index : failed_sequence_indices) {
    latest_draft_ids_[batch_index] = -1;
  }
}

FirstDraftCache::Proposal FirstDraftCache::take(const EmbeddingInput& embedding,
                                                bool keep_logits) {
  const auto& embedding_ids = embedding.embedding_ids;
  CHECK(!embedding_ids.empty());
  const auto& request_ids = embedding.request_ids;
  const auto& transferred_input = embedding.eagle_draft_input_;
  const auto& transferred_indices = embedding.eagle_draft_input_indices_;
  if (transferred_indices.empty() && latest_draft_.input_.defined() &&
      std::ranges::equal(embedding_ids, latest_draft_ids_) &&
      std::ranges::equal(request_ids, latest_request_ids_)) {
    auto output = std::exchange(latest_draft_, {});
    if (!keep_logits) {
      output.logits_.reset();
    }
    return output;
  }

  index_latest_batch();
  const size_t batch_size = embedding_ids.size();
  Proposal received;
  if (!transferred_indices.empty()) {
    received.input_ = {transferred_input.token_ids_.to(/*dtype=*/torch::kInt64),
                       transferred_input.hidden_states_};
    if (transferred_indices.size() == batch_size) {
      for (const int32_t id : embedding_ids) {
        first_drafts_.erase(id);
      }
      return received;
    }
  }

  const Proposal* common_batch = nullptr;
  bool in_order = true;
  std::vector<IndexedProposal> proposals;
  proposals.reserve(batch_size);
  size_t transfer_index = 0;
  for (size_t batch_index = 0; batch_index < batch_size; ++batch_index) {
    const int32_t id = embedding_ids[batch_index];
    if (transfer_index < transferred_indices.size() &&
        static_cast<size_t>(transferred_indices[transfer_index]) ==
            batch_index) {
      proposals.emplace_back(transfer_index++, /*cached_batch=*/nullptr);
      first_drafts_.erase(id);
      common_batch = nullptr;
      continue;
    }
    auto found = first_drafts_.find(id);
    CHECK(found != first_drafts_.end() &&
          found->second.request_id_ == request_ids[batch_index])
        << "Missing Eagle draft input for " << request_ids[batch_index];
    auto& cached = found->second;
    if (proposals.empty()) {
      common_batch = cached.batch_.get();
    } else if (cached.batch_.get() != common_batch) {
      common_batch = nullptr;
    }
    in_order = in_order && cached.batch_index_ == batch_index;
    proposals.emplace_back(cached.batch_index_, std::move(cached.batch_));
    first_drafts_.erase(found);
  }

  if (common_batch != nullptr) {
    return take_indexed_batch(proposals, in_order, keep_logits);
  }
  return assemble_proposals(proposals, received, keep_logits);
}

}  // namespace xllm
