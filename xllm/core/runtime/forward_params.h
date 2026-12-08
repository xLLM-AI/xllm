/* Copyright 2025-2026 The xLLM Authors.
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

#pragma once

#include <torch/types.h>

#include <cstring>
#include <iterator>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/types.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/constrained/json_object_grammar.h"
#include "core/framework/constrained/json_object_output_error.h"
#include "core/framework/model/model_params.h"
#include "core/framework/model/model_params_view.h"
#include "core/framework/multimodal/embedding_output.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/util/tensor_helper.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "runtime/dit_forward_params.h"
#include "runtime/forward_runtime_state.h"

namespace butil {
class IOBuf;
}

namespace xllm {

namespace proto {
class PackedForwardInput;
}  // namespace proto

class ForwardInput;
constexpr int32_t kUnknownPackedSampleCount = -1;

namespace detail {

bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   const torch::Device& device,
                                   torch::ScalarType dtype,
                                   ForwardInput& output,
                                   bool materialize_device_buffer);

inline torch::Tensor normalize_positions_for_device(
    const torch::Tensor& positions) {
  if ((Platform::is_cuda() || Platform::is_ilu() || Platform::is_musa()) &&
      positions.defined() && positions.scalar_type() != torch::kInt64) {
    return positions.to(torch::kInt64);
  }
  return positions;
}

}  // namespace detail

class WorkerType {
 public:
  enum Value : int8_t {
    INVALID = 0,
    LLM,         // LLM
    VLM,         // VLM
    DIT,         // DIT
    ELM,         // Embedding LM
    EVLM,        // Embedding VLM
    MMEVLM = 7,  // Encoder Embedding VLM
  };

  constexpr WorkerType(Value v) : value_(v) {}
  WorkerType(const std::string& str) {
    if (str == "LLM") {
      value_ = LLM;
    } else if (str == "VLM") {
      value_ = VLM;
    } else if (str == "DIT") {
      value_ = DIT;
    } else if (str == "ELM") {
      value_ = ELM;
    } else if (str == "EVLM") {
      value_ = EVLM;
    } else if (str == "MMEVLM") {
      value_ = MMEVLM;
    } else {
      value_ = INVALID;
    }
  }

  WorkerType() = delete;

  constexpr operator Value() const { return value_; }
  explicit operator bool() = delete;

  bool operator==(WorkerType rhs) const { return value_ == rhs.value_; }
  bool operator!=(WorkerType rhs) const { return value_ != rhs.value_; }
  bool operator==(Value rhs) const { return value_ == rhs; }
  bool operator!=(Value rhs) const { return value_ != rhs; }

  constexpr const char* to_string() const {
    if (this->value_ == LLM) {
      return "LLM";
    } else if (this->value_ == VLM) {
      return "VLM";
    } else if (this->value_ == DIT) {
      return "DIT";
    } else if (this->value_ == ELM) {
      return "ELM";
    } else if (this->value_ == EVLM) {
      return "EVLM";
    } else if (this->value_ == MMEVLM) {
      return "MMEVLM";
    } else {
      return "INVALID";
    }
  }

 private:
  Value value_;
};

// Inputs for forward execution
class ForwardInput final {
 public:
  ForwardInput() = default;
  explicit ForwardInput(bool is_multimodal) : input_params(is_multimodal) {}
  ForwardInput(const ForwardInput&) = delete;
  ForwardInput& operator=(const ForwardInput&) = delete;
  ForwardInput(ForwardInput&&) = default;
  ForwardInput& operator=(ForwardInput&&) = default;

  bool to_packed_proto(proto::PackedForwardInput* packed_forward_input) const;
  bool from_packed_proto(const proto::PackedForwardInput& packed_forward_input);
  // Large continuous CPU tensors are retained by the attachment. Callers must
  // keep their storage immutable until the attachment is released.
  bool to_packed_attachment(proto::PackedForwardInput* metadata,
                            butil::IOBuf& attachment) const;
  bool from_packed_attachment(const proto::PackedForwardInput& metadata,
                              const butil::IOBuf& attachment);

  bool has_multimodal() const { return input_params.multimodal.has_value(); }

  ForwardInput clone() const;
  ForwardInput to(const torch::Device& device, torch::ScalarType dtype) const;

  const torch::Tensor& host_token_ids() const {
    return token_ids_host.defined() ? token_ids_host : token_ids;
  }

  const torch::Tensor& host_positions() const {
    return positions_host.defined() ? positions_host : positions;
  }

  // flatten token ids
  torch::Tensor token_ids;
  // flatten positions
  torch::Tensor positions;
  torch::Tensor token_ids_host;
  torch::Tensor positions_host;
  mutable ModelParams input_params;
  SamplingParameters sampling_params;
  std::vector<std::string> sample_sequence_ids;
  std::vector<int32_t> sample_prior_output_rows;
  std::vector<JsonObjectGrammarState> json_object_states;
  std::vector<JsonObjectGrammarSnapshot> json_object_state_snapshots;
  // Errors detected while aligning prior overlap output with grammar rows.
  std::vector<JsonObjectOutputError> json_object_errors;

  // If true, skip sampler forward and keep raw logits; the speculative
  // consumer applies the sampling transforms itself.
  bool skip_sampling_for_logits_only = false;
  // If true, populate ForwardOutput.selected_hidden with hidden states matching
  // the `logits` selection layout. Used by DSpark ConfidenceHead which needs
  // pre-lm_head hidden states of the draft tokens.
  bool return_selected_hidden = false;

  // kv info for disaggregated prefill/decode
  std::vector<TransferKVInfo> transfer_kv_infos;

  int32_t input_host_sample_count = kUnknownPackedSampleCount;
  ForwardRuntimeState runtime;
};

ForwardInput make_llm_draft_input(const ForwardInput& target,
                                  bool shared_full_cache = false);

// output after forward execution
class ForwardOutput final {
 public:
  // Local runtime handle, not in proto/shm; metrics recording skips warmup.
  bool is_graph_warmup = false;
  // whether to return logprobs
  bool logprobs = false;
  // max number of top logprobs in the batch
  int64_t max_top_logprobs = 0;
  SampleOutput sample_output;
  // Optional CPU token snapshot, valid after ready_event. Device next_tokens
  // remains available for continuation; serializers can reuse this D2H copy.
  torch::Tensor next_tokens_host;
  std::optional<std::vector<char>> verify_json_object_mask_;
  std::vector<JsonObjectOutputError> json_object_errors;
  std::vector<std::string> failed_request_ids;
  // Keep no-sync input tensor handles alive until downstream consumers finish
  // using outputs on the same compute stream. Composite workers append child
  // outputs' retained inputs here. Local runtime handles; not in proto/shm.
  std::vector<std::shared_ptr<const void>> retained_inputs;
  // Device-side readiness dependency for no-sync outputs. This local runtime
  // handle is intentionally not included in proto or shared-memory transport.
  StreamEventPtr ready_event;
  torch::Tensor logits;
  torch::Tensor embedding;
  // Selected hidden states matching `logits` layout: [num_selected,
  // hidden_dim]. Populated when a speculative worker requests the pre-lm_head
  // hidden (e.g. DSpark's ConfidenceHead), or on the context-parallel
  // speculative-decode path, where output_spec_hidden_states reuses it instead
  // of re-selecting the local shard.
  torch::Tensor selected_hidden;
  // Backend-neutral state for the next MTP draft step.
  MtpTopkStatePtr mtp_topk_state;

  // for eplb, collect the tokens load of experts on each worker.
  torch::Tensor expert_load_data;
  // EPLB prepare-attempt token completed by this worker.
  int64_t prepared_token = -1;

  // dit output data
  DiTForwardOutput dit_forward_output;
};

inline std::optional<ForwardOutput> make_transfer_failure_output(
    std::vector<std::string> failed_request_ids) {
  if (failed_request_ids.empty()) {
    return std::nullopt;
  }
  ForwardOutput output;
  output.failed_request_ids = std::move(failed_request_ids);
  return output;
}

inline void append_failed_request_ids(
    ForwardOutput& destination,
    std::vector<std::string>&& failed_request_ids) {
  if (failed_request_ids.empty()) {
    return;
  }
  if (destination.failed_request_ids.empty()) {
    destination.failed_request_ids = std::move(failed_request_ids);
    return;
  }
  destination.failed_request_ids.insert(
      destination.failed_request_ids.end(),
      std::make_move_iterator(failed_request_ids.begin()),
      std::make_move_iterator(failed_request_ids.end()));
  failed_request_ids.clear();
}

struct RawSampleOutput {
  std::vector<RawToken> tokens;  // num tokens
  // multimodal embedding output for this sequence
  std::vector<torch::Tensor> mm_embeddings;
  EmbeddingOutputMetadata mm_embeddings_metadata;
  SpeculativeTokenStats speculative_token_stats;
};

class RawForwardOutput final {
 public:
  std::vector<RawSampleOutput> outputs;  // num seqs
  std::vector<JsonObjectOutputError> json_object_errors;
  std::vector<std::string> failed_request_ids;
  std::vector<int64_t> expert_load_data;
  int64_t prepared_token = -1;
  // dit output data
  DiTForwardOutput dit_forward_output;
};

}  // namespace xllm
