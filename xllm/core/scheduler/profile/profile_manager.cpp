/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/scheduler/profile/profile_manager.h"

#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <random>
#include <string>
#include <string_view>

#include "core/common/types.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/framework/batch/batch_factory.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_type.h"
#include "core/framework/request/request_state.h"
#include "core/runtime/acl_graph_bucket_policy.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/scheduler/profile/decode_graph_warmup_plan.h"
#include "core/scheduler/profile/graph_warmup.h"
#include "core/util/utils.h"
#include "platform/platform.h"

namespace xllm {

ProfileManager::ProfileManager(
    Engine* engine,
    const Options& options,
    StepCallback step_callback,
    ResultCallback result_callback,
    std::shared_ptr<DistributedWorkerManager> distributed_worker_manager)
    : options_(options),
      prefill_policy_(options.max_tokens_per_batch(),
                      options.max_tokens_per_chunk_for_prefill(),
                      options.enable_chunked_prefill(),
                      options.enable_dp_fair_token_budget()),
      engine_(engine),
      distributed_worker_manager_(std::move(distributed_worker_manager)),
      step_callback_(std::move(step_callback)),
      result_callback_(std::move(result_callback)),
      batch_factory_(options.dp_size()) {
  CHECK(engine_ != nullptr);
  CHECK(step_callback_);
  CHECK(result_callback_);
  kv_cache_manager_ = engine_->kv_cache_manager();
  CHECK(kv_cache_manager_ != nullptr);
  prefill_time_predictor_ = std::make_unique<TimePredictor>(
      options.enable_profile_kv_blocks(), true /*is_prefill*/);
  decode_time_predictor_ = std::make_unique<TimePredictor>(
      options.enable_profile_kv_blocks(), false /*is_prefill*/);
  if (!options_.model_is_resident()) {
    LOG(INFO)
        << "Skip profiling and warmup while model weights are not resident.";
    return;
  }
  if (options.enable_profile_step_time()) {
    LOG(INFO) << "Starting profiliing step time.";
    profile_step_time();
  }
  if (options.enable_profile_token_budget()) {
    LOG(INFO) << "Starting profiliing token budget.";
    profile_token_budget();
  }

#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MLU)
  if (options_.enable_graph()) {
    if (options_.disable_graph_warmup()) {
      LOG(INFO) << "Graph warmup disabled by instance options; graphs will "
                   "be captured lazily from real requests";
    } else {
      warmup_for_graph();
    }
#if defined(USE_NPU)
  } else if (options_.instance_role() == InstanceRole::DECODE) {
    LOG(INFO) << "Skipping eager warmup for decode-only instance";
  } else {
    warmup_for_eager();
#endif
  }
#endif
}

void ProfileManager::profile_step_time() {
  // get the maximum prefill token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();

  // TODO: support length for decode request profile
  int32_t profile_max_prompt_length =
      std::min(max_context_len, options_.profile_max_prompt_length());
  const int32_t block_size = kv_cache_manager_->block_size();

  // warm up
  run_request(profile_max_prompt_length, 0);

  // prefill time profile
  if (options_.enable_profile_kv_blocks()) {
    // starting from max_context_len, dividing the token length by 2 in
    // each loop iteration
    // consider to generate kv blocks for prompt
    std::vector<std::tuple<int32_t, int32_t, double>> time_profiling_data;
    for (int32_t token_length = profile_max_prompt_length; token_length > 1;
         token_length >>= 1) {
      // increase prefix length according to block size
      auto block_step = (profile_length_step_ + block_size - 1) / block_size;
      for (int32_t prefix_length = 0;
           prefix_length < token_length - 1 + (block_step * block_size);
           prefix_length += (block_step * block_size)) {
        if (prefix_length > token_length - 1) {
          // avoid kv_cache_token_num == token_length
          prefix_length = token_length - 1;
        }
        double latency_mean = 0;

        for (int32_t k = 0; k < profile_count_per_step_; k++) {
          latency_mean += run_request(token_length, prefix_length);
        }
        latency_mean /= profile_count_per_step_;
        // use token_length and prefix_length to predict
        time_profiling_data.emplace_back(
            token_length, prefix_length, latency_mean);
      }
    }
    train_prefill_time_predictor(time_profiling_data);
  } else {
    // not consider kv cache
    std::vector<std::pair<int32_t, double>> time_profiling_data;
    for (int32_t token_length = profile_max_prompt_length; token_length > 1;
         token_length *= 0.8) {
      double latency_mean = 0;
      for (int32_t k = 0; k < profile_count_per_step_; k++) {
        latency_mean += run_request(token_length, 0);
      }
      latency_mean /= profile_count_per_step_;
      time_profiling_data.emplace_back(token_length, latency_mean);
    }
    train_prefill_time_predictor(time_profiling_data);
  }
  if (options_.enable_disagg_pd()) {
    LOG(INFO) << "Disagg PD enabled, skip decode time profile.";
    return;
  }
  constexpr int32_t kLegacyMaxProfileBatchSize = 23;
  const int32_t max_profile_batch_size =
      std::min(options_.max_seqs_per_batch(), kLegacyMaxProfileBatchSize);
  CHECK_GT(max_profile_batch_size, 0);
  std::vector<int32_t> profile_batch_sizes;
  profile_batch_sizes.reserve(max_profile_batch_size / 2 + 1);
  for (int32_t batch_size = 1; batch_size <= max_profile_batch_size;
       batch_size += 2) {
    profile_batch_sizes.emplace_back(batch_size);
  }
  if (profile_batch_sizes.back() != max_profile_batch_size) {
    profile_batch_sizes.emplace_back(max_profile_batch_size);
  }

  std::vector<std::tuple<int32_t, int32_t, double>> time_profiling_data;
  for (int32_t token_length = 2; token_length < profile_max_prompt_length;
       token_length += profile_length_step_) {
    for (int32_t batch_size : profile_batch_sizes) {
      double latency_mean = 0;
      for (int32_t k = 0; k < profile_count_per_step_; k++) {
        latency_mean += run_request(token_length, token_length - 1, batch_size);
      }
      latency_mean /= profile_count_per_step_;
      time_profiling_data.emplace_back(token_length, batch_size, latency_mean);
    }
  }
  decode_time_predictor_->fit_for_decode(time_profiling_data);
}

void ProfileManager::train_prefill_time_predictor(
    const std::vector<std::tuple<int32_t, int32_t, double>>&
        time_profiling_data) {
  prefill_time_predictor_->fit_for_prefill(time_profiling_data);
}
void ProfileManager::train_prefill_time_predictor(
    const std::vector<std::pair<int32_t, double>>& time_profiling_data) {
  prefill_time_predictor_->fit_for_prefill(time_profiling_data);
}
double ProfileManager::get_constant_overhead() {
  if (prefill_time_predictor_->is_trained() &&
      decode_time_predictor_->is_trained()) {
    return (prefill_time_predictor_->get_constant_overhead() +
            decode_time_predictor_->get_constant_overhead()) /
           2;
  } else if (prefill_time_predictor_->is_trained()) {
    return prefill_time_predictor_->get_constant_overhead();
  } else if (decode_time_predictor_->is_trained()) {
    return decode_time_predictor_->get_constant_overhead();
  }
  return 0.0;
}

// for single sequence
double ProfileManager::predict_step_time(int32_t length,
                                         int32_t prefix_length,
                                         bool if_need_add_constant_term,
                                         bool force_use_prefill_predictor) {
  CHECK(length > prefix_length)
      << "Token length (" << length << ") must be greater than prefix length "
      << " (" << prefix_length << ").";
  if (!force_use_prefill_predictor && length - 1 == prefix_length) {
    return decode_time_predictor_->predict_time(
        length, prefix_length, if_need_add_constant_term);
  }
  return prefill_time_predictor_->predict_time(
      length, prefix_length, if_need_add_constant_term);
}

double ProfileManager::predict_step_time(Sequence* sequence,
                                         bool if_need_add_constant_term,
                                         bool force_use_prefill_predictor) {
  return predict_step_time(sequence->num_tokens(),
                           sequence->kv_cache_tokens_num(),
                           if_need_add_constant_term,
                           force_use_prefill_predictor);
}
// ----------------------for profile token budget-----------------------
void ProfileManager::profile_token_budget() {
  run_request(options_.profile_max_prompt_length(), /*prefix_length=*/0);
  const int32_t tpot_slo_ms = options_.max_global_tpot_ms();
  int32_t left = 1;
  int32_t right = 4096;
  while (left < right) {
    const int32_t mid = left + (right - left) / 2;
    double batch_latency = 0;
    for (int32_t k = 0; k < profile_count_per_step_; ++k) {
      batch_latency += run_request(mid, /*prefix_length=*/0);
    }
    if (batch_latency / profile_count_per_step_ <= tpot_slo_ms) {
      left = mid + 1;
    } else {
      right = mid;
    }
  }
  profile_token_budget_ = left - 1;
  LOG(INFO) << "Profile token budget: " << profile_token_budget_
            << " for TPOT SLO: " << tpot_slo_ms;
}

int32_t ProfileManager::get_token_budget() { return profile_token_budget_; }

std::pair<double, double> ProfileManager::copy_block_coefficients() const {
  struct CopyBlockProfile {
    std::string_view model_name;
    int32_t block_size;
    double slope;
    double intercept;
  };
  static constexpr CopyBlockProfile profiles[] = {
      {"Qwen2-7B", 128, 0.48, 0.24},
      {"Qwen2-7B", 64, 0.20, 0.25},
  };
  const int32_t block_size = kv_cache_manager_->block_size();
  const std::string& model_name = options_.model_id();
  for (const auto& profile : profiles) {
    if (profile.block_size == block_size &&
        model_name.find(profile.model_name) != std::string::npos) {
      return {profile.slope, profile.intercept};
    }
  }
  LOG(ERROR) << "No profile found for " << model_name
             << " with block_size=" << block_size << ", using default values";
  return {1.0, 0.0};
}

int32_t ProfileManager::get_max_copy_block_num(double latency_budget) {
  const auto [slope, intercept] = copy_block_coefficients();
  return static_cast<int32_t>(
      std::max((latency_budget - intercept) / slope, /*b=*/0.0));
}

double ProfileManager::predict_copy_blocks_time(
    size_t num_copy_blocks,
    bool if_need_add_constant_term) {
  const auto [slope, intercept] = copy_block_coefficients();
  return slope * num_copy_blocks +
         (if_need_add_constant_term ? intercept : 0.0);
}

std::shared_ptr<Request> ProfileManager::generate_single_request(
    int32_t token_length,
    int32_t prefix_length) {
  auto& model_args = engine_->model_args();
  int32_t vocab_size = model_args.vocab_size();
  int32_t eos_token_id = model_args.eos_token_id();

  std::random_device rd;
  std::mt19937_64 gen(rd());

  // If req_state does not initialize the stopchecker, default eos_token_id = 0,
  // need to skip it
  std::uniform_int_distribution<int32_t> dis(1, vocab_size - 2);

  std::vector<int32_t> token_ids(token_length);
  std::generate(token_ids.begin(), token_ids.end(), [&]() {
    int32_t token = dis(gen);
    return token == eos_token_id ? token + 1 : token;  // skip eos
  });

  RequestState req_state(token_ids);
  req_state.enable_schedule_overlap = options_.enable_schedule_overlap();
  req_state.is_graph_warmup = true;
  auto request = std::make_shared<Request>(
      /*request_id=*/next_warmup_request_id(),
      /*x_request_id=*/"",
      /*x_request_time=*/"",
      std::move(req_state));

  // TODO: better disable prefix cache
  if (prefix_length > 0) {
    if (!kv_cache_manager_->allocate_for_profiling(
            request->sequences()[0].get(), prefix_length)) {
      LOG(FATAL) << "Profiling time failed! Not enough blocks, prefix length: "
                 << prefix_length;
    }
    request->sequences()[0]->kv_state().incr_kv_cache_tokens_num(prefix_length);
  }

  if (!kv_cache_manager_->allocate_for_profiling(request->sequences()[0].get(),
                                                 token_length)) {
    kv_cache_manager_->deallocate_without_cache(request->sequences()[0].get());
    LOG(FATAL) << "Profiling time failed! Not enough blocks, token length: "
               << token_length << ", prefix length: " << prefix_length;
  }

  return request;
}

std::shared_ptr<Request> ProfileManager::generate_single_decode_request(
    int32_t total_length,
    std::optional<int32_t> dp_rank) {
  std::shared_ptr<Request> request =
      try_generate_single_decode_request(total_length, dp_rank);
  if (request == nullptr) {
    LOG(FATAL) << "Profiling decode step time failed! Not enough blocks, total "
                  "length: "
               << total_length;
  }
  return request;
}

std::shared_ptr<Request> ProfileManager::try_generate_single_decode_request(
    int32_t total_length,
    std::optional<int32_t> dp_rank) {
  CHECK_GT(total_length, 1) << "Decode profiling requires total_length > 1.";

  auto& model_args = engine_->model_args();
  int32_t vocab_size = model_args.vocab_size();
  int32_t eos_token_id = model_args.eos_token_id();

  std::random_device rd;
  std::mt19937_64 gen(rd());

  // If req_state does not initialize the stopchecker, default eos_token_id = 0,
  // need to skip it
  std::uniform_int_distribution<int32_t> dis(1, vocab_size - 2);

  const int32_t prompt_length = total_length - 1;
  std::vector<int32_t> prompt_token_ids(prompt_length);
  std::generate(prompt_token_ids.begin(), prompt_token_ids.end(), [&]() {
    int32_t token = dis(gen);
    return token == eos_token_id ? token + 1 : token;  // skip eos
  });

  RequestState req_state(prompt_token_ids);
  req_state.enable_schedule_overlap = options_.enable_schedule_overlap();
  req_state.is_graph_warmup = true;
  const int32_t num_speculative_tokens =
      options_.decode_graph_warmup_config().num_speculative_tokens;
  const size_t num_decode_tokens_per_req = static_cast<size_t>(
      SpeculativeConfig::num_decode_tokens_per_req(num_speculative_tokens));
  size_t seq_capacity =
      static_cast<size_t>(total_length) + num_decode_tokens_per_req;
  if (options_.enable_schedule_overlap()) {
    seq_capacity += num_decode_tokens_per_req;
  }
  req_state.seq_capacity = seq_capacity;
  auto request = std::make_shared<Request>(
      /*request_id=*/next_warmup_request_id(),
      /*x_request_id=*/"",
      /*x_request_time=*/"",
      std::move(req_state));

  auto* sequence = request->sequences()[0].get();
  if (dp_rank.has_value()) {
    sequence->set_dp_rank(dp_rank.value());
  }
  if (!kv_cache_manager_->allocate_for_profiling(sequence, seq_capacity)) {
    return nullptr;
  }
  sequence->kv_state().incr_kv_cache_tokens_num(prompt_length);

  int32_t generated_token = dis(gen);
  generated_token =
      generated_token == eos_token_id ? generated_token + 1 : generated_token;
  sequence->append_token(Token(generated_token));

  // Synthetic decode requests must carry the same bootstrap geometry as real
  // requests, including the concatenated Target layers consumed by block
  // drafts.
  prepare_warmup_decode_sequence(sequence, model_args, num_speculative_tokens);

  CHECK_EQ(sequence->num_generated_tokens(), 1)
      << "Decode profiling request should start with one generated token.";

  return request;
}

int32_t ProfileManager::measure_graph_decode_capacity(
    int32_t configured_max_seqs,
    int32_t total_length) {
  CHECK_GT(configured_max_seqs, 0);
  CHECK_GT(options_.dp_size(), 0);

  std::vector<std::shared_ptr<Request>> requests;
  requests.reserve(static_cast<size_t>(configured_max_seqs));
  for (int32_t index = 0; index < configured_max_seqs; ++index) {
    const int32_t dp_rank = index % options_.dp_size();
    std::shared_ptr<Request> request =
        try_generate_single_decode_request(total_length, dp_rank);
    if (request == nullptr) {
      break;
    }
    requests.emplace_back(std::move(request));
  }

  const int32_t allocatable_sequences = static_cast<int32_t>(requests.size());
  for (const std::shared_ptr<Request>& request : requests) {
    kv_cache_manager_->deallocate_without_cache(request->sequences()[0].get());
  }
  return allocatable_sequences;
}

double ProfileManager::run_request(int32_t token_length,
                                   int32_t prefix_length,
                                   int32_t batch_size) {
  CHECK_GE(token_length, prefix_length);
  std::vector<std::shared_ptr<Request>> requests;
  requests.reserve(batch_size);
  for (int32_t i = 0; i < batch_size; ++i) {
    requests.emplace_back(generate_single_request(token_length, prefix_length));
  }
  return run_profile_batch(requests, token_length - prefix_length);
}

double ProfileManager::run_profile_batch(
    const std::vector<std::shared_ptr<Request>>& requests,
    size_t max_tokens_per_sequence) {
  std::vector<Sequence*> sequences;
  sequences.reserve(requests.size());
  for (const auto& request : requests) {
    sequences.emplace_back(request->sequences()[0].get());
  }
  auto batches = batch_factory_.create_batches(
      sequences,
      std::vector<size_t>(sequences.size(), max_tokens_per_sequence));
  const absl::Time start_time = absl::Now();
  step_callback_(batches);
  if (options_.enable_schedule_overlap()) {
    result_callback_(batches);
  }
  const double latency = absl::ToDoubleMilliseconds(absl::Now() - start_time);
  for (auto* sequence : sequences) {
    kv_cache_manager_->deallocate_without_cache(sequence);
  }
  return latency;
}

// Generate a batch of decode requests in DECODE stage and execute one decode
// step, then return the step latency.
double ProfileManager::profile_decode_step_time(int32_t token_length,
                                                int32_t batch_size,
                                                int32_t min_context_len,
                                                int32_t max_context_len) {
  double total_latency = 0.0;
  for (int32_t i = 0; i < profile_count_per_step_; ++i) {
    std::vector<int32_t> token_length_vec;
    generate_random_decode_batch(batch_size * token_length,
                                 batch_size,
                                 min_context_len,
                                 max_context_len,
                                 token_length_vec);
    std::vector<std::shared_ptr<Request>> requests;
    requests.reserve(token_length_vec.size());
    for (int32_t total_length : token_length_vec) {
      requests.emplace_back(generate_single_decode_request(total_length));
    }
    total_latency += run_profile_batch(requests, /*max_tokens_per_sequence=*/1);
  }
  return total_latency / profile_count_per_step_;
}

// Generate a batch of random decode requests with an average total sequence
// length of token_length.
void ProfileManager::generate_random_decode_batch(
    int32_t total_length,
    int32_t batch_size,
    int32_t min_context_len,
    int32_t max_context_len,
    std::vector<int32_t>& token_length_vec) {
  CHECK(total_length >= batch_size * min_context_len);
  CHECK(total_length <= batch_size * max_context_len);

  token_length_vec.resize(batch_size, min_context_len);
  int remain = total_length - batch_size * min_context_len;

  std::random_device rd;
  std::mt19937_64 gen(rd());

  for (int i = 0; i < batch_size; ++i) {
    if (remain == 0) break;

    int max = remain > (max_context_len - min_context_len)
                  ? (max_context_len - min_context_len)
                  : remain;

    std::uniform_int_distribution<int> dis(0, max);
    int add = dis(gen);
    token_length_vec[i] += add;
    remain -= add;
  }

  int idx = 0;
  while (remain > 0) {
    if (token_length_vec[idx % batch_size] < max_context_len) {
      token_length_vec[idx % batch_size] += 1;
      --remain;
    }
    ++idx;
  }
}

void ProfileManager::warmup_for_eager() {
  constexpr int32_t kMaxEagerWarmupTokens = 256;
  const int32_t max_context_len =
      engine_->model_args().max_position_embeddings();
  const int32_t prefill_tokens = std::min({options_.max_tokens_per_batch(),
                                           max_context_len,
                                           kMaxEagerWarmupTokens});
  if (prefill_tokens <= 0 || engine_->model_args().vocab_size() <= 2) {
    LOG(INFO) << "Skipping eager warmup because model metadata is incomplete: "
              << "tokens=" << prefill_tokens
              << ", vocab_size=" << engine_->model_args().vocab_size();
    return;
  }
  const double prefill_latency =
      run_request(prefill_tokens, /*prefix_length=*/0);
  LOG(INFO) << "Eager warmup completed: tokens=" << prefill_tokens
            << ", latency=" << prefill_latency << " ms";
}

void ProfileManager::warmup_for_graph() {
  const GraphWarmupPlan plan = graph_warmup_plan(options_.instance_role());
  if (plan == GraphWarmupPlan::PREFILL_ONLY) {
    LOG(INFO) << "PREFILL graph warmup: prefill only";
    warmup_prefill_for_graph();
    return;
  }
  if (plan == GraphWarmupPlan::DECODE_ONLY) {
    LOG(INFO) << "DECODE graph warmup: decode buckets only";
    warmup_decode_for_graph();
    return;
  }

  warmup_unified_for_graph();
}

void ProfileManager::warmup_prefill_for_graph() {
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();

  int32_t prefill_tokens =
      std::min(options_.max_tokens_per_batch(), max_context_len);
  const int64_t per_group_cap = prefill_policy_.per_dp_group(
      options_.dp_size(), options_.instance_role());
  prefill_tokens =
      static_cast<int32_t>(std::min<int64_t>(prefill_tokens, per_group_cap));
  if (is_deepseek_v41_family(model_args.model_type()) &&
      prefill_policy_.enable_chunked_prefill()) {
    // V4.1 prefill gathers the warmup request across DP ranks. Cap it at
    // one serving chunk to bound the MoE activations and scratch buffers.
    prefill_tokens = static_cast<int32_t>(
        std::min<int64_t>(prefill_tokens, prefill_policy_.chunk_tokens()));
  }
  double prefill_latency = run_request(prefill_tokens, /*prefix_length=*/0);
  LOG(INFO) << "Prefill warmup completed: tokens=" << prefill_tokens
            << ", latency=" << prefill_latency << " ms";
}

void ProfileManager::warmup_unified_for_graph() {
  warmup_prefill_for_graph();
  warmup_decode_for_graph();
}

void ProfileManager::warmup_decode_for_graph() {
  const int32_t max_context_len =
      engine_->model_args().max_position_embeddings();
  const DecodeGraphWarmupConfig& config = options_.decode_graph_warmup_config();
  const bool is_npu = Platform::is_npu();
  int32_t max_decode_batch_size = options_.max_seqs_per_batch();
  const int32_t max_concurrent_requests = options_.max_concurrent_requests();
  if (max_concurrent_requests > 0) {
    max_decode_batch_size =
        std::min(max_decode_batch_size, max_concurrent_requests);
  }
  if (is_npu && config.max_graph_batch_size > 0) {
    max_decode_batch_size =
        static_cast<int32_t>(npu::acl_graph_max_global_batch_size(
            static_cast<uint32_t>(std::max<int32_t>(1, max_decode_batch_size)),
            static_cast<uint32_t>(config.max_graph_batch_size),
            static_cast<uint32_t>(std::max<int32_t>(1, options_.dp_size()))));
  }
  constexpr int32_t kDefaultWarmupDecodeSeqLen = 16;
  constexpr int32_t kFiaWarmupDecodeSeqLen = 2048;
  const bool fia_enabled = is_npu && options_.enable_fia_decode();
  const int32_t decode_seq_len = std::min(
      fia_enabled ? kFiaWarmupDecodeSeqLen : kDefaultWarmupDecodeSeqLen,
      max_context_len);

  const int32_t allocatable_sequences =
      measure_graph_decode_capacity(max_decode_batch_size, decode_seq_len);
  std::vector<int32_t> decode_batch_sizes;
  if (is_npu && options_.dp_size() == 1 &&
      config.enable_graph_mode_decode_no_padding &&
      ModelConfig::is_python_model_impl(options_.model_impl())) {
    decode_batch_sizes.reserve(allocatable_sequences);
    for (int32_t batch_size = 1; batch_size <= allocatable_sequences;
         ++batch_size) {
      decode_batch_sizes.emplace_back(batch_size);
    }
  } else {
    // V4.1 buckets the target by verification tokens and the draft by
    // requests. Target-only warmup misses e.g. four requests for DSpark5.
    const bool warmup_draft_by_request =
        is_npu && is_deepseek_v41_family(engine_->model_args().model_type()) &&
        SpeculativeConfig::is_dspark_algorithm(config.speculative_algorithm);
    decode_batch_sizes =
        build_decode_graph_warmup_plan(config,
                                       allocatable_sequences,
                                       options_.dp_size(),
                                       warmup_draft_by_request);
  }
  const int32_t decode_bucket_count =
      static_cast<int32_t>(decode_batch_sizes.size());

  LOG(INFO) << "Graph warmup started: bucket_count=" << decode_bucket_count
            << ", configured_max_batch_size=" << max_decode_batch_size
            << ", allocatable_sequences=" << allocatable_sequences
            << ", decode_seq_len=" << decode_seq_len;

  // Capture from the largest bucket down to the smallest so every smaller
  // bucket reuses the scratch blocks freed by the largest capture within the
  // shared graph mempool. Ascending capture forces each larger bucket to grab
  // fresh scratch (the freed smaller blocks cannot satisfy it), which makes the
  // pool grow linearly with the bucket count.
  const int32_t num_decode_tokens_per_req =
      SpeculativeConfig::num_decode_tokens_per_req(
          config.num_speculative_tokens);
  const int32_t dp_size = options_.dp_size();
  int32_t max_token_bucket = 0;
  double decode_total_latency = 0.0;
  for (int32_t bucket_index = decode_bucket_count - 1; bucket_index >= 0;
       --bucket_index) {
    const int32_t sequence_batch_size =
        decode_batch_sizes[static_cast<size_t>(bucket_index)];
    const int64_t token_count =
        static_cast<int64_t>(util::ceil_div(sequence_batch_size, dp_size)) *
        num_decode_tokens_per_req;
    const int32_t token_bucket =
        static_cast<int32_t>(runtime::get_decode_graph_token_bucket(
            token_count, config.enable_graph_mode_decode_no_padding));
    if (bucket_index == decode_bucket_count - 1) {
      max_token_bucket = token_bucket;
    }
    std::vector<std::shared_ptr<Request>> requests;
    requests.reserve(sequence_batch_size);
    for (int32_t i = 0; i < sequence_batch_size; ++i) {
      requests.emplace_back(generate_single_decode_request(
          decode_seq_len, /*dp_rank=*/i % dp_size));
    }
    const double decode_latency =
        run_profile_batch(requests, /*max_tokens_per_sequence=*/1);
    decode_total_latency += decode_latency;
    LOG(INFO) << graph_warmup_progress(
                     /*completed=*/decode_bucket_count - bucket_index,
                     /*total=*/decode_bucket_count,
                     /*token_bucket=*/token_bucket,
                     /*latency_ms=*/decode_latency)
              << ", sequence_batch=" << sequence_batch_size;
  }

  const int32_t max_sequence_batch_size =
      decode_batch_sizes.empty() ? 0 : decode_batch_sizes.back();
  LOG(INFO) << "Decode warmup completed: bucket_count=" << decode_bucket_count
            << ", decode_max_token_bucket=" << max_token_bucket
            << ", decode_max_sequence_batch=" << max_sequence_batch_size
            << ", decode_seq_len=" << decode_seq_len
            << ", decode_total_latency=" << decode_total_latency << " ms";
}

}  // namespace xllm
