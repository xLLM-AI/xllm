#include "continuous_scheduler.h"

#include <absl/time/clock.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/common/rate_limiter.h"
#include "core/common/scheduler_task_queue.h"
#include "core/common/types.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/scheduler/dit_scheduler.h"
#include "core/scheduler/request_output_dispatcher.h"
#include "core/scheduler/scheduler_notifier_test_peer.h"
#include "core/util/tensor_helper.h"
#include "distributed_runtime/engine.h"
#include "scheduler_factory.h"
#include "util/utils.h"

namespace xllm {

namespace {
template <typename T>
class ScopedConfigValue final {
 public:
  ScopedConfigValue(T& value, T new_value) : value_(value), old_(value) {
    value_ = new_value;
  }

  ~ScopedConfigValue() { value_ = old_; }

 private:
  T& value_;
  T old_;
};

class ControllableKVCacheManager final : public KVCacheManager {
 public:
  explicit ControllableKVCacheManager(const Options& options)
      : KVCacheManager(options, /*dp_size=*/1) {}

  void transfer_blocks() override { ++empty_transfer_calls_; }

  size_t empty_transfer_calls() const { return empty_transfer_calls_; }

  bool has_pending_async_block_release() const override {
    return pending_async_release_.load();
  }

  void set_pending_async_release(bool pending) {
    pending_async_release_.store(pending);
  }

  bool uses_virtual_memory() const override { return uses_virtual_memory_; }

  void set_uses_virtual_memory(bool enabled) { uses_virtual_memory_ = enabled; }

  bool has_storage_prefetch() const override {
    return enable_storage_prefetch_;
  }

  void set_storage_prefetch_enabled(bool enabled) {
    enable_storage_prefetch_ = enabled;
  }

  void prefetch_from_storage(std::shared_ptr<Request> request,
                             PrefetchDoneCallback done,
                             const KVCacheLookupExecutor&) override {
    prefetch_pipeline_calls_.fetch_add(1, std::memory_order_relaxed);
    ++prefetch_calls_;
    if (prefetch_ready_) {
      done(std::move(request));
      return;
    }
    pending_.emplace_back(std::move(request), std::move(done));
  }

  void shutdown_storage_prefetch() override {
    for (auto& [request, done] : pending_) {
      request->set_cancel();
    }
    set_prefetch_ready(true);
  }

  bool supports_host_cache_restore() const override { return host_cache_; }
  void set_host_cache_enabled(bool enabled) { host_cache_ = enabled; }

  void complete_host_copy() {
    scheduler_tasks()->post([this] { pending_async_release_.store(false); });
  }

  void set_prefetch_ready(bool ready) {
    prefetch_ready_ = ready;
    if (!prefetch_ready_) {
      return;
    }

    auto pending = std::move(pending_);
    pending_.clear();
    for (auto& [request, done] : pending) {
      done(std::move(request));
    }
  }

  size_t prefetch_calls() const { return prefetch_calls_; }

  size_t prefetch_pipeline_calls() const {
    return prefetch_pipeline_calls_.load(std::memory_order_relaxed);
  }

 private:
  size_t empty_transfer_calls_ = 0;
  std::atomic<bool> pending_async_release_{false};
  bool host_cache_ = false;
  bool uses_virtual_memory_ = false;
  bool enable_storage_prefetch_ = true;
  bool prefetch_ready_ = true;
  size_t prefetch_calls_ = 0;
  std::atomic<size_t> prefetch_pipeline_calls_{0};
  std::vector<std::pair<std::shared_ptr<Request>, PrefetchDoneCallback>>
      pending_;
};

class FakeTokenizer : public Tokenizer {
 public:
  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const {
    NOT_IMPLEMENTED();
  }
  std::string decode(const Slice<int32_t>& ids,
                     bool skip_special_tokens) const {
    return "";
  }
  std::optional<int32_t> token_to_id(const std::string_view& token) const {
    NOT_IMPLEMENTED();
  }
  std::string id_to_token(int32_t id) const { NOT_IMPLEMENTED(); }
  size_t vocab_size() const { NOT_IMPLEMENTED(); }
  std::unique_ptr<Tokenizer> clone() const {
    return std::make_unique<FakeTokenizer>();
  }
};

class ResponseGate final {
 public:
  void wait_until_released() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++entered_;
    condition_.notify_all();
    condition_.wait(lock, [this]() { return released_; });
  }

  bool wait_for_entries(size_t count = 1) {
    std::unique_lock<std::mutex> lock(mutex_);
    return condition_.wait_for(lock, std::chrono::seconds(10), [this, count]() {
      return entered_ >= count;
    });
  }

  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    condition_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  size_t entered_ = 0;
  bool released_ = false;
};

class GatedResponseTokenizer final : public Tokenizer {
 public:
  explicit GatedResponseTokenizer(std::shared_ptr<ResponseGate> gate)
      : gate_(std::move(gate)) {}

  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    gate_->wait_until_released();
    return std::string(ids.size(), 'x');
  }

  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<GatedResponseTokenizer>(gate_);
  }

 private:
  std::shared_ptr<ResponseGate> gate_;
};

class SpeculativeStatsLogCapture final : public google::LogSink {
 public:
  SpeculativeStatsLogCapture() { google::AddLogSink(this); }
  ~SpeculativeStatsLogCapture() override { google::RemoveLogSink(this); }

  void send(google::LogSeverity severity,
            const char* /*full_filename*/,
            const char* /*base_filename*/,
            int /*line*/,
            const google::LogMessageTime& /*logmsgtime*/,
            const char* message,
            size_t message_len) override {
    if (severity != google::GLOG_INFO) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    messages_.append(message, message_len);
    messages_ += '\n';
  }

  std::string messages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return messages_;
  }

 private:
  mutable std::mutex mutex_;
  std::string messages_;
};

class FakeEngine : public Engine {
 public:
  FakeEngine(int32_t num_blocks,
             int32_t block_size,
             bool enable_prefix_cache = false,
             bool enable_linear_attention = false,
             InstanceRole instance_role = InstanceRole::DEFAULT) {
    KVCacheManager::Options opt;
    opt.num_blocks_ = num_blocks;
    opt.block_size_ = block_size;
    opt.max_seqs_per_batch_ = 1024;
    opt.enable_linear_state_ = enable_linear_attention;
    opt.instance_is_decode(instance_role == InstanceRole::DECODE);
    if (enable_linear_attention) {
      model_args_.layer_types({"linear_attention"});
      // The unified linear-state slot pool needs a positive physical capacity;
      // size it generously so tests never hit slot pressure.
      opt.linear_state_num_slots_ = num_blocks + 2;
    }
    opt.enable_prefix_cache(enable_prefix_cache);
    fake_tokenizer_ = std::make_unique<FakeTokenizer>();
    fake_block_manager_ = std::make_unique<ControllableKVCacheManager>(opt);
  }
  virtual ForwardOutput step(BatchGroup& /*batch*/) { return {}; }
  virtual std::vector<RawForwardOutput> collect_step_outputs(
      const BatchGroup& batch) {
    return std::vector<RawForwardOutput>(batch.size());
  }
  const Tokenizer* tokenizer() const { return fake_tokenizer_.get(); }
  ControllableKVCacheManager* kv_cache_manager() const override {
    return fake_block_manager_.get();
  }
  const ModelArgs& model_args() const { return model_args_; }
  const TokenizerArgs& tokenizer_args() const { NOT_IMPLEMENTED(); }
  bool init() override { return true; }

  void set_prefetch_ready(bool ready) {
    fake_block_manager_->set_prefetch_ready(ready);
  }

  void set_pending_async_release(bool pending) {
    fake_block_manager_->set_pending_async_release(pending);
  }

  void set_uses_virtual_memory(bool enabled) {
    fake_block_manager_->set_uses_virtual_memory(enabled);
  }

  void set_storage_prefetch_enabled(bool enabled) {
    fake_block_manager_->set_storage_prefetch_enabled(enabled);
  }

  void set_host_cache_enabled(bool enabled) {
    fake_block_manager_->set_host_cache_enabled(enabled);
  }

  void complete_host_copy() { fake_block_manager_->complete_host_copy(); }

  size_t prefetch_calls() const {
    return fake_block_manager_->prefetch_calls();
  }

  size_t prefetch_pipeline_calls() const {
    return fake_block_manager_->prefetch_pipeline_calls();
  }

 private:
  std::unique_ptr<Tokenizer> fake_tokenizer_;
  std::unique_ptr<ControllableKVCacheManager> fake_block_manager_;
  ModelArgs model_args_;
};

class PipelinePhaseEngine final : public FakeEngine {
 public:
  explicit PipelinePhaseEngine(
      bool enable_linear_attention = false,
      int32_t num_blocks = 128,
      InstanceRole instance_role = InstanceRole::DEFAULT)
      : FakeEngine(num_blocks,
                   /*block_size=*/4,
                   /*enable_prefix_cache=*/false,
                   enable_linear_attention,
                   instance_role) {}
  ForwardOutput step(BatchGroup& /*batch*/) override {
    calls.emplace_back("step");
    step_observed_consumed = consumed;
    return {};
  }
  std::vector<RawForwardOutput> collect_step_outputs(
      const BatchGroup& batch) override {
    calls.emplace_back("consume");
    consumed = true;
    collected_sequences.emplace_back(batch.front().get_sequences());
    if (on_collect) {
      on_collect(batch);
    }
    return std::vector<RawForwardOutput>(batch.size());
  }

  std::vector<std::string> calls;
  std::vector<std::vector<Sequence*>> collected_sequences;
  std::function<void(const BatchGroup&)> on_collect;
  bool consumed = false;
  bool step_observed_consumed = false;
};

class TestableContinuousScheduler final : public ContinuousScheduler<> {
 public:
  using ContinuousScheduler<>::prepare_batch;
  using ContinuousScheduler<>::schedule_request;

  template <typename TargetEngine>
  TestableContinuousScheduler(TargetEngine* engine, const Options& options)
      : ContinuousScheduler<>(engine,
                              options,
                              /*model_residency_coordinator=*/nullptr,
                              /*distributed_worker_manager=*/nullptr) {}

  void drain_prefetch_for_test() {
    if (kv_cache_prefetcher_) {
      kv_cache_prefetcher_->drain();
    }
  }

  uint64_t wakeup_generation() const {
    return notifier_->snapshot().generation;
  }

  bool wait_for_wakeup(uint64_t observed_generation) {
    notifier_->wait_for(observed_generation, std::chrono::seconds(5));
    return notifier_->snapshot().generation != observed_generation;
  }

  bool wait_until_armed() const {
    return SchedulerNotifierTestPeer::wait_until_armed(*notifier_);
  }

  void stop_scheduling() { notifier_->request_stop(); }

  void enqueue_decode_restore(const std::shared_ptr<Request>& request) {
    decode_restore_waiting_.emplace_back(
        DecodeRestoreEntry{request, absl::Now()});
    incr_pending_requests(1);
  }

  void process_batch_output_test() { process_batch_output(running_requests_); }

  std::vector<std::shared_ptr<Request>> get_running_requests() {
    return running_requests_;
  }

  std::vector<size_t> get_running_sequences_budgets() {
    return running_sequences_budgets_;
  }

  ProfileManager& profile_manager_for_test() { return *profile_manager_; }

  void reject_stream(const std::shared_ptr<Request>& request) {
    output_dispatcher_->process_stream_request(request);
    output_dispatcher_->wait_completion();
  }

  void reject_streams(const std::vector<std::shared_ptr<Request>>& requests) {
    std::vector<std::shared_ptr<Request>> request_copy = requests;
    output_dispatcher_->batch_process_stream_requests(request_copy);
    output_dispatcher_->wait_completion();
  }

  size_t scheduler_queue_size() { return request_queue_.size(); }

  void wait_for_responses() { output_dispatcher_->wait_completion(); }
  void seed_pending_batch(const std::shared_ptr<Request>& request) {
    pending_step_.emplace();
    pending_step_->requests.emplace_back(request);
    pending_step_->batches = BatchGroup(/*dp_size=*/1);
    pending_step_->batches.front().add(request->sequences().front().get());
  }
};

class RejectingReadyScheduler final : public ContinuousScheduler<> {
 public:
  RejectingReadyScheduler(FakeEngine* engine, const Options& options)
      : ContinuousScheduler<>(engine,
                              options,
                              /*model_residency_coordinator=*/nullptr,
                              /*distributed_worker_manager=*/nullptr) {}

 protected:
  bool enqueue_ready_request(std::shared_ptr<Request> /*request*/) override {
    return false;
  }
};

SchedulerOptions create_scheduler_options(
    int32_t max_tokens_per_batch,
    int32_t max_seqs_per_batch,
    int32_t num_speculative_tokens,
    int32_t max_tokens_per_chunk_for_prefill,
    int32_t dp_size,
    const std::string& priority_strategy = "fcfs",
    bool enable_profile_kv_blocks = true,
    bool enable_latency_aware_schedule = false,
    int32_t max_global_ttft_ms = std::numeric_limits<int32_t>::max(),
    int32_t max_global_tpot_ms = std::numeric_limits<int32_t>::max()) {
  SchedulerOptions opt;
  opt.num_speculative_tokens_ = num_speculative_tokens;
  opt.max_tokens_per_chunk_for_prefill_ = max_tokens_per_chunk_for_prefill;
  opt.max_tokens_per_batch_ = max_tokens_per_batch;
  opt.max_seqs_per_batch_ = max_seqs_per_batch;
  opt.dp_size_ = dp_size;
  opt.priority_strategy_ = priority_strategy;
  opt.enable_profile_kv_blocks_ = enable_profile_kv_blocks;
  opt.enable_latency_aware_schedule_ = enable_latency_aware_schedule;
  opt.max_global_ttft_ms_ = max_global_ttft_ms;
  opt.max_global_tpot_ms_ = max_global_tpot_ms;
  opt.enable_prefix_cache(KVCacheConfig::get_instance().enable_prefix_cache())
      .enable_in_batch_prefix_cache(
          KVCacheConfig::get_instance().enable_in_batch_prefix_cache());
  return opt;
}

std::vector<std::shared_ptr<Request>> generate_request(
    const std::vector<int32_t>& prompt_lens,
    const std::vector<int32_t>& max_tokens,
    std::optional<std::vector<bool>> offlines,
    std::optional<std::vector<int32_t>> priorities,
    std::optional<std::vector<int32_t>> ns,
    int32_t max_context_len) {
  std::vector<std::shared_ptr<Request>> requests;
  EXPECT_TRUE(prompt_lens.size() == max_tokens.size());

  size_t batch_size = prompt_lens.size();
  std::vector<bool> offline_vec;
  std::vector<int32_t> priority_vec;
  if (offlines.has_value()) {
    offline_vec = *offlines;
  } else {
    offline_vec = std::vector<bool>(batch_size, false);
  }

  if (priorities.has_value()) {
    priority_vec = priorities.value();
  } else {
    priority_vec = std::vector<int32_t>(
        batch_size, static_cast<int32_t>(RequestPriority::NORMAL));
  }

  std::vector<int32_t> n_vec;
  if (ns.has_value()) {
    n_vec = *ns;
  } else {
    n_vec = std::vector<int32_t>(batch_size, 1);
  }

  for (size_t i = 0; i < batch_size; ++i) {
    std::vector<int32_t> prompt_token_ids;
    prompt_token_ids.resize(prompt_lens[i]);
    RequestSamplingParam sampling_param;

    SchedulerParam scheduler_param;
    scheduler_param.offline = offline_vec[i];
    scheduler_param.priority = static_cast<RequestPriority>(priority_vec[i]);

    StoppingChecker stopping_checker;
    stopping_checker.set_max_generated_tokens(max_tokens[i]);
    stopping_checker.set_max_context_len(max_context_len);
    stopping_checker.set_ignore_eos(true);

    RequestState req_state("x",
                           prompt_token_ids,
                           sampling_param,
                           scheduler_param,
                           stopping_checker,
                           prompt_lens[i] + 30000,
                           n_vec[i],
                           1,
                           false,
                           false,
                           false,
                           false,
                           false,
                           nullptr,
                           nullptr);

    auto request =
        std::make_shared<Request>("1", "1", "1", std::move(req_state), "1");
    requests.emplace_back(request);
  }

  return requests;
}

std::shared_ptr<Request> generate_request_with_prompt_tokens(
    const std::vector<int32_t>& prompt_token_ids,
    int32_t max_tokens,
    int32_t max_context_len,
    bool enable_schedule_overlap = false,
    RateLimiter* rate_limiter = nullptr) {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(max_tokens);
  stopping_checker.set_max_context_len(max_context_len);
  stopping_checker.set_ignore_eos(true);

  RequestState req_state("x",
                         prompt_token_ids,
                         sampling_param,
                         scheduler_param,
                         stopping_checker,
                         prompt_token_ids.size() + 30000,
                         1,
                         1,
                         false,
                         false,
                         false,
                         false,
                         enable_schedule_overlap,
                         nullptr,
                         nullptr);

  return std::make_shared<Request>(
      "1", "1", "1", std::move(req_state), "1", "", rate_limiter);
}

std::shared_ptr<Request> generate_request_with_best_of(
    const std::vector<int32_t>& prompt_token_ids,
    int32_t max_tokens,
    int32_t max_context_len,
    size_t n,
    size_t best_of) {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(max_tokens);
  stopping_checker.set_max_context_len(max_context_len);
  stopping_checker.set_ignore_eos(true);

  RequestState req_state("x",
                         prompt_token_ids,
                         sampling_param,
                         scheduler_param,
                         stopping_checker,
                         prompt_token_ids.size() + 30000,
                         n,
                         best_of,
                         false,
                         false,
                         false,
                         false,
                         false,
                         nullptr,
                         nullptr);

  return std::make_shared<Request>("1", "1", "1", std::move(req_state), "1");
}

void make_request_decode_ready(const std::shared_ptr<Request>& request) {
  for (auto& seq : request->sequences()) {
    seq->kv_state().set_kv_cache_tokens_num(seq->num_prompt_tokens());
    Token token(1);
    seq->append_token(token);
  }
}

void set_chunk_kv(const std::shared_ptr<Request>& request, size_t kv_tokens) {
  for (auto& seq : request->sequences()) {
    seq->kv_state().set_kv_cache_tokens_num(kv_tokens);
  }
}

class CancelledOverlapEngine final : public FakeEngine {
 public:
  explicit CancelledOverlapEngine(bool linear_state)
      : FakeEngine(32, 4, false, linear_state) {}

  ForwardOutput step(BatchGroup& batches) override {
    for (Batch& batch : batches) {
      if (batch.empty()) {
        continue;
      }
      batch.prepare_forward_input(model_args());
      RawForwardOutput output;
      for (Sequence* sequence : batch.get_sequences()) {
        RawSampleOutput sample;
        RawToken token;
        token.id = -1;
        sample.tokens.emplace_back(std::move(token));
        output.outputs.emplace_back(std::move(sample));
        EXPECT_FALSE(sequence->cancelled());
      }
      batch.process_sample_output(output, BatchOutputAction::RESERVE_PENDING);
    }
    return {};
  }

  std::vector<RawForwardOutput> collect_step_outputs(
      const BatchGroup& batches) override {
    ++completed_batches_;
    std::vector<RawForwardOutput> outputs;
    outputs.reserve(batches.size());
    for (const Batch& batch : batches) {
      RawForwardOutput output;
      for (Sequence* sequence : batch.get_sequences()) {
        EXPECT_TRUE(sequence->cancelled());
        EXPECT_FALSE(sequence->has_any_blocks());
        EXPECT_LT(sequence->get_linear_state_slot_id(), 0);
        EXPECT_EQ(sequence->kv_cache_tokens_num(), 0u);
        RawSampleOutput sample;
        RawToken token;
        token.id = 17;
        sample.tokens.emplace_back(std::move(token));
        output.outputs.emplace_back(std::move(sample));
      }
      outputs.emplace_back(std::move(output));
    }
    return outputs;
  }

  size_t completed_batches() const { return completed_batches_; }

 private:
  size_t completed_batches_ = 0;
};

}  // namespace

TEST(RequestOutputDispatcherTest,
     CompletedResponsesLogOneDispatchTimeSpeculativeSnapshot) {
  for (bool batch_response : {false, true}) {
    SCOPED_TRACE(batch_response);
    for (const SpeculativeTokenStats stats : {SpeculativeTokenStats{2, 5, 2},
                                              SpeculativeTokenStats{0, 0, 1},
                                              SpeculativeTokenStats{0, 0, 0}}) {
      SCOPED_TRACE(stats.verified_rounds);
      auto gate = std::make_shared<ResponseGate>();
      GatedResponseTokenizer tokenizer(gate);
      RequestOutputDispatcher dispatcher(
          &tokenizer,
          /*num_response_handling_threads=*/4,
          /*enable_service_routing=*/batch_response,
          /*disable_log_stats=*/false,
          [](std::shared_ptr<Request> /*request*/) {});
      auto request = generate_request_with_prompt_tokens(
          {10, 11}, /*max_tokens=*/1, /*max_context_len=*/32);
      make_request_decode_ready(request);
      ASSERT_TRUE(request->finished());
      request->sequences()[0]->record_speculative_token_stats(stats);

      int32_t response_count = 0;
      request->state().output_func =
          [&response_count](const RequestOutput& output) {
            EXPECT_TRUE(output.finished);
            ++response_count;
            return true;
          };
      request->state().outputs_func =
          [&response_count](const std::vector<RequestOutput>& outputs) {
            EXPECT_EQ(outputs.size(), 1);
            ++response_count;
            return std::vector<bool>(outputs.size(), true);
          };

      SpeculativeStatsLogCapture logs;
      std::vector<std::shared_ptr<Request>> requests{request};
      dispatcher.process_completed_requests(requests);
      const bool decode_started = gate->wait_for_entries();
      // The response is already running but has not logged its statistics.
      // Retire an unused overlapped tail exactly in this interval.
      request->sequences()[0]->record_speculative_token_stats({11, 15, 1});
      gate->release();
      dispatcher.wait_completion();
      ASSERT_TRUE(decode_started);
      EXPECT_EQ(response_count, 1);

      const SpeculativeTokenStats live_stats =
          request->speculative_token_stats_snapshot();
      EXPECT_EQ(live_stats.num_accepted_draft_tokens_,
                stats.num_accepted_draft_tokens_ + 11);
      EXPECT_EQ(live_stats.proposed_tokens, stats.proposed_tokens + 15);
      EXPECT_EQ(live_stats.verified_rounds, stats.verified_rounds + 1);

      const std::string messages = logs.messages();
      if (stats.verified_rounds == 0) {
        EXPECT_EQ(messages.find("speculative_accepted_tokens:"),
                  std::string::npos);
        EXPECT_EQ(messages.find("speculative_verified_rounds:"),
                  std::string::npos);
        continue;
      }
      const std::string expected =
          "speculative_accepted_tokens: " +
          std::to_string(stats.num_accepted_draft_tokens_) +
          ", speculative_proposed_tokens: " +
          std::to_string(stats.proposed_tokens) +
          ", speculative_verified_rounds: " +
          std::to_string(stats.verified_rounds);
      EXPECT_NE(messages.find(expected), std::string::npos) << messages;
      EXPECT_EQ(messages.find("speculative_proposed_tokens: " +
                              std::to_string(live_stats.proposed_tokens)),
                std::string::npos);
      if (stats.proposed_tokens == 0) {
        EXPECT_EQ(messages.find("speculative_token_acceptance_rate:"),
                  std::string::npos);
      } else {
        EXPECT_NE(messages.find("speculative_token_acceptance_rate: 0.4000"),
                  std::string::npos);
      }
    }
  }
}

TEST(ContinuousSchedulerTest, ResponseWorkersUseInstanceThreadCount) {
  ScopedConfigValue<int32_t> global_response_threads(
      ServiceConfig::get_instance().num_response_handling_threads(), 1);
  for (int32_t thread_count : {2, 3}) {
    SCOPED_TRACE(thread_count);
    auto gate = std::make_shared<ResponseGate>();
    FakeEngine engine(/*num_blocks=*/32, /*block_size=*/4);
    // These requests are already finished and must reach the output workers.
    engine.set_storage_prefetch_enabled(false);
    SchedulerOptions options = create_scheduler_options(
        /*max_tokens_per_batch=*/64,
        /*max_seqs_per_batch=*/4,
        /*num_speculative_tokens=*/0,
        /*max_tokens_per_chunk_for_prefill=*/64,
        /*dp_size=*/1);
    options.instance_role(InstanceRole::DECODE)
        .num_response_handling_threads(thread_count)
        .disable_log_stats(true)
        .enable_prefix_cache(false)
        .enable_in_batch_prefix_cache(false);
    TestableContinuousScheduler scheduler(&engine, options);
    for (int32_t i = 0; i < thread_count; ++i) {
      auto request = generate_request_with_prompt_tokens(
          {1, 2}, /*max_tokens=*/1, /*max_context_len=*/32);
      make_request_decode_ready(request);
      ASSERT_TRUE(request->finished());
      request->state().output_func = [gate](const RequestOutput& output) {
        EXPECT_TRUE(output.finished);
        gate->wait_until_released();
        return true;
      };
      ASSERT_TRUE(scheduler.add_request(request));
    }

    scheduler.prepare_batch();
    const bool all_responses_started =
        gate->wait_for_entries(static_cast<size_t>(thread_count));
    gate->release();
    scheduler.wait_for_responses();
    EXPECT_TRUE(all_responses_started);
  }
}

TEST(DiTAsyncResponseProcessorTest, CancelledVideoReturnsErrorToWaitingCaller) {
  int responses = 0;
  DiTRequestState state(
      DiTInputParams{},
      DiTGenerationParams{},
      [&responses](const DiTRequestOutput& output) {
        ++responses;
        EXPECT_TRUE(output.cancelled);
        EXPECT_TRUE(output.outputs.empty());
        EXPECT_TRUE(output.status.has_value());
        if (output.status) {
          EXPECT_EQ(output.status->code(), StatusCode::CANCELLED);
        }
        return true;
      },
      DiTRequestKind::kVideo);
  auto request =
      std::make_shared<DiTRequest>("video", "", "", std::move(state));
  DiTAsyncResponseProcessor processor(/*num_response_handling_threads=*/1,
                                      /*disable_log_stats=*/true);
  ResponseGate gate;
  DiTRequestState blocker(
      DiTInputParams{},
      DiTGenerationParams{},
      [&gate](const DiTRequestOutput&) {
        gate.wait_until_released();
        return true;
      },
      DiTRequestKind::kImage);
  processor.process_failed_request(
      std::make_shared<DiTRequest>("blocker", "", "", std::move(blocker)),
      Status(StatusCode::INVALID_ARGUMENT, "invalid request"));
  EXPECT_TRUE(gate.wait_for_entries());
  processor.process_completed_request(request, /*engine_step_latency_ms=*/0);
  request->set_cancel();
  gate.release();
  processor.wait_completion();
  EXPECT_EQ(responses, 1);
}

TEST(DiTAsyncResponseProcessorTest, CancelledCandidatesEachCompleteOnce) {
  DiTAsyncResponseProcessor processor(/*num_response_handling_threads=*/1,
                                      /*disable_log_stats=*/true);
  std::vector<int32_t> responses(2);
  for (size_t i = 0; i < responses.size(); ++i) {
    DiTRequestState state(
        DiTInputParams{},
        DiTGenerationParams{},
        [&responses, i](const DiTRequestOutput& output) {
          EXPECT_TRUE(output.cancelled);
          EXPECT_EQ(output.request_id, std::to_string(i));
          EXPECT_TRUE(output.outputs.empty());
          ++responses[i];
          return true;
        },
        DiTRequestKind::kVideo);
    state.control = std::make_shared<DiTRequestControl>();
    state.control->cancelled.store(true);
    processor.process_completed_request(
        std::make_shared<DiTRequest>(std::to_string(i),
                                     /*x_request_id=*/"",
                                     /*x_request_time=*/"",
                                     std::move(state)),
        /*engine_step_latency_ms=*/0);
  }
  processor.wait_completion();
  EXPECT_EQ(responses, (std::vector<int32_t>{1, 1}));
}

TEST(DiTAsyncResponseProcessorTest, ResponseWorkersUseExplicitThreadCount) {
  ScopedConfigValue<int32_t> global_response_threads(
      ServiceConfig::get_instance().num_response_handling_threads(), 1);
  auto gate = std::make_shared<ResponseGate>();
  DiTAsyncResponseProcessor processor(/*num_response_handling_threads=*/2,
                                      /*disable_log_stats=*/true);
  for (int32_t i = 0; i < 2; ++i) {
    DiTRequestState state(
        DiTInputParams{},
        DiTGenerationParams{},
        [gate](const DiTRequestOutput& /*output*/) {
          gate->wait_until_released();
          return true;
        },
        DiTRequestKind::kImage);
    auto request = std::make_shared<DiTRequest>(std::to_string(i),
                                                /*x_request_id=*/"",
                                                /*x_request_time=*/"",
                                                std::move(state));
    processor.process_failed_request(
        std::move(request),
        Status(StatusCode::INVALID_ARGUMENT, "invalid request"));
  }

  const bool all_responses_started = gate->wait_for_entries(/*count=*/2);
  gate->release();
  processor.wait_completion();
  EXPECT_TRUE(all_responses_started);
}

TEST(EnginePrefixCacheTest, FullAttentionDecodeStillReusesKvPrefixes) {
  ScopedConfigValue<bool> vmm_kvcache(
      KVCacheConfig::get_instance().enable_vmm_kvcache(), false);
  FakeEngine engine(32, 4, true, false, InstanceRole::DECODE);
  KVCacheManager* pool = engine.kv_cache_manager();
  const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  auto first_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  Sequence* first_sequence = first_request->sequences().front().get();
  ASSERT_TRUE(pool->allocate(first_sequence));
  first_sequence->kv_state().set_kv_cache_tokens_num(
      first_sequence->num_tokens());
  pool->publish_prefix(first_sequence);
  EXPECT_GT(pool->num_blocks_in_prefix_cache().front(), 0u);

  auto second_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  Sequence* second_sequence = second_request->sequences().front().get();
  ASSERT_TRUE(pool->allocate(second_sequence));
  EXPECT_GT(second_sequence->kv_state().shared_tokens_num(), 0u);
  EXPECT_EQ(second_sequence->kv_state().blocks(BlockType::KV).front().id(),
            first_sequence->kv_state().blocks(BlockType::KV).front().id());
  pool->deallocate(first_sequence);
  pool->deallocate(second_sequence);
}

TEST(ContinuousSchedulerTest, DecodeLinearKeepsIndependentInBatchState) {
  ScopedConfigValue<bool> global_prefix_cache(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<bool> in_batch_prefix_cache(
      KVCacheConfig::get_instance().enable_in_batch_prefix_cache(), true);
  ScopedConfigValue<bool> vmm_kvcache(
      KVCacheConfig::get_instance().enable_vmm_kvcache(), false);
  FakeEngine engine(32, 4, true, true, InstanceRole::DECODE);
  auto options = create_scheduler_options(16, 4, 0, 4, 1);
  options.instance_role(InstanceRole::DECODE).enable_disagg_pd(true);
  TestableContinuousScheduler scheduler(&engine, options);

  const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  auto first_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  auto second_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  ASSERT_TRUE(scheduler.add_request(first_request));
  ASSERT_TRUE(scheduler.add_request(second_request));
  auto batches = scheduler.prepare_batch();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 2u);
  Sequence* first_sequence = first_request->sequences().front().get();
  Sequence* second_sequence = second_request->sequences().front().get();
  ASSERT_GE(first_sequence->get_linear_state_slot_id(), 0);
  ASSERT_GE(second_sequence->get_linear_state_slot_id(), 0);
  EXPECT_NE(first_sequence->get_linear_state_slot_id(),
            second_sequence->get_linear_state_slot_id());
}

TEST(ContinuousSchedulerTest, DrainsInflightBatchBeforeRetryingBlockedQueue) {
  auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 4, 30000);
  PipelinePhaseEngine engine;
  auto options = create_scheduler_options(1024, 16, 0, 1024, 1);
  options.enable_schedule_overlap(true);
  TestableContinuousScheduler scheduler(&engine, options);
  scheduler.seed_pending_batch(request);

  scheduler.step(absl::Seconds(5));

  EXPECT_EQ(engine.kv_cache_manager()->empty_transfer_calls(), 1u);
  EXPECT_EQ(engine.calls, std::vector<std::string>{"consume"});
}

TEST(ContinuousSchedulerTest, CancelledOverlapRequestReleasesBeforeResult) {
  ScopedConfigValue<bool> overlap(
      SchedulerConfig::get_instance().enable_schedule_overlap(), true);
  for (const bool linear_state : {false, true}) {
    SCOPED_TRACE(linear_state);
    CancelledOverlapEngine engine(linear_state);
    auto options = create_scheduler_options(16, 4, 0, 4, 1);
    options.enable_schedule_overlap(true);
    TestableContinuousScheduler scheduler(&engine, options);
    auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 8, 32);
    request->state().enable_schedule_overlap = true;
    request->state().output_func = [](const RequestOutput&) { return true; };
    const size_t initial_free_blocks =
        engine.kv_cache_manager()->num_free_blocks().front();
    scheduler.add_request(request);
    scheduler.step(absl::ZeroDuration());
    Sequence* sequence = request->sequences().front().get();
    ASSERT_TRUE(sequence->has_any_blocks());
    ASSERT_EQ(engine.completed_batches(), 0u);
    const std::vector<int32_t> tokens(sequence->tokens());
    request->set_cancel();
    scheduler.step(absl::ZeroDuration());
    EXPECT_EQ(engine.completed_batches(), 1u);
    EXPECT_EQ(std::vector<int32_t>(sequence->tokens()), tokens);
    EXPECT_EQ(sequence->kv_cache_tokens_num(), 0u);
    EXPECT_EQ(engine.kv_cache_manager()->num_free_blocks().front(),
              initial_free_blocks);
    scheduler.wait_for_responses();
  }
}

TEST(ContinuousSchedulerTest,
     MixedSequenceCountsPreserveBatchesAcrossDecodeAndCancellation) {
  ScopedConfigValue<bool> prefix_cache(
      KVCacheConfig::get_instance().enable_prefix_cache(), false);
  for (bool enable_mix_batch : {false, true}) {
    SCOPED_TRACE(enable_mix_batch);
    SchedulerOptions options = create_scheduler_options(64, 16, 0, 64, 1);
    options.enable_mix_batch(enable_mix_batch);
    options.enable_chunked_prefill(true)
        .enable_schedule_overlap(false)
        .disable_log_stats(true);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/4);
    TestableContinuousScheduler scheduler(&engine, options);
    const std::vector<size_t> initial_free_blocks =
        engine.kv_cache_manager()->num_free_blocks();

    std::vector<std::shared_ptr<Request>> requests;
    requests.reserve(3);
    for (size_t width : {1u, 4u, 2u}) {
      requests.emplace_back(
          generate_request_with_best_of({1, 2, 3, 4},
                                        /*max_tokens=*/3,
                                        /*max_context_len=*/32,
                                        /*n=*/width,
                                        /*best_of=*/width));
      requests.back()->state().output_func = [](const RequestOutput&) {
        return true;
      };
      ASSERT_TRUE(scheduler.add_request(requests.back()));
    }

    for (int32_t round = 0; round < 3; ++round) {
      SCOPED_TRACE(round);
      BatchGroup batches = scheduler.prepare_batch();
      ASSERT_EQ(batches.size(), 1u);
      const size_t expected_size = round == 2 ? 3u : 7u;
      ASSERT_EQ(batches.front().size(), expected_size);
      const auto& budgets = batches.front().get_allowed_max_tokens();
      ASSERT_EQ(budgets.size(), expected_size);
      std::unordered_set<Sequence*> expected;
      expected.reserve(expected_size);
      for (const auto& request : requests) {
        if (request->cancelled()) {
          continue;
        }
        for (const auto& sequence : request->sequences()) {
          expected.insert(sequence.get());
        }
      }
      for (size_t i = 0; i < expected_size; ++i) {
        EXPECT_EQ(expected.erase(batches.front()[i]), 1u);
        EXPECT_EQ(budgets[i], round == 0 ? 4u : 1u);
      }
      EXPECT_TRUE(expected.empty());

      for (const auto& request : requests) {
        if (request->cancelled()) {
          continue;
        }
        for (const auto& sequence : request->sequences()) {
          sequence->kv_state().set_kv_cache_tokens_num(sequence->num_tokens());
          sequence->append_token(Token(/*id=*/1));
        }
      }
      if (round == 1) {
        requests[1]->set_cancel();
      }
    }
    BatchGroup batches = scheduler.prepare_batch();
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches.front().empty());
    scheduler.wait_for_responses();
    EXPECT_EQ(engine.kv_cache_manager()->num_free_blocks(),
              initial_free_blocks);
  }
}

TEST(ContinuousSchedulerTest,
     OverlapConsumesSubmittedStepsInOrderAndDrainsOnlyOnce) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  options.enable_schedule_overlap(true).disable_log_stats(true);
  PipelinePhaseEngine engine;
  TestableContinuousScheduler scheduler(&engine, options);
  auto first = generate_request_with_prompt_tokens({1, 2}, 16, 256);
  auto second = generate_request_with_prompt_tokens({3, 4}, 16, 256);

  ASSERT_TRUE(scheduler.add_request(first));
  scheduler.step(absl::ZeroDuration());
  EXPECT_EQ(engine.calls, (std::vector<std::string>{"step"}));

  first->set_cancel();
  ASSERT_TRUE(scheduler.add_request(second));
  scheduler.step(absl::ZeroDuration());
  ASSERT_EQ(engine.calls,
            (std::vector<std::string>{"step", "step", "consume"}));
  EXPECT_EQ(engine.collected_sequences[0],
            (std::vector<Sequence*>{first->sequences().front().get()}));

  second->set_cancel();
  scheduler.step(absl::ZeroDuration());
  ASSERT_EQ(engine.calls,
            (std::vector<std::string>{"step", "step", "consume", "consume"}));
  EXPECT_EQ(engine.collected_sequences[1],
            (std::vector<Sequence*>{second->sequences().front().get()}));
  scheduler.step(absl::ZeroDuration());
  EXPECT_EQ(engine.calls.size(), 4u);

  auto third = generate_request_with_prompt_tokens(
      /*prompt_tokens=*/{5, 6}, /*max_tokens=*/16, /*max_context_len=*/256);
  ASSERT_TRUE(scheduler.add_request(third));
  scheduler.step(absl::ZeroDuration());
  EXPECT_EQ(
      engine.calls,
      (std::vector<std::string>{"step", "step", "consume", "consume", "step"}));
  third->set_cancel();
  scheduler.step(absl::ZeroDuration());
  ASSERT_EQ(engine.collected_sequences.size(), 3u);
  EXPECT_EQ(engine.collected_sequences.back(),
            (std::vector<Sequence*>{third->sequences().front().get()}));
}

TEST(ContinuousSchedulerTest, OverlapRetainsRequestsUntilPendingStepCompletes) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  options.enable_schedule_overlap(/*value=*/true)
      .disable_log_stats(/*value=*/true)
      .enable_disagg_pd(/*value=*/true)
      .instance_role(/*value=*/InstanceRole::DECODE);
  PipelinePhaseEngine engine(/*enable_linear_attention=*/true,
                             /*num_blocks=*/128,
                             /*instance_role=*/InstanceRole::DECODE);
  TestableContinuousScheduler scheduler(&engine, options);
  auto* cache = engine.kv_cache_manager();
  const auto initial_free_blocks = cache->num_free_blocks();
  constexpr int32_t kMaxTokens = 16;
  constexpr int32_t kMaxContextLen = 256;
  auto request = generate_request_with_prompt_tokens(
      /*prompt_token_ids=*/{1, 2}, kMaxTokens, kMaxContextLen);
  const auto next_request = generate_request_with_prompt_tokens(
      /*prompt_token_ids=*/{3, 4}, kMaxTokens, kMaxContextLen);
  const std::weak_ptr<Request> weak_request = request;
  Sequence* sequence = request->sequences().front().get();
  Sequence* next_sequence = next_request->sequences().front().get();
  ASSERT_TRUE(scheduler.add_request(request));
  scheduler.step(absl::ZeroDuration());
  const Slice<Block> kv_blocks =
      sequence->kv_state().blocks(/*type=*/BlockType::KV);
  ASSERT_FALSE(kv_blocks.empty());
  const int32_t kv_id = kv_blocks.front().id();
  const int32_t linear_id = sequence->get_linear_state_slot_id();
  ASSERT_GE(linear_id, 0);
  engine.on_collect = [&](const BatchGroup& batches) {
    EXPECT_FALSE(weak_request.expired());
    EXPECT_EQ(batches.front()[0], sequence);
    ASSERT_TRUE(cache->allocate(next_sequence));
    EXPECT_NE(
        next_sequence->kv_state().blocks(/*type=*/BlockType::KV).front().id(),
        kv_id);
    EXPECT_NE(next_sequence->get_linear_state_slot_id(), linear_id);
  };

  request->set_cancel();
  request.reset();
  scheduler.step(absl::ZeroDuration());
  scheduler.wait_for_responses();
  EXPECT_TRUE(weak_request.expired());
  EXPECT_EQ(engine.calls, (std::vector<std::string>{"step", "consume"}));
  cache->deallocate(next_sequence);
  EXPECT_EQ(cache->num_free_blocks(), initial_free_blocks);

  options.priority_strategy(/*value=*/"priority");
  PipelinePhaseEngine pressure_engine(/*enable_linear_attention=*/false,
                                      /*num_blocks=*/4,
                                      /*instance_role=*/InstanceRole::DECODE);
  TestableContinuousScheduler pressure_scheduler(&pressure_engine, options);
  const auto make_decode_request = [&](const std::vector<int32_t>& prompt) {
    auto request =
        generate_request_with_prompt_tokens(prompt, kMaxTokens, kMaxContextLen);
    make_request_decode_ready(request);
    return request;
  };
  auto runnable = make_decode_request(/*prompt=*/{1});
  auto waiting = make_decode_request(/*prompt=*/{1, 2, 3});
  auto victim = make_decode_request(/*prompt=*/{3});
  runnable->state().scheduler_param.priority = RequestPriority::HIGH;
  victim->state().scheduler_param.priority = RequestPriority::LOW;
  ASSERT_TRUE(pressure_scheduler.add_request(runnable));
  ASSERT_TRUE(pressure_scheduler.add_request(waiting));
  ASSERT_TRUE(pressure_scheduler.add_request(victim));
  pressure_scheduler.step(absl::ZeroDuration());
  ASSERT_EQ(pressure_engine.kv_cache_manager()->num_free_blocks().front(), 0u);

  Sequence* waiting_sequence = waiting->sequences().front().get();
  waiting_sequence->kv_state().set_kv_cache_tokens_num(
      waiting_sequence->num_tokens());
  waiting_sequence->append_token(Token(/*id=*/4));
  pressure_scheduler.step(absl::ZeroDuration());
  ASSERT_EQ(pressure_engine.calls,
            (std::vector<std::string>{"step", "step", "consume", "consume"}));
  EXPECT_EQ(pressure_engine.collected_sequences.back(),
            (std::vector<Sequence*>{runnable->sequences().front().get()}));
  EXPECT_FALSE(victim->preempted());

  pressure_scheduler.step(absl::ZeroDuration());
  EXPECT_TRUE(victim->preempted());
  EXPECT_EQ(waiting_sequence->kv_state().num_blocks(/*type=*/BlockType::KV),
            2u);
}

TEST(ContinuousSchedulerTest, ShutdownDrainsForwardBeforeReleasingCacheLease) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  options.enable_schedule_overlap(true).disable_log_stats(true);
  PipelinePhaseEngine engine;
  auto request = generate_request_with_prompt_tokens({1, 2}, 16, 256);
  Sequence* sequence = request->sequences().front().get();
  ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
  const std::weak_ptr<KVCacheBlockLease> lease =
      sequence->retain_host_restore_blocks(
          {sequence->kv_state().blocks(BlockType::KV)[0]});
  bool alive_at_completion = false;
  engine.on_collect = [&](const BatchGroup&) {
    alive_at_completion = !lease.expired();
  };
  {
    TestableContinuousScheduler scheduler(&engine, options);
    ASSERT_TRUE(scheduler.add_request(request));
    scheduler.step(absl::ZeroDuration());
    sequence->reset();
    EXPECT_FALSE(lease.expired());
    EXPECT_EQ(engine.calls, (std::vector<std::string>{"step"}));
  }
  EXPECT_TRUE(alive_at_completion);
  EXPECT_TRUE(lease.expired());
  EXPECT_EQ(engine.calls, (std::vector<std::string>{"step", "consume"}));
  EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks().front(), 0u);
}

TEST(ContinuousSchedulerTest, CopyProfileUsesSchedulerModelId) {
  for (const bool known_model : {false, true}) {
    SCOPED_TRACE(known_model);
    ScopedConfigValue<std::string> global_model_id(
        ModelConfig::get_instance().model_id(),
        known_model ? "other-model" : "Qwen2-7B");
    SchedulerOptions options = create_scheduler_options(
        /*max_tokens_per_batch=*/64,
        /*max_seqs_per_batch=*/4,
        /*num_speculative_tokens=*/0,
        /*max_tokens_per_chunk_for_prefill=*/64,
        /*dp_size=*/1);
    options.model_id(known_model ? "/models/Qwen2-7B" : "other-model")
        .enable_graph(false)
        .instance_role(InstanceRole::DECODE)
        .enable_prefix_cache(false)
        .enable_in_batch_prefix_cache(false);
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/128);
    TestableContinuousScheduler scheduler(&engine, options);
    ProfileManager& profile_manager = scheduler.profile_manager_for_test();

    EXPECT_DOUBLE_EQ(profile_manager.predict_copy_blocks_time(2),
                     known_model ? 1.2 : 2.0);
    EXPECT_DOUBLE_EQ(profile_manager.predict_copy_blocks_time(
                         2, /*if_need_add_constant_term=*/false),
                     known_model ? 0.96 : 2.0);
    EXPECT_EQ(profile_manager.get_max_copy_block_num(/*latency_budget=*/1.5),
              known_model ? 2 : 1);
  }
}

TEST(ContinuousSchedulerTest, DecodeReservationUsesInstanceSpeculativeOptions) {
  struct TestCase {
    const char* algorithm;
    const char* global_algorithm;
    int32_t num_speculative_tokens;
    bool enable_overlap;
    uint32_t expected_token_budget;
  };
  const TestCase cases[] = {
      {"MTP", "Eagle3", 2, true, 6},
      {"mTp", "DFlash", 2, true, 6},
      {"Eagle3", "MTP", 2, true, 5},
      {"DFlash", "MTP", 2, true, 5},
      {"MTP", "Eagle3", 2, false, 3},
      {"Eagle3", "MTP", 2, false, 3},
      {"MTP", "Eagle3", 0, true, 1},
  };
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.algorithm);
    SCOPED_TRACE(test_case.num_speculative_tokens);
    SCOPED_TRACE(test_case.enable_overlap);
    ScopedConfigValue<std::string> global_algorithm(
        SpeculativeConfig::get_instance().speculative_algorithm(),
        test_case.global_algorithm);
    SchedulerOptions options = create_scheduler_options(
        /*max_tokens_per_batch=*/64,
        /*max_seqs_per_batch=*/4,
        test_case.num_speculative_tokens,
        /*max_tokens_per_chunk_for_prefill=*/64,
        /*dp_size=*/1);
    options.speculative_algorithm(test_case.algorithm)
        .enable_schedule_overlap(test_case.enable_overlap)
        .enable_mix_batch(false)
        .enable_prefix_cache(false)
        .enable_in_batch_prefix_cache(false);
    FakeEngine engine(/*num_blocks=*/32, /*block_size=*/1);
    TestableContinuousScheduler scheduler(&engine, options);
    auto request =
        generate_request_with_prompt_tokens({1, 2},
                                            /*max_tokens=*/16,
                                            /*max_context_len=*/64,
                                            test_case.enable_overlap);
    ASSERT_TRUE(engine.kv_cache_manager()->allocate(
        request->sequences().front().get()));
    make_request_decode_ready(request);
    ASSERT_TRUE(scheduler.add_request(request));

    BatchGroup batches = scheduler.prepare_batch();

    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches.front().size(), 1u);
    Sequence* sequence = request->sequences().front().get();
    EXPECT_EQ(batches.front()[0], sequence);
    EXPECT_EQ(batches.front().get_allowed_max_tokens(),
              (std::vector<uint32_t>{test_case.expected_token_budget}));
    EXPECT_EQ(sequence->kv_state().num_blocks(BlockType::KV),
              sequence->num_tokens() + test_case.expected_token_budget - 1);
  }
}

TEST(ContinuousSchedulerTest, SpeculativeOverlapSubmitsBeforeCollectingOutput) {
  for (const bool decode : {false, true}) {
    SCOPED_TRACE(decode);
    auto options = create_scheduler_options(64, 4, 2, 64, 1);
    options.enable_schedule_overlap(true);
    PipelinePhaseEngine engine;
    TestableContinuousScheduler scheduler(&engine, options);
    auto pending = generate_request_with_prompt_tokens({1, 2}, 16, 256);
    auto request = generate_request_with_prompt_tokens({3, 4}, 16, 256);
    if (decode) {
      make_request_decode_ready(request);
    }
    scheduler.seed_pending_batch(pending);
    ASSERT_TRUE(scheduler.add_request(request));
    scheduler.step(absl::ZeroDuration());
    EXPECT_EQ(engine.calls, (std::vector<std::string>{"step", "consume"}));
    EXPECT_FALSE(engine.step_observed_consumed);
  }
}

TEST(ContinuousSchedulerTest, EmptyOverlapOutputPreservesLatencyClock) {
  ScopedConfigValue<bool> chunked_prefill(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  for (int32_t num_speculative_tokens : {0, 3}) {
    SCOPED_TRACE(num_speculative_tokens);
    SchedulerOptions options =
        create_scheduler_options(32, 1, num_speculative_tokens, 2, 1);
    options.enable_chunked_prefill(true).enable_schedule_overlap(true);
    FakeEngine engine(/*num_blocks=*/16, /*block_size=*/4);
    TestableContinuousScheduler scheduler(&engine, options);
    std::shared_ptr<Request> request =
        generate_request_with_prompt_tokens({1, 2, 3, 4},
                                            /*max_tokens=*/8,
                                            /*max_context_len=*/32,
                                            /*enable_schedule_overlap=*/true);
    ASSERT_TRUE(scheduler.add_request(request));
    BatchGroup batches = scheduler.prepare_batch();
    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches.front().size(), 1u);
    Sequence* sequence = request->sequences().front().get();
    ASSERT_EQ(batches.front()[0], sequence);

    sequence->kv_state().set_kv_cache_tokens_num(2);
    ASSERT_TRUE(sequence->is_chunked_prefill_stage());
    // Preparing the final chunk advances shared KV state before the previous
    // chunk's output commits any real token.
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    sequence->append_token(Token(-1));
    ASSERT_EQ(sequence->stage(), SequenceStage::DECODE);
    ASSERT_EQ(sequence->generated_tokens_since_latency(), 0u);
    const absl::Time start = absl::Now() - absl::Seconds(10);
    request->state().arrival_time =
        std::chrono::steady_clock::now() - std::chrono::seconds(10);
    sequence->tbt_microseconds(start);
    const int64_t server_ttft_count =
        HISTOGRAM_server_time_to_first_token_latency_milliseconds.count();
    const int64_t ttft_count =
        HISTOGRAM_time_to_first_token_latency_milliseconds.count();
    const int64_t itl_count =
        HISTOGRAM_inter_token_latency_microseconds.count();
    const int64_t itl_ms_count =
        HISTOGRAM_inter_token_latency_milliseconds.count();

    // Process the running requests against the same shared state seen while
    // consuming a delayed overlap output.
    scheduler.process_batch_output_test();
    scheduler.process_batch_output_test();
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count);
    EXPECT_EQ(HISTOGRAM_time_to_first_token_latency_milliseconds.count(),
              ttft_count);
    EXPECT_EQ(HISTOGRAM_inter_token_latency_microseconds.count(), itl_count);
    EXPECT_EQ(HISTOGRAM_inter_token_latency_milliseconds.count(), itl_ms_count);
    EXPECT_DOUBLE_EQ(sequence->time_to_first_token_latency_seconds(), 0.0);
    EXPECT_EQ(sequence->tbt_microseconds(start + absl::Seconds(7)), 7000000);

    sequence->update_last_step_token(Token(10), /*token_offset=*/0);
    ASSERT_TRUE(sequence->is_first_token());
    ASSERT_EQ(sequence->generated_tokens_since_latency(), 1u);
    scheduler.process_batch_output_test();
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count + 1);
    EXPECT_EQ(HISTOGRAM_time_to_first_token_latency_milliseconds.count(),
              ttft_count + 1);
    EXPECT_EQ(HISTOGRAM_inter_token_latency_microseconds.count(), itl_count);
    EXPECT_GE(sequence->time_to_first_token_latency_seconds(), 3.0);
    EXPECT_EQ(sequence->generated_tokens_since_latency(), 0u);
    scheduler.process_batch_output_test();
    EXPECT_EQ(HISTOGRAM_time_to_first_token_latency_milliseconds.count(),
              ttft_count + 1);

    sequence->append_token(Token(-1));
    sequence->update_last_step_token(Token(11), /*token_offset=*/0);
    ASSERT_FALSE(sequence->is_first_token());
    scheduler.process_batch_output_test();
    EXPECT_EQ(HISTOGRAM_inter_token_latency_microseconds.count(),
              itl_count + 1);
    EXPECT_EQ(HISTOGRAM_inter_token_latency_milliseconds.count(),
              itl_ms_count + 1);
    scheduler.process_batch_output_test();
    EXPECT_EQ(HISTOGRAM_inter_token_latency_microseconds.count(),
              itl_count + 1);
    EXPECT_EQ(HISTOGRAM_inter_token_latency_milliseconds.count(),
              itl_ms_count + 1);
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count + 1);
  }
}

TEST(ContinuousSchedulerTest,
     AdmissionWithoutStoragePrefetchPropagatesFailureAndBoundsCapacity) {
  SchedulerOptions options = create_scheduler_options(32, 4, 0, 32, 1);
  options.request_queue_size(1);
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/4);
  engine.set_storage_prefetch_enabled(false);
  std::shared_ptr<Request> first = generate_request_with_prompt_tokens(
      {1, 2}, /*max_tokens=*/4, /*max_context_len=*/32);
  std::shared_ptr<Request> second = generate_request_with_prompt_tokens(
      {3, 4}, /*max_tokens=*/4, /*max_context_len=*/32);

  {
    RejectingReadyScheduler scheduler(&engine, options);
    EXPECT_FALSE(scheduler.add_request(first));
    EXPECT_FALSE(scheduler.has_pending_prefetch());
  }

  TestableContinuousScheduler scheduler(&engine, options);
  ASSERT_TRUE(scheduler.add_request(first));
  EXPECT_FALSE(scheduler.add_request(second));
  EXPECT_EQ(scheduler.scheduler_queue_size(), 1u);
  EXPECT_FALSE(scheduler.has_pending_prefetch());
  EXPECT_EQ(engine.prefetch_calls(), 0u);
}

TEST(ContinuousSchedulerTest,
     DisabledStoragePrefetchSkipsManagerCallsThroughoutLifecycle) {
  FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
  engine.set_storage_prefetch_enabled(false);
  SchedulerOptions options =
      create_scheduler_options(/*max_tokens_per_batch=*/64,
                               /*max_seqs_per_batch=*/4,
                               /*num_speculative_tokens=*/0,
                               /*max_tokens_per_chunk_for_prefill=*/64,
                               /*dp_size=*/1);
  auto request = generate_request_with_prompt_tokens(
      /*prompt_token_ids=*/{1, 2}, /*max_tokens=*/4, /*max_context_len=*/30000);

  {
    TestableContinuousScheduler scheduler(&engine, options);
    EXPECT_EQ(engine.prefetch_pipeline_calls(), 0u);
    for (int32_t iteration = 0; iteration < 3; ++iteration) {
      BatchGroup batches = scheduler.prepare_batch();
      ASSERT_EQ(batches.size(), 1u);
      EXPECT_TRUE(batches.front().empty());
    }

    ASSERT_TRUE(scheduler.add_request(request));
    EXPECT_EQ(scheduler.scheduler_queue_size(), 1u);
    EXPECT_FALSE(scheduler.has_pending_prefetch());
    BatchGroup batches = scheduler.prepare_batch();
    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches.front().size(), 1u);
    EXPECT_EQ(batches.front()[0], request->sequences().front().get());
    EXPECT_EQ(engine.prefetch_pipeline_calls(), 0u);
  }

  EXPECT_EQ(engine.prefetch_pipeline_calls(), 0u);
}

TEST(ContinuousSchedulerTest, HostCopiesDrainWithoutPendingStorageAdmissions) {
  for (const bool storage_enabled : {false, true}) {
    SCOPED_TRACE(storage_enabled);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
    engine.set_storage_prefetch_enabled(storage_enabled);
    engine.set_host_cache_enabled(true);
    SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
    TestableContinuousScheduler scheduler(&engine, options);
    engine.set_pending_async_release(true);
    const uint64_t generation = scheduler.wakeup_generation();
    engine.complete_host_copy();
    EXPECT_GT(scheduler.wakeup_generation(), generation);
    EXPECT_TRUE(engine.kv_cache_manager()->has_pending_async_block_release());
    const BatchGroup batches = scheduler.prepare_batch();
    EXPECT_TRUE(batches.front().empty());
    EXPECT_FALSE(engine.kv_cache_manager()->has_pending_async_block_release());
    EXPECT_EQ(engine.prefetch_calls(), 0u);
  }
}

TEST(ContinuousSchedulerTest,
     AdmissionRejectsMultipleCandidatesForLinearModels) {
  for (const bool linear_state : {false, true}) {
    for (size_t best_of : {1u, 2u}) {
      SCOPED_TRACE(::testing::Message() << "linear_state=" << linear_state
                                        << ", best_of=" << best_of);
      FakeEngine engine(32, 4, false, linear_state);
      auto options = create_scheduler_options(16, 4, 0, 4, 1);
      TestableContinuousScheduler scheduler(&engine, options);
      auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 8, 32);

      request->state().best_of = best_of;
      int32_t callback_count = 0;
      std::optional<Status> callback_status;
      request->state().output_func = [&](const RequestOutput& output) {
        ++callback_count;
        callback_status = output.status;
        return true;
      };
      const size_t free_blocks =
          engine.kv_cache_manager()->num_free_blocks().front();
      EXPECT_TRUE(scheduler.add_request(request));
      scheduler.drain_prefetch_for_test();
      scheduler.wait_for_responses();
      if (linear_state && best_of > 1) {
        EXPECT_EQ(callback_count, 1);
        ASSERT_TRUE(callback_status.has_value());
        EXPECT_EQ(callback_status->code(), StatusCode::INVALID_ARGUMENT);
        EXPECT_EQ(callback_status->message(),
                  "best_of > 1 is not supported with LINEAR "
                  "attention.");
        EXPECT_EQ(scheduler.scheduler_queue_size(), 0u);
        EXPECT_EQ(engine.prefetch_calls(), 0u);
      } else {
        EXPECT_EQ(callback_count, 0);
        EXPECT_EQ(scheduler.scheduler_queue_size(), 1u);
        EXPECT_EQ(engine.prefetch_calls(), 1u);
      }
      EXPECT_EQ(engine.kv_cache_manager()->num_free_blocks().front(),
                free_blocks);
      EXPECT_FALSE(request->sequences().front()->has_any_blocks());
      EXPECT_LT(request->sequences().front()->get_linear_state_slot_id(), 0);
    }
  }
}

TEST(ContinuousSchedulerTest,
     ShutdownRetiresIssuedStorePrefetchBeforeAdmissionOwner) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), options);
  std::shared_ptr<Request> request =
      generate_request({8},
                       {4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000)[0];
  ASSERT_TRUE(scheduler->add_request(request));
  BatchGroup batches = scheduler->prepare_batch();
  ASSERT_EQ(engine->prefetch_calls(), 1u);
  EXPECT_TRUE(scheduler->has_pending_prefetch());
  scheduler.reset();
  EXPECT_TRUE(request->cancelled());
}

TEST(ContinuousSchedulerTest, PrefetchCompletesBeforeSchedulerQueueAdmission) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), options);
  std::shared_ptr<Request> request =
      generate_request({8},
                       {4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000)[0];

  ASSERT_TRUE(scheduler->add_request(request));
  EXPECT_EQ(engine->prefetch_calls(), 0u);
  EXPECT_TRUE(scheduler->has_pending_prefetch());
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);

  BatchGroup batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_EQ(engine->prefetch_calls(), 1u);
  EXPECT_TRUE(scheduler->has_pending_prefetch());
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);

  engine->set_prefetch_ready(true);
  batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], request->sequences().front().get());
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
  EXPECT_FALSE(scheduler->has_pending_prefetch());
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
}

TEST(ContinuousSchedulerTest, RequestAdmissionPreservesNotificationBeforeWait) {
  for (bool storage_prefetch : {false, true}) {
    SCOPED_TRACE(storage_prefetch);
    SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
    engine.set_storage_prefetch_enabled(storage_prefetch);
    TestableContinuousScheduler scheduler(&engine, options);
    const uint64_t observed_generation = scheduler.wakeup_generation();

    auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
    ASSERT_TRUE(scheduler.add_request(request));

    // A busy scheduler skips notify_one(), but generation preserves the event
    // across the transition into waiting. No timeout polling runs here.
    EXPECT_TRUE(scheduler.wait_for_wakeup(observed_generation));
    EXPECT_EQ(scheduler.has_pending_prefetch(), storage_prefetch);
    EXPECT_EQ(scheduler.scheduler_queue_size(), storage_prefetch ? 0u : 1u);
  }
}

TEST(ContinuousSchedulerTest, RequestAdmissionWakesBlockedWaiter) {
  for (bool storage_prefetch : {false, true}) {
    SCOPED_TRACE(storage_prefetch);
    SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
    engine.set_storage_prefetch_enabled(storage_prefetch);
    TestableContinuousScheduler scheduler(&engine, options);
    const uint64_t observed_generation = scheduler.wakeup_generation();
    auto awakened =
        std::async(std::launch::async, [&scheduler, observed_generation] {
          return scheduler.wait_for_wakeup(observed_generation);
        });
    ASSERT_TRUE(scheduler.wait_until_armed());

    auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
    ASSERT_TRUE(scheduler.add_request(request));
    EXPECT_EQ(awakened.wait_for(std::chrono::seconds(1)),
              std::future_status::ready);
    EXPECT_TRUE(awakened.get());
  }
}

TEST(ContinuousSchedulerTest,
     PrefetchAdmissionBatchesWakeupsWhileEarlierRequestsAreInFlight) {
  SchedulerOptions options =
      create_scheduler_options(/*max_tokens_per_batch=*/64,
                               /*max_seqs_per_batch=*/4,
                               /*num_speculative_tokens=*/0,
                               /*max_tokens_per_chunk_for_prefill=*/64,
                               /*dp_size=*/1);
  FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
  engine.set_prefetch_ready(false);
  TestableContinuousScheduler scheduler(&engine, options);
  auto requests = generate_request(/*prompt_lens=*/{8, 8, 8},
                                   /*max_tokens=*/{4, 4, 4},
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   /*max_context_len=*/30000);
  const uint64_t initial_generation = scheduler.wakeup_generation();

  ASSERT_TRUE(scheduler.add_request(requests[0]));
  ASSERT_TRUE(scheduler.add_request(requests[1]));
  EXPECT_EQ(scheduler.wakeup_generation(), initial_generation + 1);
  scheduler.drain_prefetch_for_test();
  EXPECT_EQ(engine.prefetch_calls(), 2u);
  EXPECT_EQ(scheduler.scheduler_queue_size(), 0u);

  // A new batch must wake the scheduler even while earlier prefetches wait.
  const uint64_t observed_generation = scheduler.wakeup_generation();
  auto awakened =
      std::async(std::launch::async, [&scheduler, observed_generation] {
        return scheduler.wait_for_wakeup(observed_generation);
      });
  ASSERT_TRUE(scheduler.wait_until_armed());
  EXPECT_TRUE(scheduler.add_request(requests[2]));
  EXPECT_EQ(awakened.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  EXPECT_TRUE(awakened.get());
  scheduler.drain_prefetch_for_test();
  EXPECT_EQ(engine.prefetch_calls(), 3u);

  engine.set_prefetch_ready(true);
  scheduler.drain_prefetch_for_test();
  EXPECT_FALSE(scheduler.has_pending_prefetch());
  EXPECT_EQ(scheduler.scheduler_queue_size(), 3u);
}

TEST(ContinuousSchedulerTest, RejectedAdmissionDoesNotNotifyScheduler) {
  for (bool storage_prefetch : {false, true}) {
    SCOPED_TRACE(storage_prefetch);
    SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
    options.request_queue_size(1);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
    engine.set_storage_prefetch_enabled(storage_prefetch);
    TestableContinuousScheduler scheduler(&engine, options);
    auto admitted = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
    ASSERT_TRUE(scheduler.add_request(admitted));
    const uint64_t observed_generation = scheduler.wakeup_generation();

    auto rejected = generate_request_with_prompt_tokens({3, 4}, 4, 30000);
    EXPECT_FALSE(scheduler.add_request(rejected));
    EXPECT_EQ(scheduler.wakeup_generation(), observed_generation);
  }
}

TEST(ContinuousSchedulerTest, RejectedStreamWakesBlockedWaiter) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
  TestableContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
  request->state().stream = true;
  request->state().output_func = [](const RequestOutput&) { return false; };
  make_request_decode_ready(request);
  const uint64_t observed_generation = scheduler.wakeup_generation();
  auto awakened =
      std::async(std::launch::async, [&scheduler, observed_generation] {
        return scheduler.wait_for_wakeup(observed_generation);
      });
  ASSERT_TRUE(scheduler.wait_until_armed());

  scheduler.reject_stream(request);

  EXPECT_EQ(awakened.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  EXPECT_TRUE(awakened.get());
  EXPECT_FALSE(request->cancelled());
  (void)scheduler.schedule_request(absl::ZeroDuration());
  EXPECT_TRUE(request->cancelled());
}

TEST(ContinuousSchedulerTest,
     PrefetchCompletionIsFoundBySchedulerTimeoutFallback) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  TestableContinuousScheduler scheduler(engine.get(), options);

  auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
  ASSERT_TRUE(scheduler.add_request(request));
  BatchGroup initial_batch = scheduler.prepare_batch();
  ASSERT_EQ(initial_batch.size(), 1u);
  ASSERT_TRUE(initial_batch.front().empty());
  ASSERT_EQ(engine->prefetch_calls(), 1u);

  auto scheduled = std::async(std::launch::async, [&scheduler] {
    return scheduler.schedule_request(absl::Seconds(1));
  });
  ASSERT_TRUE(scheduler.wait_until_armed());
  engine->set_prefetch_ready(true);

  ASSERT_EQ(scheduled.wait_for(std::chrono::milliseconds(100)),
            std::future_status::ready);
  BatchGroup batch = scheduled.get();
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch.front().size(), 1u);
  EXPECT_EQ(batch.front()[0], request->sequences().front().get());
}

TEST(ContinuousSchedulerTest,
     DecodeReportsMissingImageCacheBeforeLocalPrefill) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
  TestableContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 4, 30000);
  request->sequences().front()->mutable_mm_data().mark_spans_only();
  std::optional<Status> failure;
  request->state().output_func = [&](const RequestOutput& output) {
    failure = output.status;
    return true;
  };
  scheduler.enqueue_decode_restore(request);
  auto batch = scheduler.schedule_request(absl::ZeroDuration());
  scheduler.wait_for_responses();
  ASSERT_EQ(batch.size(), 1u);
  EXPECT_TRUE(batch.front().empty());
  ASSERT_TRUE(failure.has_value());
  EXPECT_EQ(failure->code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_NE(failure->message().find("image prompt KV"), std::string::npos);
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
}

TEST(ContinuousSchedulerTest, DecodeResumesAfterRestoringImagePromptCache) {
  ScopedConfigValue<bool> vmm(
      KVCacheConfig::get_instance().enable_vmm_kvcache(), false);
  FakeEngine engine(32, 4, true, false, InstanceRole::DECODE);
  auto options = create_scheduler_options(64, 4, 0, 64, 1);
  options.instance_role(InstanceRole::DECODE)
      .enable_disagg_pd(true)
      .enable_prefix_cache(true);
  TestableContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 4, 32);
  Sequence* sequence = request->sequences().front().get();
  sequence->mutable_mm_data().mark_spans_only();
  auto* pool = engine.kv_cache_manager();
  ASSERT_TRUE(pool->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_tokens());
  sequence->append_token(Token(42));
  pool->deallocate(sequence);
  ASSERT_EQ(sequence->kv_cache_tokens_num(), 0u);

  scheduler.enqueue_decode_restore(request);
  const auto batch = scheduler.schedule_request(absl::ZeroDuration());
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch.front().size(), 1u);
  EXPECT_EQ(batch.front()[0], sequence);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), sequence->num_prompt_tokens());
  EXPECT_EQ(scheduler.get_running_sequences_budgets(),
            (std::vector<size_t>{1}));
}

TEST(ContinuousSchedulerTest, ResourceBlockedQueueRespectsSchedulingTimeout) {
  for (const absl::Duration timeout :
       {absl::ZeroDuration(), absl::Milliseconds(5)}) {
    SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
    engine.set_pending_async_release(true);
    TestableContinuousScheduler scheduler(&engine, options);
    auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
    scheduler.enqueue_decode_restore(request);

    auto scheduled = std::async(std::launch::async, [&scheduler, timeout] {
      return scheduler.schedule_request(timeout);
    });
    const std::future_status status =
        scheduled.wait_for(std::chrono::seconds(1));
    // Ensure a timeout regression fails without leaving the worker spinning.
    scheduler.stop_scheduling();
    EXPECT_EQ(status, std::future_status::ready);
    BatchGroup batch = scheduled.get();
    ASSERT_EQ(batch.size(), 1u);
    EXPECT_TRUE(batch.front().empty());
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 1u);
  }
}

TEST(ContinuousSchedulerTest, DecodeRestoreUsesCacheManagerVirtualMemoryMode) {
  for (const bool uses_virtual_memory : {false, true}) {
    SCOPED_TRACE(uses_virtual_memory);
    ScopedConfigValue<bool> global_vmm(
        KVCacheConfig::get_instance().enable_vmm_kvcache(),
        !uses_virtual_memory);
    SchedulerOptions options = create_scheduler_options(
        /*max_tokens_per_batch=*/64,
        /*max_seqs_per_batch=*/4,
        /*num_speculative_tokens=*/0,
        /*max_tokens_per_chunk_for_prefill=*/64,
        /*dp_size=*/1);
    options.instance_role(InstanceRole::DECODE)
        .enable_prefix_cache(false)
        .enable_in_batch_prefix_cache(false);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
    engine.set_uses_virtual_memory(uses_virtual_memory);
    TestableContinuousScheduler scheduler(&engine, options);
    auto pending = generate_request_with_prompt_tokens(
        {3, 4}, /*max_tokens=*/4, /*max_context_len=*/32);
    scheduler.seed_pending_batch(pending);
    auto waiting = generate_request_with_prompt_tokens(
        {1, 2}, /*max_tokens=*/4, /*max_context_len=*/32);
    scheduler.enqueue_decode_restore(waiting);

    BatchGroup batch = scheduler.prepare_batch();

    ASSERT_EQ(batch.size(), 1u);
    if (uses_virtual_memory) {
      EXPECT_TRUE(batch.front().empty());
      EXPECT_EQ(scheduler.get_waiting_requests_num(), 1u);
    } else {
      ASSERT_EQ(batch.front().size(), 1u);
      EXPECT_EQ(batch.front()[0], waiting->sequences().front().get());
      EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
      EXPECT_EQ(scheduler.get_running_sequences_budgets(),
                (std::vector<size_t>{2}));
    }
  }
}

TEST(ContinuousSchedulerTest, ResourceBlockedQueueWaitsForWakeup) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
  engine.set_pending_async_release(true);
  TestableContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
  scheduler.enqueue_decode_restore(request);

  auto scheduled = std::async(std::launch::async, [&scheduler] {
    return scheduler.schedule_request(absl::Seconds(5));
  });
  const bool waiting = scheduler.wait_until_armed();
  scheduler.stop_scheduling();

  EXPECT_TRUE(waiting);
  BatchGroup batch = scheduled.get();
  ASSERT_EQ(batch.size(), 1u);
  EXPECT_TRUE(batch.front().empty());
}

TEST(ContinuousSchedulerTest,
     ResourceBlockedQueueResumesWithoutCompletionNotification) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
  engine.set_pending_async_release(true);
  TestableContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
  scheduler.enqueue_decode_restore(request);

  auto scheduled = std::async(std::launch::async, [&scheduler] {
    return scheduler.schedule_request(absl::Seconds(5));
  });
  const bool waiting = scheduler.wait_until_armed();
  engine.set_pending_async_release(false);
  const std::future_status status = scheduled.wait_for(std::chrono::seconds(1));
  scheduler.stop_scheduling();

  EXPECT_TRUE(waiting);
  ASSERT_EQ(status, std::future_status::ready);
  BatchGroup batch = scheduled.get();
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch.front().size(), 1u);
  EXPECT_EQ(batch.front()[0], request->sequences().front().get());
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
}

TEST(ContinuousSchedulerTest,
     CancelledPendingPrefetchReleasesAdmissionWithoutEnqueue) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), options);
  std::shared_ptr<Request> request =
      generate_request({8},
                       {4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000)[0];

  ASSERT_TRUE(scheduler->add_request(request));
  ASSERT_EQ(scheduler->get_waiting_requests_num(), 1u);
  request->set_cancel();

  BatchGroup batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_EQ(engine->prefetch_calls(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);

  engine->set_prefetch_ready(true);
  batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  ASSERT_TRUE(scheduler->add_request(request));
  EXPECT_TRUE(scheduler->has_pending_prefetch());
  scheduler.reset();
  EXPECT_EQ(engine->prefetch_calls(), 0u);
}

TEST(ContinuousSchedulerTest, QueueCapacityRejectsBeforePrefetchStarts) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  options.request_queue_size(1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), options);
  std::vector<std::shared_ptr<Request>> requests =
      generate_request({8, 8},
                       {4, 4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000);

  ASSERT_TRUE(scheduler->add_request(requests[0]));
  EXPECT_EQ(engine->prefetch_calls(), 0u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);

  EXPECT_FALSE(scheduler->add_request(requests[1]));
  EXPECT_EQ(engine->prefetch_calls(), 0u);
  scheduler->prepare_batch();
  EXPECT_EQ(engine->prefetch_calls(), 1u);
  engine->set_prefetch_ready(true);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);
  scheduler->prepare_batch();
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
}

TEST(ContinuousSchedulerTest,
     CompletedPrefetchEntersSchedulerOnlyOnOwnerThread) {
  SchedulerOptions options = create_scheduler_options(64, 4, 0, 64, 1);
  options.request_queue_size(1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), options);
  std::vector<std::shared_ptr<Request>> requests =
      generate_request({8, 8},
                       {4, 4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000);

  ASSERT_TRUE(scheduler->add_request(requests[0]));
  scheduler->prepare_batch();
  EXPECT_EQ(engine->prefetch_calls(), 1u);

  std::thread worker([&engine] { engine->set_prefetch_ready(true); });
  worker.join();
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);

  BatchGroup batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], requests[0]->sequences().front().get());
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
}

TEST(ContinuousSchedulerFactoryTest, ChunkedPrefillCreatesContinuousScheduler) {
  SchedulerOptions opt = create_scheduler_options(10000, 256, 0, 1024, 1);
  opt.enable_chunked_prefill() = true;

  auto engine = std::make_unique<FakeEngine>(32, 32);
  auto scheduler =
      create_continuous_scheduler(engine.get(),
                                  opt,
                                  /*distributed_worker_manager=*/nullptr,
                                  /*model_residency_coordinator=*/nullptr);

  // All non-PD paths now create ContinuousScheduler with BatchMode routing.
  EXPECT_NE(dynamic_cast<ContinuousScheduler<FakeEngine>*>(scheduler.get()),
            nullptr);
}

TEST(ContinuousSchedulerFactoryTest,
     ChunkedPrefillWithSPAndSpeculativeCreatesContinuousScheduler) {
  SchedulerOptions opt = create_scheduler_options(10000, 256, 4, 1024, 1);
  opt.enable_chunked_prefill() = true;

  auto engine = std::make_unique<FakeEngine>(32, 32);
  auto scheduler =
      create_continuous_scheduler(engine.get(),
                                  opt,
                                  /*distributed_worker_manager=*/nullptr,
                                  /*model_residency_coordinator=*/nullptr);

  // All non-PD paths now create ContinuousScheduler with BatchMode routing.
  EXPECT_NE(dynamic_cast<ContinuousScheduler<FakeEngine>*>(scheduler.get()),
            nullptr);
}

TEST(ContinuousSchedulerFactoryTest,
     ChunkedPrefillWithSPDoesNotBuildMixedBatch) {
  SchedulerOptions opt = create_scheduler_options(8, 8, 0, 4, 1);
  opt.enable_chunked_prefill() = true;
  opt.cp_size() = 2;  // CP > 1 forces exclusive batch (no mix)

  auto engine = std::make_unique<FakeEngine>(32, 32);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
  ASSERT_NE(scheduler.get(), nullptr);

  auto requests = generate_request(
      {2, 10}, {8, 8}, std::nullopt, std::nullopt, std::nullopt, 30000);
  for (auto& req : requests) {
    scheduler->add_request(req);
  }

  auto batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1);
  ASSERT_EQ(batches[0].size(), 2);
  const auto& allowed_max_tokens = batches[0].get_allowed_max_tokens();
  ASSERT_EQ(allowed_max_tokens.size(), 2);

  make_request_decode_ready(requests[0]);
  set_chunk_kv(requests[1], allowed_max_tokens[1]);

  batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1);
  ASSERT_EQ(batches[0].size(), 1);

  const auto forward_input = batches[0].prepare_forward_input(ModelArgs());
  EXPECT_TRUE(
      forward_input.input_params.meta.batch_forward_type.is_chunked_prefill());
  EXPECT_FALSE(forward_input.input_params.meta.batch_forward_type.is_mixed());
  EXPECT_EQ(forward_input.input_params.meta.num_sequences, 1);
  EXPECT_EQ(batches[0].get_allowed_max_tokens()[0],
            opt.max_tokens_per_chunk_for_prefill());
}

TEST(KVCacheManagerTest, AllocateFailureRollsBackSharedPrefixBlocks) {
  auto engine = std::make_unique<FakeEngine>(3, 4, true);
  KVCacheManager* kv_cache_manager = engine->kv_cache_manager();

  auto cached_request =
      generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
  auto failed_request = generate_request_with_prompt_tokens(
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 1, 30000);
  auto later_request =
      generate_request_with_prompt_tokens({20, 21, 22, 23}, 1, 30000);

  auto* cached_sequence = cached_request->sequences()[0].get();
  ASSERT_TRUE(kv_cache_manager->allocate(cached_sequence,
                                         cached_sequence->num_tokens()));
  cached_sequence->kv_state().set_kv_cache_tokens_num(
      cached_sequence->num_tokens());
  kv_cache_manager->deallocate(cached_sequence);

  const size_t free_blocks_before_failure =
      util::max(kv_cache_manager->num_free_blocks());
  const size_t used_blocks_before_failure =
      util::min(kv_cache_manager->num_used_blocks());
  EXPECT_EQ(free_blocks_before_failure, 0);

  auto* failed_sequence = failed_request->sequences()[0].get();
  EXPECT_FALSE(kv_cache_manager->allocate(failed_sequence,
                                          failed_sequence->num_tokens()));
  EXPECT_EQ(failed_sequence->kv_state().num_blocks(BlockType::KV), 0);
  EXPECT_EQ(failed_sequence->kv_state().shared_blocks_num(BlockType::KV), 0);
  EXPECT_EQ(util::max(kv_cache_manager->num_free_blocks()),
            free_blocks_before_failure);
  EXPECT_EQ(util::min(kv_cache_manager->num_used_blocks()),
            used_blocks_before_failure);

  auto* later_sequence = later_request->sequences()[0].get();
  EXPECT_TRUE(
      kv_cache_manager->allocate(later_sequence, later_sequence->num_tokens()));
  EXPECT_EQ(later_sequence->kv_state().num_blocks(BlockType::KV), 1);

  (void)engine.release();
}

TEST(ContinuousSchedulerTest,
     BlockExhaustionDefersRequestAfterCurrentBatchHasWork) {
  auto engine = std::make_unique<FakeEngine>(
      /*num_blocks=*/4, /*block_size=*/4);
  SchedulerOptions options =
      create_scheduler_options(/*max_tokens_per_batch=*/16,
                               /*max_seqs_per_batch=*/2,
                               /*num_speculative_tokens=*/0,
                               /*max_tokens_per_chunk_for_prefill=*/8,
                               /*dp_size=*/1);
  options.prefill_scheduling_memory_usage_threshold(2.0);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), options);

  auto scheduled_request =
      generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
  auto deferred_request = generate_request_with_prompt_tokens(
      {9, 10, 11, 12, 13, 14, 15, 16}, 1, 30000);
  ASSERT_TRUE(scheduler->add_request(scheduled_request));
  ASSERT_TRUE(scheduler->add_request(deferred_request));

  BatchGroup batches = scheduler->prepare_batch();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], scheduled_request->sequences()[0].get());
  EXPECT_EQ(scheduler->get_running_requests().size(), 1u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);
  EXPECT_FALSE(deferred_request->finished());
  EXPECT_EQ(
      deferred_request->sequences()[0]->kv_state().num_blocks(BlockType::KV),
      0u);

  (void)engine.release();
}

TEST(ContinuousSchedulerTest,
     PDDecodeBestOfNExpandsAndSharesPromptViaPrefixCache) {
  SchedulerOptions opt = create_scheduler_options(1024, 16, 0, 1024, 1);
  auto engine =
      std::make_unique<FakeEngine>(32, 4, /*enable_prefix_cache=*/true);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
  KVCacheManager* kv_cache_manager = engine->kv_cache_manager();

  constexpr size_t kBestOf = 4;
  constexpr size_t kN = 2;
  auto request = generate_request_with_best_of({1, 2, 3, 4, 5, 6, 7, 8},
                                               /*max_tokens=*/4,
                                               /*max_context_len=*/30000,
                                               kN,
                                               kBestOf);

  Sequence* seq0 = request->sequences()[0].get();
  ASSERT_TRUE(kv_cache_manager->allocate(seq0));
  seq0->kv_state().set_kv_cache_tokens_num(seq0->num_prompt_tokens());
  Token first(42);
  seq0->append_token(first);

  scheduler->add_request(request);

  auto batch = scheduler->prepare_batch();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(request->sequences().size(), kBestOf);
  EXPECT_EQ(batch[0].size(), kBestOf);

  for (size_t i = 1; i < kBestOf; ++i) {
    EXPECT_GT(
        request->sequences()[i]->kv_state().shared_blocks_num(BlockType::KV),
        0u)
        << "expanded seq " << i
        << " should reuse seq[0] prompt blocks via prefix cache";
  }

  scheduler.reset();
  (void)engine.release();
}

TEST(ContinuousSchedulerTest, PDDecodeBestOfOneSkipsExpansionAndShares) {
  // Sanity check: best_of==n==1 should not trigger any expansion, and the
  // request should still flow through the PD-decode short-circuit.
  auto request = generate_request_with_best_of({1, 2, 3, 4, 5, 6, 7, 8},
                                               /*max_tokens=*/4,
                                               /*max_context_len=*/30000,
                                               /*n=*/1,
                                               /*best_of=*/1);
  Sequence* seq0 = request->sequences()[0].get();

  SchedulerOptions opt = create_scheduler_options(1024, 16, 0, 1024, 1);
  // Prefix cache is not under test here; disabling it avoids teardown putting
  // blocks into the prefix-cache table instead of the free list.
  auto engine =
      std::make_unique<FakeEngine>(32, 4, /*enable_prefix_cache=*/false);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
  KVCacheManager* kv_cache_manager = engine->kv_cache_manager();

  ASSERT_TRUE(kv_cache_manager->allocate(seq0));
  seq0->kv_state().set_kv_cache_tokens_num(seq0->num_prompt_tokens());
  Token first(42);
  seq0->append_token(first);

  scheduler->add_request(request);

  auto batch = scheduler->prepare_batch();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(request->sequences().size(), 1u);
  EXPECT_EQ(batch[0].size(), 1u);

  // prepare_batch may allocate extra decode blocks; release them before engine
  // teardown (BlockManagerImpl checks all blocks are on the free list).
  kv_cache_manager->deallocate_without_cache(seq0);
  (void)engine.release();
}

TEST(ContinuousSchedulerTest, RejectedStreamCancelsAtSchedulingBoundary) {
  RateLimiter rate_limiter(/*max_concurrent_requests=*/1);
  ASSERT_TRUE(rate_limiter.acquire().ok());
  SchedulerOptions opt = create_scheduler_options(1024, 16, 0, 1024, 1);
  opt.enable_schedule_overlap() = false;
  auto engine = std::make_unique<FakeEngine>(32, 4);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
  KVCacheManager* kv_cache_manager = engine->kv_cache_manager();
  const size_t initial_free_blocks =
      util::max(kv_cache_manager->num_free_blocks());

  auto request = generate_request_with_prompt_tokens(
      {1, 2, 3, 4}, 4, 30000, /*enable_schedule_overlap=*/false, &rate_limiter);
  request->state().stream = true;
  request->state().output_func = [](const RequestOutput&) { return false; };
  make_request_decode_ready(request);
  scheduler->add_request(request);

  BatchGroup batch = scheduler->prepare_batch();
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch[0].size(), 1u);
  EXPECT_LT(util::max(kv_cache_manager->num_free_blocks()),
            initial_free_blocks);

  scheduler->reject_stream(request);

  EXPECT_FALSE(request->cancelled());

  scheduler->step(absl::ZeroDuration());

  EXPECT_TRUE(request->cancelled());
  EXPECT_TRUE(scheduler->get_running_requests().empty());
  EXPECT_EQ(util::max(kv_cache_manager->num_free_blocks()),
            initial_free_blocks);

  scheduler->reject_stream(request);
  scheduler->step(absl::ZeroDuration());

  EXPECT_TRUE(request->cancelled());
  EXPECT_TRUE(scheduler->get_running_requests().empty());
  EXPECT_EQ(util::max(kv_cache_manager->num_free_blocks()),
            initial_free_blocks);
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);
  batch = BatchGroup();
  request.reset();
  scheduler->wait_for_responses();
  scheduler.reset();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
  ASSERT_TRUE(rate_limiter.acquire().ok());
  rate_limiter.decrease_one_request();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
}

TEST(ContinuousSchedulerTest, FailedStreamReturnsStatusExactlyOnce) {
  RateLimiter rate_limiter(/*max_concurrent_requests=*/1);
  ASSERT_TRUE(rate_limiter.acquire().ok());
  SchedulerOptions opt = create_scheduler_options(1024, 16, 0, 1024, 1);
  opt.enable_schedule_overlap() = false;
  auto engine = std::make_unique<FakeEngine>(32, 4);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
  auto request = generate_request_with_prompt_tokens(
      {1, 2, 3, 4}, 4, 30000, /*enable_schedule_overlap=*/false, &rate_limiter);
  request->state().stream = true;
  make_request_decode_ready(request);
  scheduler->add_request(request);

  int32_t callback_count = 0;
  std::optional<Status> callback_status;
  request->state().output_func = [&](const RequestOutput& output) {
    ++callback_count;
    callback_status = output.status;
    return true;
  };
  BatchGroup batch = scheduler->prepare_batch();
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch[0].size(), 1u);

  request->sequences()[0]->fail(
      Status(StatusCode::UNKNOWN, "json_object row mismatch"));
  scheduler->process_batch_output_test();
  scheduler->wait_for_responses();
  EXPECT_EQ(callback_count, 0);

  (void)scheduler->prepare_batch();
  scheduler->wait_for_responses();

  EXPECT_EQ(callback_count, 1);
  ASSERT_TRUE(callback_status.has_value());
  EXPECT_EQ(callback_status->code(), StatusCode::UNKNOWN);
  EXPECT_EQ(callback_status->message(), "json_object row mismatch");

  (void)scheduler->prepare_batch();
  scheduler->wait_for_responses();
  EXPECT_EQ(callback_count, 1);
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);
  batch = BatchGroup();
  request.reset();
  scheduler.reset();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
  ASSERT_TRUE(rate_limiter.acquire().ok());
  rate_limiter.decrease_one_request();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
}

TEST(ContinuousSchedulerTest, BatchRejectedStreamsCancelAtSchedulingBoundary) {
  SchedulerOptions opt = create_scheduler_options(1024, 16, 0, 1024, 1);
  opt.enable_schedule_overlap() = false;
  auto engine = std::make_unique<FakeEngine>(32, 4);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
  KVCacheManager* kv_cache_manager = engine->kv_cache_manager();

  std::vector<std::shared_ptr<Request>> requests = generate_request(
      {4, 4}, {4, 4}, std::nullopt, std::nullopt, std::nullopt, 30000);
  for (std::shared_ptr<Request>& request : requests) {
    request->state().stream = true;
    request->state().output_func = [](const RequestOutput&) { return true; };
    make_request_decode_ready(request);
    scheduler->add_request(request);
  }
  requests[0]->state().outputs_func = [](const std::vector<RequestOutput>&) {
    return std::vector<bool>{false, true};
  };

  BatchGroup batch = scheduler->prepare_batch();
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch[0].size(), 2u);
  const size_t free_blocks_before_cancel =
      util::max(kv_cache_manager->num_free_blocks());

  scheduler->reject_streams(requests);
  scheduler->reject_streams(requests);

  EXPECT_FALSE(requests[0]->cancelled());
  EXPECT_FALSE(requests[1]->cancelled());

  scheduler->step(absl::ZeroDuration());

  EXPECT_TRUE(requests[0]->cancelled());
  EXPECT_FALSE(requests[1]->cancelled());
  ASSERT_EQ(scheduler->get_running_requests().size(), 1u);
  EXPECT_EQ(scheduler->get_running_requests()[0], requests[1]);
  EXPECT_GT(util::max(kv_cache_manager->num_free_blocks()),
            free_blocks_before_cancel);

  requests[1]->state().outputs_func = [](const std::vector<RequestOutput>&) {
    return std::vector<bool>{false};
  };
  scheduler->reject_streams({requests[1]});
  EXPECT_FALSE(requests[1]->cancelled());
  scheduler->step(absl::ZeroDuration());
  EXPECT_TRUE(requests[1]->cancelled());
  EXPECT_TRUE(scheduler->get_running_requests().empty());
}
// With in-batch prefix cache enabled, a request admitted earlier in the same
// scheduling step publishes its full prompt blocks, so a later request with the
// same prefix reuses them (shared_kv_blocks_num > 0). When disabled, the later
// request shares nothing within the same batch.
TEST(ContinuousSchedulerTest, PrefixCacheOptionsOverrideConflictingGlobals) {
  const auto run_with_in_batch_prefix_cache =
      [](bool enable_prefix_cache,
         bool enable_in_batch_prefix_cache,
         bool enable_mix_batch,
         const std::string& priority_strategy) -> size_t {
    ScopedConfigValue<bool> global_prefix_cache(
        KVCacheConfig::get_instance().enable_prefix_cache(),
        !enable_prefix_cache);
    ScopedConfigValue<bool> global_in_batch_prefix_cache(
        KVCacheConfig::get_instance().enable_in_batch_prefix_cache(),
        !enable_in_batch_prefix_cache);

    SchedulerOptions opt = create_scheduler_options(1024, 16, 0, 1024, 1);
    opt.enable_prefix_cache(enable_prefix_cache)
        .enable_in_batch_prefix_cache(enable_in_batch_prefix_cache)
        .enable_mix_batch(enable_mix_batch)
        .priority_strategy(priority_strategy);
    auto engine =
        std::make_unique<FakeEngine>(32, 4, /*enable_prefix_cache=*/true);
    auto scheduler =
        std::make_unique<TestableContinuousScheduler>(engine.get(), opt);

    auto first_request =
        generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
    auto second_request =
        generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
    scheduler->add_request(first_request);
    scheduler->add_request(second_request);

    auto batch = scheduler->prepare_batch();
    EXPECT_EQ(batch.size(), 1);
    EXPECT_EQ(batch[0].size(), 2);
    EXPECT_EQ(first_request->sequences()[0]->kv_state().shared_blocks_num(
                  BlockType::KV),
              0u);
    const size_t second_shared =
        second_request->sequences()[0]->kv_state().shared_blocks_num(
            BlockType::KV);

    scheduler.reset();
    // Leak the engine: cached blocks live in the prefix-cache table at
    // teardown.
    (void)engine.release();

    return second_shared;
  };

  for (const auto& [strategy, enable_mix_batch] :
       std::vector<std::pair<std::string, bool>>{
           {"fcfs", false}, {"fcfs", true}, {"multi_slo_and_prio", true}}) {
    SCOPED_TRACE(strategy);
    SCOPED_TRACE(enable_mix_batch);
    for (const bool enable_prefix_cache : {false, true}) {
      SCOPED_TRACE(enable_prefix_cache);
      const size_t shared_when_enabled =
          run_with_in_batch_prefix_cache(enable_prefix_cache,
                                         /*enable_in_batch_prefix_cache=*/true,
                                         enable_mix_batch,
                                         strategy);
      const size_t shared_when_disabled =
          run_with_in_batch_prefix_cache(enable_prefix_cache,
                                         /*enable_in_batch_prefix_cache=*/false,
                                         enable_mix_batch,
                                         strategy);

      EXPECT_EQ(shared_when_disabled, 0u);
      EXPECT_EQ(shared_when_enabled > 0, enable_prefix_cache);
    }
  }
}

// End-to-end check through the real scheduler path (add_request ->
// prepare_batch): two requests that share only the first 2 of 3 prompt blocks
// are admitted in the same step. With in-batch prefix cache on, the first
// request publishes its full blocks, so the second request reuses EXACTLY the 2
// shared blocks (the 3rd differs and must be a miss). The prefix-cache table
// also grows by the published blocks. With it off, nothing is shared in-batch.
TEST(ContinuousSchedulerTest, InBatchCacheReusesPartialPrefixWithinSameBatch) {
  // block_size = 4. 12 tokens => 3 full blocks per prompt.
  const std::vector<int32_t> prompt_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  // Shares blocks [0,1] (tokens 0..7) with prompt_a, differs in block 2.
  const std::vector<int32_t> prompt_b = {
      1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102};

  struct Result {
    size_t first_shared = 0;
    size_t second_shared = 0;
    size_t batch_count = 0;
    size_t batch0_size = 0;
    size_t prefix_cache_blocks = 0;
  };

  const auto run = [&](bool enable_in_batch_prefix_cache) -> Result {
    ScopedConfigValue<bool> global_prefix_cache(
        KVCacheConfig::get_instance().enable_prefix_cache(), false);
    ScopedConfigValue<bool> global_in_batch_prefix_cache(
        KVCacheConfig::get_instance().enable_in_batch_prefix_cache(),
        enable_in_batch_prefix_cache);

    SchedulerOptions opt = create_scheduler_options(1024, 16, 0, 1024, 1);
    opt.enable_prefix_cache(true).enable_in_batch_prefix_cache(
        enable_in_batch_prefix_cache);
    auto engine =
        std::make_unique<FakeEngine>(64, 4, /*enable_prefix_cache=*/true);
    auto scheduler =
        std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
    KVCacheConfig::get_instance().enable_in_batch_prefix_cache(
        !enable_in_batch_prefix_cache);

    auto first_request =
        generate_request_with_prompt_tokens(prompt_a, 1, 30000);
    auto second_request =
        generate_request_with_prompt_tokens(prompt_b, 1, 30000);
    scheduler->add_request(first_request);
    scheduler->add_request(second_request);

    auto batch = scheduler->prepare_batch();

    Result r;
    r.batch_count = batch.size();
    r.batch0_size = batch.empty() ? 0 : batch[0].size();
    r.first_shared =
        first_request->sequences()[0]->kv_state().shared_blocks_num(
            BlockType::KV);
    r.second_shared =
        second_request->sequences()[0]->kv_state().shared_blocks_num(
            BlockType::KV);
    r.prefix_cache_blocks =
        engine->kv_cache_manager()->num_blocks_in_prefix_cache()[0];

    scheduler.reset();
    // Leak the engine: published blocks live in the prefix-cache table at
    // teardown, which would otherwise trip the free-list check in dtor.
    (void)engine.release();

    return r;
  };

  const Result enabled = run(true);
  const Result disabled = run(false);

  // Both requests must land in the same batch for in-batch reuse to apply.
  EXPECT_EQ(enabled.batch_count, 1u);
  EXPECT_EQ(enabled.batch0_size, 2u);

  // The first request can never share within the same step (nothing published
  // yet when it is admitted).
  EXPECT_EQ(enabled.first_shared, 0u);

  // The second request reuses exactly the 2 identical leading blocks.
  EXPECT_EQ(enabled.second_shared, 2u);

  // Prefix cache holds first request's 3 blocks plus the second request's one
  // distinct trailing block => 4 unique blocks.
  EXPECT_EQ(enabled.prefix_cache_blocks, 4u);

  // With the feature disabled, no in-batch sharing happens.
  EXPECT_EQ(disabled.first_shared, 0u);
  EXPECT_EQ(disabled.second_shared, 0u);
  EXPECT_GT(enabled.second_shared, disabled.second_shared);
}

// A newly scheduled prefill sequence that shares a long cached prefix must end
// up with enough kv capacity to cover its matched prefix plus the tokens it is
// asked to compute this step, even when the per-step token budget is clamped to
// fewer tokens than the prefix length. This is the invariant enforced by
// forward_input_builder.cpp (current_max_tokens_capacity >= kv + q_seq_len).
TEST(ContinuousSchedulerTest,
     PrefixHitUnderClampedBudgetKeepsCapacitySufficient) {
  constexpr int32_t kBlockSize = 8;
  constexpr int32_t kNumBlocks = 128;
  // 12 full blocks worth of shared prefix (96 tokens).
  constexpr int32_t kPrefixLen = 96;
  // Full prompt shares the whole prefix and appends a small unique tail.
  constexpr int32_t kPromptLen = 120;
  // Per-step token budget deliberately clamped below the prefix length.
  constexpr int32_t kMaxTokensPerBatch = 40;

  ScopedConfigValue<bool> enable_prefix_cache(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  auto engine = std::make_unique<FakeEngine>(
      kNumBlocks, kBlockSize, /*enable_prefix_cache=*/true);
  KVCacheManager* kv_cache_manager = engine->kv_cache_manager();

  // PrefillOnly behavior: enable_chunked_prefill=true, num_speculative_tokens>0
  // gives enable_mix_batch=false + enable_chunked_prefill=true.
  SchedulerOptions opt = create_scheduler_options(
      kMaxTokensPerBatch, 256, /*num_speculative_tokens=*/5, 1024, 1);
  opt.prefill_scheduling_memory_usage_threshold(2.0);
  auto scheduler =
      std::make_unique<TestableContinuousScheduler>(engine.get(), opt);
  ASSERT_TRUE(scheduler != nullptr);

  std::vector<int32_t> prefix_token_ids;
  prefix_token_ids.reserve(kPrefixLen);
  for (int32_t i = 0; i < kPrefixLen; ++i) {
    prefix_token_ids.emplace_back(i + 1);
  }
  // Seed the prefix cache.
  auto cached_request = generate_request_with_prompt_tokens(
      prefix_token_ids, /*max_tokens=*/1, /*max_context_len=*/30000);
  Sequence* cached_sequence = cached_request->sequences()[0].get();
  ASSERT_TRUE(kv_cache_manager->allocate(cached_sequence,
                                         cached_sequence->num_tokens()));
  cached_sequence->kv_state().set_kv_cache_tokens_num(
      cached_sequence->num_tokens());
  kv_cache_manager->deallocate(cached_sequence);

  std::vector<int32_t> prompt_token_ids = prefix_token_ids;
  prompt_token_ids.reserve(kPromptLen);
  for (int32_t i = kPrefixLen; i < kPromptLen; ++i) {
    prompt_token_ids.emplace_back(i + 1);
  }
  auto request = generate_request_with_prompt_tokens(
      prompt_token_ids, /*max_tokens=*/10, /*max_context_len=*/30000);
  scheduler->add_request(request);

  auto batch = scheduler->prepare_batch();
  ASSERT_EQ(batch.size(), 1);
  ASSERT_EQ(batch[0].size(), 1);

  auto running_requests = scheduler->get_running_requests();
  auto budgets = scheduler->get_running_sequences_budgets();
  ASSERT_EQ(running_requests.size(), 1);
  ASSERT_EQ(budgets.size(), 1);

  Sequence* sequence = running_requests[0]->sequences()[0].get();
  const size_t kv_cache_tokens = sequence->kv_state().kv_cache_tokens_num();
  // Precondition of the regression: the cached prefix was matched and it is
  // longer than the clamped per-step budget.
  ASSERT_EQ(kv_cache_tokens, static_cast<size_t>(kPrefixLen));
  ASSERT_LT(static_cast<size_t>(kMaxTokensPerBatch), kv_cache_tokens);

  const size_t q_seq_len =
      std::min(sequence->num_tokens() - kv_cache_tokens, budgets[0]);
  EXPECT_GE(sequence->kv_state().current_max_tokens_capacity(),
            kv_cache_tokens + q_seq_len);

  // Cached prefix blocks stay resident in the prefix-cache table, so leak the
  // engine to skip the block manager's "all blocks freed" teardown check.
  scheduler.reset();
  (void)engine.release();
}

}  // namespace xllm
