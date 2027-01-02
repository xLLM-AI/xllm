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

#include "core/distributed_runtime/llm_master.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/message.h"
#include "core/common/prompt_text.h"
#include "core/disaggregation/pd_service_impl.h"
#include "core/distributed_runtime/kv_transfer_coordinator.h"
#include "core/distributed_runtime/model_residency_coordinator.h"
#include "core/distributed_runtime/runtime_options_creator.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/parallel_config_validation.h"
#include "core/framework/config/service_config.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/multimodal/mm_data.h"
#include "framework/chat_template/chat_template_factory.h"
#include "framework/model/model_args.h"
#include "framework/request/request.h"
#if defined(USE_NPU)
#include "models/model_registry.h"
#endif
#include "core/common/types.h"
#include "core/distributed_runtime/llm_engine.h"
#include "distributed_runtime/xservice_client.h"
#include "runtime/options.h"
#include "scheduler/scheduler_factory.h"
#include "server/xllm_server_registry.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

std::vector<Message> build_user_messages_from_image_urls(
    std::string prompt,
    const std::vector<std::string>& image_urls) {
  MMContentVec contents;
  contents.reserve(image_urls.size() + 1);
  for (const auto& url : image_urls) {
    contents.emplace_back("image_url", ImageURL{url});
  }
  contents.emplace_back("text", std::move(prompt));

  std::vector<Message> messages;
  messages.emplace_back("user", std::move(contents));
  return messages;
}

}  // namespace

LLMMaster::LLMMaster(const Options& options) : Master(options) {
  if (options.master_status() != MasterStatus::WAKEUP) {
    CHECK(rate_limiter_.try_set_sleeping());
  }
  const bool multimodal = options_.multimodal();
  const std::string model_type =
      get_model_type(options_.model_path(), multimodal);
#if defined(USE_NPU)
  resolve_npu_kernel_backend(&options_);
#endif
  options_.validate(model_type);
  options_.enable_mla(is_mla_model_type(model_type));
  const bool is_python_model = options_.uses_python_model();
  CHECK(!options_.enable_disagg_pd() ||
        options_.kv_cache_transfer_mode() == "PUSH" ||
        ((!multimodal || is_python_model) &&
         options_.kv_cache_transfer_mode() == "PULL"))
      << "Disaggregated PULL for multimodal models requires a Python model.";
  const std::optional<std::string> cp_error =
      validate_context_parallel_config(options_, model_type);
  CHECK(!cp_error.has_value()) << cp_error.value();

  runtime::Options engine_options = create_runtime_options(options_, devices_);
  distributed_worker_manager_ =
      std::make_shared<DistributedWorkerManager>(engine_options);
  if (!is_leader()) {
    return;
  }
  engine_ =
      std::make_unique<LLMEngine>(engine_options, *distributed_worker_manager_);
  const auto& kv_config = KVCacheConfig::get_instance();
  const bool virtual_weights = LoadConfig::get_instance().enable_vmm_weights();
  if (virtual_weights ||
      (kv_config.enable_vmm_kvcache() && !engine_options.draft_model_path())) {
    model_residency_coordinator_ = std::make_shared<ModelResidencyCoordinator>(
        engine_options.model_id(), *distributed_worker_manager_);
  }

  auto kv_transfer_coordinator = std::make_shared<KVTransferCoordinator>(
      KVTransferCoordinator::Options{
          .prefetch_timeout_ms = options_.prefetch_timeout(),
          .prefetch_batch_size = options_.prefetch_batch_size()},
      distributed_worker_manager_);

  CHECK(engine_->init(
      options_.master_status(),
      virtual_weights ? model_residency_coordinator_.get() : nullptr,
      kv_transfer_coordinator));
  if (auto* manager = engine_->kv_cache_manager();
      manager->has_storage_prefetch()) {
    distributed_worker_manager_->connect_global_kv_store(*manager,
                                                         engine_options);
  }
  model_args_ = engine_->model_args();

  model_args_.vision_args().enable_python_image_processor(multimodal &&
                                                          is_python_model);
  chat_template_ = ChatTemplateFactory::create(engine_->tokenizer_args(),
                                               model_args_.model_type());
  tokenizer_ = engine_->tokenizer()->clone();
  CHECK(tokenizer_);
  processor_ = create_multimodal_processor(options_.model_path(),
                                           model_args_,
                                           tokenizer_,
                                           options_.max_processor_cache_items(),
                                           engine_->tokenizer_args());
  CHECK(processor_);

  XServiceClient* xservice_client = nullptr;
  if (options_.enable_service_routing()) {
    xservice_client = XServiceClient::get_instance();
    CHECK(xservice_client->init(options_.etcd_addr().value_or(""),
                                options_.instance_name().value_or(""),
                                options_.etcd_namespace().value_or("")))
        << "XServiceClient init fail!";
  }

  SchedulerOptions scheduler_options;
  scheduler_options.model_id(engine_options.model_id())
      .model_impl(engine_options.model_impl())
      .enable_graph(options_.enable_graph())
      .disable_graph_warmup(options_.disable_graph_warmup())
      .enable_fia_decode(engine_options.enable_fia_decode())
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_in_batch_prefix_cache(kv_config.enable_in_batch_prefix_cache())
      .max_tokens_per_batch(options_.max_tokens_per_batch())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .max_concurrent_requests(options_.max_concurrent_requests())
      .num_response_handling_threads(
          ServiceConfig::get_instance().num_response_handling_threads())
      .request_queue_size(options_.request_queue_size())
      .max_tokens_per_chunk_for_prefill(
          options_.max_tokens_per_chunk_for_prefill())
      .num_speculative_tokens(options_.num_speculative_tokens())
      .speculative_algorithm(options_.speculative_algorithm())
      .decode_graph_warmup_config(options_.decode_graph_warmup_config())
      .nnodes(options_.nnodes())
      .dp_size(options_.dp_size())
      .cp_size(options_.cp_size())
      .kv_split_size(options_.kv_split_size_effective())
      .enable_mix_batch(options_.enable_mix_batch())
      .prefill_scheduling_memory_usage_threshold(
          options_.prefill_scheduling_memory_usage_threshold())
      .chunked_match_frequency(options_.chunked_match_frequency())
      .aggressive_coeff(options_.aggressive_coeff())
      .enable_starve_prevent(options_.enable_starve_prevent())
      .starve_threshold(options_.starve_threshold())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_chunked_prefill(options_.enable_chunked_prefill())
      .enable_dp_fair_token_budget(options_.enable_dp_fair_token_budget())
      .instance_name(options_.instance_name())
      .instance_role(options_.instance_role())
      .kv_cache_transfer_mode(options_.kv_cache_transfer_mode())
      .enable_service_routing(options_.enable_service_routing())
      .disable_log_stats(options_.disable_log_stats())
      .priority_strategy(options_.priority_strategy())
      .enable_profile_step_time(options_.enable_profile_step_time())
      .enable_profile_token_budget(options_.enable_profile_token_budget())
      .enable_latency_aware_schedule(options_.enable_latency_aware_schedule())
      .enable_control_h2d_block_num(
          KVCacheStoreConfig::get_instance().enable_control_h2d_block_num())
      .profile_max_prompt_length(options_.profile_max_prompt_length())
      .enable_profile_kv_blocks(options_.enable_profile_kv_blocks())
      .disable_ttft_profiling(options_.disable_ttft_profiling())
      .max_global_ttft_ms(options_.max_global_ttft_ms())
      .max_global_tpot_ms(options_.max_global_tpot_ms())
      .enable_schedule_overlap(options_.enable_schedule_overlap())
      .server_idx(options_.server_idx());

  scheduler_ = create_continuous_scheduler(
      engine_.get(),
      std::move(scheduler_options),
      distributed_worker_manager_,
      model_residency_coordinator_,
      std::move(kv_transfer_coordinator),
      make_pd_service_options(options_, model_args_));

  if (xservice_client) {
    xservice_client->register_instance(scheduler_->get_instance_info());
  }

  request_factory_ = std::make_unique<LLMRequestFactory>(
      processor_.get(),
      chat_template_.get(),
      tokenizer_.get(),
      &model_args_,
      &options_,
      get_rate_limiter(),
      [xservice_client](const std::vector<RequestOutput>& outputs) {
        return xservice_client->generations(outputs);
      });

  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/options_.num_request_handling_threads(),
      [tokenizer = tokenizer_.get()] { tokenizer->warmup(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"LLMMaster.request");
}

LLMMaster::~LLMMaster() { LLMMaster::shutdown(); }

void LLMMaster::handle_request(
    std::string prompt,
    std::optional<std::vector<int32_t>> prompt_tokens,
    RequestParams sp,
    std::optional<Call*> call,
    OutputCallback callback) {
  schedule_completion(std::move(prompt),
                      std::move(prompt_tokens),
                      MMData{},
                      std::move(sp),
                      call,
                      std::move(callback));
}

void LLMMaster::handle_request(std::string prompt,
                               MMData mm_data,
                               RequestParams sp,
                               OutputCallback callback) {
  schedule_completion(std::move(prompt),
                      std::nullopt,
                      std::move(mm_data),
                      std::move(sp),
                      std::nullopt,
                      std::move(callback));
}

void LLMMaster::schedule_completion(
    std::string prompt,
    std::optional<std::vector<int32_t>> prompt_tokens,
    MMData mm_data,
    RequestParams sp,
    std::optional<Call*> call,
    OutputCallback callback) {
  const auto arrival_time = std::chrono::steady_clock::now();
  scheduler_->incr_pending_requests(1);
  auto cb = [callback = std::move(callback)](const RequestOutput& output) {
    output.log_request_status();
    return callback(output);
  };

  threadpool_->schedule([this,
                         prompt = std::move(prompt),
                         prompt_tokens = std::move(prompt_tokens),
                         call,
                         mm_data = std::move(mm_data),
                         sp = std::move(sp),
                         arrival_time,
                         callback = std::move(cb)]() mutable {
    AUTO_COUNTER(request_handling_latency_seconds_completion);

    SCOPE_GUARD([this] { scheduler_->decr_pending_requests(); });

    xllm::ScopeGuard rate_limit_guard(
        [this] { get_rate_limiter()->decrease_one_request(); });

    if (!sp.verify_params(callback)) {
      return;
    }

    rate_limit_guard.dismiss();
    auto request = request_factory_->create(std::move(prompt),
                                            std::move(prompt_tokens),
                                            std::move(mm_data),
                                            sp,
                                            call,
                                            std::move(callback),
                                            std::nullopt,
                                            arrival_time);
    enqueue_request(request);
  });
}

void LLMMaster::handle_request(
    std::vector<Message> messages,
    std::optional<std::vector<int32_t>> prompt_tokens,
    RequestParams sp,
    std::optional<Call*> call,
    OutputCallback callback) {
  handle_request(std::move(messages),
                 std::move(prompt_tokens),
                 std::move(sp),
                 MMInput{},
                 call,
                 std::move(callback),
                 /*use_prompt_as_is=*/false);
}

void LLMMaster::handle_request(std::vector<Message> messages,
                               RequestParams sp,
                               MMInput mm_input,
                               OutputCallback callback,
                               bool use_prompt_as_is) {
  handle_request(std::move(messages),
                 std::nullopt,
                 std::move(sp),
                 std::move(mm_input),
                 std::nullopt,
                 std::move(callback),
                 use_prompt_as_is);
}

void LLMMaster::handle_request(
    std::vector<Message> messages,
    std::optional<std::vector<int32_t>> prompt_tokens,
    RequestParams sp,
    MMInput mm_input,
    std::optional<Call*> call,
    OutputCallback callback,
    bool use_prompt_as_is) {
  const auto arrival_time = std::chrono::steady_clock::now();
  // Raise invalid offline input on the caller thread before scheduling.
  std::optional<PromptText> offline_prompt;
  if (use_prompt_as_is) {
    offline_prompt = LLMRequestFactory::extract_offline_prompt(messages);
  }

  scheduler_->incr_pending_requests(1);
  auto cb = [callback = std::move(callback)](const RequestOutput& output) {
    output.log_request_status();
    return callback(output);
  };

  threadpool_->schedule([this,
                         messages = std::move(messages),
                         prompt_tokens = std::move(prompt_tokens),
                         call,
                         sp = std::move(sp),
                         mm_input = std::move(mm_input),
                         offline_prompt = std::move(offline_prompt),
                         arrival_time,
                         callback = std::move(cb)]() mutable {
    AUTO_COUNTER(request_handling_latency_seconds_chat);

    SCOPE_GUARD([this] { scheduler_->decr_pending_requests(); });

    xllm::ScopeGuard rate_limit_guard(
        [this] { get_rate_limiter()->decrease_one_request(); });

    if (!sp.verify_params(callback)) {
      return;
    }

    rate_limit_guard.dismiss();
    auto request = request_factory_->create(messages,
                                            std::move(prompt_tokens),
                                            sp,
                                            std::move(mm_input),
                                            call,
                                            std::move(callback),
                                            std::move(offline_prompt),
                                            arrival_time);
    enqueue_request(request);
  });
}

void LLMMaster::enqueue_request(std::shared_ptr<Request>& request) {
  if (request && !scheduler_->add_request(request)) {
    request->state().output_func(
        RequestOutput{Status{StatusCode::RESOURCE_EXHAUSTED,
                             "No available resources to schedule request"},
                      request->service_request_id(),
                      request->source_xservice_addr()});
  }
}

template <typename Input>
void LLMMaster::schedule_batch_request(Input inputs,
                                       std::vector<RequestParams> params,
                                       BatchOutputCallback callback) {
  constexpr bool kIsCompletionBatch =
      std::is_same_v<Input, CompletionBatchInputs>;
  const size_t num_requests = [&] {
    if constexpr (kIsCompletionBatch) {
      return inputs.prompts.size();
    } else {
      return inputs.size();
    }
  }();
  CHECK(num_requests == params.size() || params.size() == 1)
      << "Number of inputs and sampling parameters should be the same";
  if constexpr (kIsCompletionBatch) {
    CHECK_EQ(num_requests, inputs.mm_data.size())
        << "Number of prompts and multimodal payloads should be the same";
  }
  if (num_requests == 0) {
    return;
  }
  const bool text_only = [&] {
    if constexpr (kIsCompletionBatch) {
      return std::all_of(inputs.mm_data.begin(),
                         inputs.mm_data.end(),
                         [](const MMData& data) { return data.empty(); });
    } else {
      return std::all_of(
          inputs.begin(), inputs.end(), [](const auto& messages) {
            return std::all_of(
                messages.begin(), messages.end(), [](const Message& message) {
                  return !message.has_mm_content();
                });
          });
    }
  }();
  if (num_requests == 1 || !text_only ||
      !tokenizer_->parallel_batch_encode_enabled()) {
    for (size_t i = 0; i < num_requests; ++i) {
      auto indexed_callback = [i, callback](const RequestOutput& output) {
        output.log_request_status();
        return callback(i, output);
      };
      RequestParams sp = params.size() == 1 ? params[0] : std::move(params[i]);
      if constexpr (kIsCompletionBatch) {
        handle_request(std::move(inputs.prompts[i]),
                       std::move(inputs.mm_data[i]),
                       std::move(sp),
                       std::move(indexed_callback));
      } else {
        handle_request(std::move(inputs[i]),
                       std::move(sp),
                       MMInput{},
                       std::move(indexed_callback));
      }
    }
    return;
  }

  VLOG(1) << "Batch text preprocessing: count=" << num_requests;
  scheduler_->incr_pending_requests(num_requests);
  const auto arrival_time = std::chrono::steady_clock::now();
  threadpool_->schedule([this,
                         inputs = std::move(inputs),
                         params = std::move(params),
                         callback = std::move(callback),
                         num_requests,
                         arrival_time]() mutable {
    AutoCounter handling_latency(
        kIsCompletionBatch ? COUNTER_request_handling_latency_seconds_completion
                           : COUNTER_request_handling_latency_seconds_chat);
    SCOPE_GUARD([this, num_requests] {
      scheduler_->decr_pending_requests(num_requests);
    });
    std::vector<std::shared_ptr<Request>> requests;
    if constexpr (kIsCompletionBatch) {
      requests = request_factory_->create_batch(std::move(inputs.prompts),
                                                std::move(inputs.mm_data),
                                                params,
                                                callback,
                                                arrival_time);
    } else {
      requests = request_factory_->create_batch(
          inputs, params, callback, arrival_time);
    }
    for (auto& request : requests) {
      enqueue_request(request);
    }
  });
}

void LLMMaster::handle_batch_request(std::vector<std::string> prompts,
                                     std::vector<RequestParams> params,
                                     BatchOutputCallback callback) {
  std::vector<MMData> mm_data(prompts.size());
  handle_batch_request(std::move(prompts),
                       std::move(mm_data),
                       std::move(params),
                       std::move(callback));
}

void LLMMaster::handle_batch_request(std::vector<std::string> prompts,
                                     std::vector<MMData> mm_datas,
                                     std::vector<RequestParams> sps,
                                     BatchOutputCallback callback) {
  schedule_batch_request(
      CompletionBatchInputs{std::move(prompts), std::move(mm_datas)},
      std::move(sps),
      std::move(callback));
}

// Offline batch entry aligned with the vllm-ascend offline behavior: each
// prompt is handed in as the final prompt and is used as-is, without applying
// the chat template again (double assembly duplicates the vision placeholders
// and crashes prompt processing). This only affects offline inference; the
// online serving path still applies the chat template.
void LLMMaster::handle_batch_request_with_image_urls(
    std::vector<std::string> prompts,
    std::vector<std::vector<std::string>> image_urls,
    std::vector<RequestParams> sps,
    BatchOutputCallback callback) {
  CHECK(prompts.size() == image_urls.size())
      << "Number of prompts and image urls should be the same";
  CHECK(prompts.size() == sps.size() || sps.size() == 1)
      << "Number of prompts and sampling parameters should be the same";

  if (std::all_of(image_urls.begin(), image_urls.end(), [](const auto& urls) {
        return urls.empty();
      })) {
    handle_batch_request(
        std::move(prompts), std::move(sps), std::move(callback));
    return;
  }

  const size_t num_requests = prompts.size();
  for (size_t i = 0; i < num_requests; ++i) {
    handle_request(
        build_user_messages_from_image_urls(std::move(prompts[i]),
                                            image_urls[i]),
        sps.size() == 1 ? sps[0] : std::move(sps[i]),
        MMInput{},
        [i, callback](const RequestOutput& output) {
          output.log_request_status();
          return callback(i, output);
        },
        /*use_prompt_as_is=*/true);
  }
}

void LLMMaster::handle_batch_request(
    std::vector<std::vector<Message>> conversations,
    std::vector<RequestParams> sps,
    BatchOutputCallback callback) {
  schedule_batch_request(
      std::move(conversations), std::move(sps), std::move(callback));
}

void LLMMaster::count_chat_tokens(
    std::vector<Message> messages,
    RequestParams params,
    std::function<void(Status, int32_t)> callback) {
  threadpool_->schedule([this,
                         messages = std::move(messages),
                         params = std::move(params),
                         callback = std::move(callback)]() mutable {
    ScopeGuard rate_limit_guard(
        [this] { get_rate_limiter()->decrease_one_request(); });
    int32_t count = 0;
    Status status =
        request_factory_->count_chat_tokens(messages, params, MMInput{}, count);
    callback(std::move(status), count);
  });
}

void LLMMaster::shutdown() {
  Master::shutdown();
  if (options_.enable_offline_inference() &&
      rate_limiter_.get_num_concurrent_requests() > 0) {
    generate();
  }
}

Status LLMMaster::sleep(MasterStatus status) {
  if (!model_residency_coordinator_ ||
      !LoadConfig::get_instance().enable_vmm_weights()) {
    return {StatusCode::UNKNOWN, "Sleep requires virtual model weights"};
  }
  if (!rate_limiter_.try_set_sleeping()) {
    return {StatusCode::UNKNOWN,
            rate_limiter_.is_sleeping()
                ? "Master for model is already sleeping"
                : "Cannot sleep model with in-flight requests"};
  }
  if (model_residency_coordinator_->sleep(status,
                                          *engine_->kv_cache_manager())) {
    return {};
  }
  if (model_residency_coordinator_->is_suspended()) {
    return {StatusCode::UNKNOWN,
            "Failed to sleep model; memory remains suspended, retry wakeup"};
  }
  if (!rate_limiter_.try_wakeup()) {
    LOG(ERROR) << "Failed to restore rate limiter for model "
               << options_.model_id();
  }
  return {StatusCode::UNKNOWN, "Failed to sleep model"};
}

Status LLMMaster::wakeup(WakeupOptions options) {
  if (!rate_limiter_.is_sleeping()) {
    return {StatusCode::UNKNOWN, "Master for model is already awake"};
  }
  const bool local = options.remote_addrs.empty();
  if (!model_residency_coordinator_ ||
      !model_residency_coordinator_->wakeup(std::move(options))) {
    return {StatusCode::UNKNOWN,
            local ? "Failed to wakeup model"
                  : "Failed to wakeup model with remote weight transfer"};
  }
  if (!rate_limiter_.try_wakeup()) {
    return {StatusCode::UNKNOWN, "Failed to restore rate limiter"};
  }
  return {};
}

bool LLMMaster::link_p2p(const std::vector<std::string>& remote_addrs) {
  return distributed_worker_manager_->link_p2p(remote_addrs);
}

bool LLMMaster::unlink_p2p(const std::vector<std::string>& remote_addrs) {
  return distributed_worker_manager_->unlink_p2p(remote_addrs);
}

void LLMMaster::run() {
  if (!is_leader()) {
    Master::run();
    return;
  }

  if (running_.exchange(true, std::memory_order_relaxed)) {
    LOG(WARNING) << "Scheduler is already running.";
    return;
  }

  loop_thread_ = std::thread([this]() {
    const auto timeout = absl::Milliseconds(500);
    while (!stopped_.load(std::memory_order_acquire) ||
           scheduler_->has_pending_prefetch()) {
      scheduler_->step(timeout);
    }
    running_.store(false, std::memory_order_relaxed);
  });

  if (!rate_limiter_.is_sleeping() && !options_.enable_offline_inference() &&
      !options_.enable_disagg_pd() && !options_.disable_graph_warmup() &&
      options_.task_type() == "generate" && supports_image_input()) {
    warmup_multimodal();
  }
}

void LLMMaster::warmup_multimodal() {
  // Token-only graph warmup never runs image preprocessing, the vision
  // encoder or visual embedding injection. Use the serving path before ready.
  const int64_t image_size =
      model_args_.mm_image_size() > 0 ? model_args_.mm_image_size() : 448;
  // Include larger square, portrait and landscape inputs so dynamic-resolution
  // models also exercise larger vision inputs and chunked prefill.
  const std::vector<std::pair<int64_t, int64_t>> image_sizes = {
      {image_size, image_size}, {896, 896}, {1792, 1344}, {1344, 1792}};
  OpenCVImageEncoder encoder;
  for (const auto& [height, width] : image_sizes) {
    Timer timer;
    const torch::Tensor image = torch::zeros(
        {3, height, width},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    std::string payload;
    CHECK(encoder.encode(image, payload)) << "Failed to encode warmup image";
    std::vector<Message> messages = build_user_messages_from_image_urls(
        "Describe the image.",
        {"data:image/png;binary," + std::to_string(payload.size())});

    RequestParams params;
    params.request_id = "vlm-image-warmup-" + std::to_string(width) + "x" +
                        std::to_string(height);
    params.max_tokens = 1;
    params.temperature = 0.0f;
    std::promise<void> completion;
    std::future<void> result = completion.get_future();
    CHECK(get_rate_limiter()->acquire().ok());
    handle_request(
        std::move(messages),
        std::move(params),
        MMInput(std::move(payload)),
        [&completion](const RequestOutput& output) {
          CHECK(!output.status.has_value() || output.status->ok())
              << "VLM image warmup failed: " << output.status->message();
          CHECK(output.finished) << "VLM image warmup did not finish";
          completion.set_value();
          return true;
        });
    result.get();
    LOG(INFO) << "VLM image warmup completed: image=" << width << "x" << height
              << ", latency=" << timer.elapsed_milliseconds() << " ms";
  }
}

void LLMMaster::generate() {
  if (running_.exchange(true, std::memory_order_relaxed)) {
    LOG(WARNING) << "Generate is already running.";
    return;
  }

  if (options_.enable_schedule_overlap()) {
    scheduler_->generate_with_schedule_overlap();
  } else {
    scheduler_->generate();
  }
  running_.store(false, std::memory_order_relaxed);
}

bool LLMMaster::start_profile() {
  return is_leader() && distributed_worker_manager_->start_profile();
}

bool LLMMaster::stop_profile() {
  return is_leader() && distributed_worker_manager_->stop_profile();
}

}  // namespace xllm
