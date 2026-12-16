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

#include "vlm_master.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/message.h"
#include "core/common/scheduler_task_queue.h"
#include "core/disaggregation/pd_service_impl.h"
#include "core/distributed_runtime/engine_dispatch.h"
#include "core/distributed_runtime/kv_transfer_coordinator.h"
#include "core/distributed_runtime/model_residency_coordinator.h"
#include "core/distributed_runtime/runtime_options_creator.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/parallel_config_validation.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/platform/platform.h"
#include "framework/chat_template/chat_template_factory.h"
#include "framework/model/model_args.h"
#include "framework/request/request.h"
#if defined(USE_NPU)
#include "models/model_registry.h"
#endif
#include "core/common/types.h"
#include "distributed_runtime/xservice_client.h"
#include "runtime/options.h"
#include "scheduler/scheduler_factory.h"
#include "server/xllm_server_registry.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"
#include "vlm_engine.h"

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

// Extracts the final prompt from a single message, concatenating its text
// contents in order and skipping non-text (image/video/audio) contents.
//
// The offline "prompt as-is" contract expects the caller to hand in exactly
// one message whose text is the final prompt already assembled with the
// chat template (images may ride along as non-text contents). Multi-turn
// conversations must go through the chat template path instead; joining
// their texts would silently mash the roles together, so any other message
// shape returns std::nullopt and fails the request.
std::optional<std::string> join_message_texts(
    const std::vector<Message>& messages) {
  if (messages.size() != 1) {
    return std::nullopt;
  }
  const auto& message = messages.front();
  if (auto text = std::get_if<std::string>(&message.content)) {
    return *text;
  }
  if (auto contents = std::get_if<MMContentVec>(&message.content)) {
    std::string prompt;
    for (const auto& content : *contents) {
      if (content.type == "text") {
        prompt += content.text;
      }
    }
    return prompt;
  }
  return std::nullopt;
}

// Throws std::invalid_argument describing the violation when messages do not
// satisfy the offline "prompt as-is" contract (see join_message_texts).
// Offline-only: raised on the caller thread so pybind surfaces it to the
// Python caller at the call site, instead of returning an empty prompt that
// is hard to trace.
[[noreturn]] void throw_prompt_as_is_error(
    const std::vector<Message>& messages) {
  std::string roles;
  for (const auto& message : messages) {
    if (!roles.empty()) {
      roles += ", ";
    }
    roles += message.role;
  }
  throw std::invalid_argument(
      "use_prompt_as_is expects exactly 1 message holding the final prompt "
      "(images allowed as non-text contents), got " +
      std::to_string(messages.size()) + " messages [" + roles +
      "]; apply the chat template for multi-turn conversations");
}

}  // namespace

VLMMaster::VLMMaster(const Options& options)
    : Master(options), master_status_(options.master_status()) {
  const SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  const std::string model_type =
      get_model_type(options_.model_path(), options_.backend());
#if defined(USE_NPU)
  const bool multimodal = xllm::supports_multimodal(
      model_type, model_load_mode(options_.backend()));
  resolve_npu_kernel_backend(&options_,
                             multimodal ? "causal_vlm" : "causal_lm");
#endif
  options_.validate(model_type);
  options_.enable_mla(should_enable_mla(model_type, options_.backend()));
  const bool is_python_model = ModelConfig::is_python_model_impl(
      ModelConfig::get_instance().model_impl());
  CHECK(!options_.enable_disagg_pd() ||
        options_.kv_cache_transfer_mode() == "PUSH" ||
        (is_python_model && options_.kv_cache_transfer_mode() == "PULL"))
      << "Disaggregated VLM PULL requires a Python model implementation.";
  const bool use_speculative_engine =
      options_.num_speculative_tokens() > 0 &&
      !SpeculativeConfig::is_suffix_algorithm(options_.speculative_algorithm());
  const std::optional<std::string> cp_error = validate_context_parallel_config(
      options_,
      use_speculative_engine ? EngineType::VLMSSM : EngineType::VLM,
      model_type);
  CHECK(!cp_error.has_value()) << cp_error.value();
  CHECK(options_.host_blocks_factor() <= 1.0 || !use_speculative_engine ||
        SpeculativeConfig::supports_host_kv_cache(
            options_.speculative_algorithm()))
      << "Host KV cache requires ordinary generation or model-based "
         "speculative decoding.";

  if (is_python_model && !use_speculative_engine &&
      (options_.task_type() == "embed" || options_.task_type() == "mm_embed")) {
    options_.enable_schedule_overlap(false);
    LOG(WARNING) << "Disable schedule overlap for embedding tasks.";
  }

  runtime::Options engine_options = create_runtime_options(options_, devices_);
  engine_options.max_encoder_cache_size(options_.max_encoder_cache_size())
      .max_processor_cache_items(options_.max_processor_cache_items());

  if (use_speculative_engine) {
    CHECK(
        !options_.enable_disagg_pd() ||
        (Platform::is_npu() && is_python_model &&
         SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm())))
        << "Disaggregated speculative VLM requires Python NPU MTP.";
    CHECK(!options_.enable_service_routing() || options_.enable_disagg_pd() ||
          is_python_model)
        << "Co-located speculative VLM routing requires a Python model.";
    engine_options.draft_model_path(options_.draft_model_path())
        .num_speculative_tokens(options_.num_speculative_tokens())
        .speculative_algorithm(options_.speculative_algorithm())
        .enable_probabilistic_draft(options_.enable_probabilistic_draft())
        .enable_mtp_draft_body_tp1(options_.enable_mtp_draft_body_tp1())
        .speculative_suffix_cache_max_depth(
            options_.speculative_suffix_cache_max_depth())
        .speculative_suffix_max_cached_requests(
            options_.speculative_suffix_max_cached_requests());
    speculative_engine_ =
        std::make_unique<SpeculativeEngineBase<VLMEngine>>(engine_options);
    draft_model_residency_coordinator_ =
        std::make_unique<ModelResidencyCoordinator>(
            ModelResidencyCoordinator::Options{
                .enabled = KVCacheConfig::get_instance().enable_vmm_kvcache() ||
                           LoadConfig::get_instance().enable_vmm_weights(),
                .model_id = engine_options.model_id()},
            speculative_engine_->get_distributed_worker_manager());
  } else {
    vlm_engine_ = std::make_unique<VLMEngine>(engine_options);
  }
  distributed_worker_manager_ = dispatch_engine(
      [](auto* engine) { return engine->get_distributed_worker_manager(); },
      vlm_engine_.get(),
      speculative_engine_.get());
  if (vlm_engine_ != nullptr) {
    model_residency_coordinator_ = std::make_shared<ModelResidencyCoordinator>(
        ModelResidencyCoordinator::Options{
            .enabled = KVCacheConfig::get_instance().enable_vmm_kvcache() ||
                       LoadConfig::get_instance().enable_vmm_weights(),
            .model_id = engine_options.model_id()},
        distributed_worker_manager_);
  }
  if (!is_leader()) {
    return;
  }

  kv_transfer_coordinator_ = std::make_shared<KVTransferCoordinator>(
      KVTransferCoordinator::Options{
          .dp_size = options_.dp_size(),
          .prefetch_timeout_ms = options_.prefetch_timeout(),
          .prefetch_batch_size = options_.prefetch_batch_size()},
      distributed_worker_manager_);

  auto finish_engine_initialization = [this, &engine_options](auto* engine) {
    if (auto* manager = engine->kv_cache_manager();
        manager && manager->has_storage_prefetch()) {
      distributed_worker_manager_->connect_global_kv_store(*manager,
                                                           engine_options);
    }
    model_args_ = engine->model_args();
    if (options_.enable_service_routing()) {
      xservice_client_ = XServiceClient::get_instance();
      CHECK(xservice_client_->init(options_.etcd_addr().value_or(""),
                                   options_.instance_name().value_or(""),
                                   options_.etcd_namespace().value_or("")))
          << "XServiceClient init fail!";
    }
  };
  if (use_speculative_engine) {
    const LLMEngine::ModelInitCallback prepare_draft =
        [this](const ModelLoader& model_loader,
               int64_t num_layers,
               int32_t dp_size,
               int32_t tp_size,
               MasterStatus master_status) {
          return draft_model_residency_coordinator_->initialize_model(
              model_loader, num_layers, dp_size, tp_size, master_status);
        };
    CHECK(speculative_engine_->init(
        options_.master_status(), prepare_draft, kv_transfer_coordinator_));
    finish_engine_initialization(speculative_engine_.get());
  } else {
    const VLMEngine::ModelInitCallback prepare_model =
        [this](const ModelLoader& loader,
               int64_t num_layers,
               int32_t dp_size,
               int32_t tp_size,
               MasterStatus status) {
          return model_residency_coordinator_->initialize_model(
              loader, num_layers, dp_size, tp_size, status);
        };
    CHECK(vlm_engine_->init(
        master_status_, prepare_model, kv_transfer_coordinator_));
    CHECK(model_residency_coordinator_->finish_initialization(master_status_));
    finish_engine_initialization(vlm_engine_.get());
  }

  SchedulerOptions scheduler_options;
  scheduler_options.model_id(engine_options.model_id())
      .model_impl(engine_options.model_impl())
      .enable_graph(options_.enable_graph())
      .disable_graph_warmup(options_.disable_graph_warmup())
      .enable_fia_decode(engine_options.enable_fia_decode())
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_in_batch_prefix_cache(
          KVCacheConfig::get_instance().enable_in_batch_prefix_cache())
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
      .enable_mix_batch(scheduler_config.enable_mix_batch())
      .prefill_scheduling_memory_usage_threshold(
          scheduler_config.prefill_scheduling_memory_usage_threshold())
      .chunked_match_frequency(scheduler_config.chunked_match_frequency())
      .aggressive_coeff(scheduler_config.aggressive_coeff())
      .enable_starve_prevent(scheduler_config.enable_starve_prevent())
      .starve_threshold(scheduler_config.starve_threshold())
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
  dispatch_engine(
      [&](auto* engine) {
        scheduler_ = create_continuous_scheduler(
            engine,
            scheduler_options,
            distributed_worker_manager_,
            model_residency_coordinator_,
            kv_transfer_coordinator_,
            make_pd_service_options(options_, model_args_));
      },
      vlm_engine_.get(),
      speculative_engine_.get());

  if (options_.enable_service_routing()) {
    auto& instance_info = scheduler_->get_instance_info();
    XServiceClient::get_instance()->register_instance(instance_info);
  }

  dispatch_engine(
      [this](auto* engine) {
        chat_template_ = ChatTemplateFactory::create(engine->tokenizer_args(),
                                                     model_args_.model_type());
        tokenizer_ = engine->tokenizer()->clone();
        processor_ =
            create_multimodal_processor(options_.model_path(),
                                        model_args_,
                                        tokenizer_,
                                        options_.max_processor_cache_items(),
                                        engine->tokenizer_args());
      },
      vlm_engine_.get(),
      speculative_engine_.get());

  request_factory_ = std::make_unique<VLMRequestFactory>(
      processor_.get(),
      chat_template_.get(),
      tokenizer_.get(),
      &model_args_,
      &options_,
      get_rate_limiter(),
      [this](const std::vector<RequestOutput>& outputs) {
        return handle_rpc_responses(outputs);
      });

  Tokenizer* request_tokenizer = tokenizer_.get();
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/options_.num_request_handling_threads(),
      [request_tokenizer]() { request_tokenizer->warmup(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"VLMMaster.request");
}

VLMMaster::~VLMMaster() {
  stoped_.store(true, std::memory_order_release);

  // Drain and join the request thread pool before any of the members its
  // worker lambdas touch are destroyed. Those lambdas dereference
  // request_factory_ (as well as scheduler_ and the rate limiter), but
  // request_factory_ is declared after threadpool_ in the header, so member
  // destruction would otherwise free the factory while pool workers are still
  // in flight. ~ThreadPool only signals/joins its workers when the pool is
  // destroyed, so reset it here explicitly while all dependencies are alive.
  // Done before joining loop_thread_ so the scheduler keeps advancing while the
  // pool drains.
  threadpool_.reset();

  // wait for the loop thread to finish
  if (loop_thread_.joinable()) {
    loop_thread_.join();
  }
}

void VLMMaster::handle_request(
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

void VLMMaster::handle_request(std::string prompt,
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

void VLMMaster::schedule_completion(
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

    // remove the pending request after scheduling
    SCOPE_GUARD([this] { scheduler_->decr_pending_requests(); });

    // Guard the rate-limit slot acquired at the service entry.
    xllm::ScopeGuard rate_limit_guard(
        [this] { get_rate_limiter()->decrease_one_request(); });

    Timer timer;
    // verify the prompt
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
    if (!request) {
      return;
    }

    if (!scheduler_->add_request(request)) {
      request->state().output_func(
          RequestOutput{Status{StatusCode::RESOURCE_EXHAUSTED,
                               "No available resources to schedule request"},
                        request->service_request_id(),
                        request->source_xservice_addr()});
    }
  });
}

void VLMMaster::handle_request(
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

void VLMMaster::handle_request(std::vector<Message> messages,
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

void VLMMaster::handle_request(
    std::vector<Message> messages,
    std::optional<std::vector<int32_t>> prompt_tokens,
    RequestParams sp,
    MMInput mm_input,
    std::optional<Call*> call,
    OutputCallback callback,
    bool use_prompt_as_is) {
  const auto arrival_time = std::chrono::steady_clock::now();
  // Offline-only guard: fail loudly on the caller thread (pybind surfaces
  // the exception to the Python caller) before any scheduling side effect.
  if (use_prompt_as_is && !join_message_texts(messages).has_value()) {
    throw_prompt_as_is_error(messages);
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
                         use_prompt_as_is,
                         arrival_time,
                         callback = std::move(cb)]() mutable {
    AUTO_COUNTER(request_handling_latency_seconds_chat);

    // remove the pending request after scheduling
    SCOPE_GUARD([this] { scheduler_->decr_pending_requests(); });

    // Guard the rate-limit slot acquired at the service entry.
    xllm::ScopeGuard rate_limit_guard(
        [this] { get_rate_limiter()->decrease_one_request(); });

    // verify the prompt
    if (!sp.verify_params(callback)) {
      return;
    }

    rate_limit_guard.dismiss();
    auto request = request_factory_->create(std::move(messages),
                                            std::move(prompt_tokens),
                                            sp,
                                            std::move(mm_input),
                                            call,
                                            std::move(callback),
                                            use_prompt_as_is,
                                            arrival_time);
    if (!request) {
      return;
    }

    if (!scheduler_->add_request(request)) {
      request->state().output_func(
          RequestOutput{Status{StatusCode::RESOURCE_EXHAUSTED,
                               "No available resources to schedule request"},
                        request->service_request_id(),
                        request->source_xservice_addr()});
    }
  });
}

template <typename Input>
void VLMMaster::schedule_batch_request(Input inputs,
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
      for (size_t i = 0; i < num_requests; ++i) {
        scheduler_->decr_pending_requests();
      }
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
          std::move(inputs), params, callback, arrival_time);
    }
    for (auto& request : requests) {
      if (request == nullptr) {
        continue;
      }
      if (!scheduler_->add_request(request)) {
        request->state().output_func(
            RequestOutput{Status{StatusCode::RESOURCE_EXHAUSTED,
                                 "No available resources to schedule request"},
                          request->service_request_id(),
                          request->source_xservice_addr()});
      }
    }
  });
}

void VLMMaster::handle_batch_request(std::vector<std::string> prompts,
                                     std::vector<RequestParams> params,
                                     BatchOutputCallback callback) {
  std::vector<MMData> mm_data(prompts.size());
  handle_batch_request(std::move(prompts),
                       std::move(mm_data),
                       std::move(params),
                       std::move(callback));
}

void VLMMaster::handle_batch_request(std::vector<std::string> prompts,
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
void VLMMaster::handle_batch_request_with_image_urls(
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
  std::vector<std::vector<Message>> conversations;
  conversations.reserve(num_requests);
  for (size_t i = 0; i < num_requests; ++i) {
    conversations.push_back(build_user_messages_from_image_urls(
        std::move(prompts[i]), image_urls[i]));
  }

  for (size_t i = 0; i < num_requests; ++i) {
    // Offline vLLM-style requests hand in a final prompt. The text-only
    // offline path never applies the chat template either, so use the
    // prompt as-is instead of re-assembling it (double assembly duplicates
    // the vision placeholders and crashes prompt processing).
    handle_request(
        std::move(conversations[i]),
        // the sampling parameter may be shared
        sps.size() == 1 ? sps[0] : std::move(sps[i]),
        MMInput{},
        [i, callback](const RequestOutput& output) {
          output.log_request_status();
          return callback(i, output);
        },
        /*use_prompt_as_is=*/true);
  }
}

void VLMMaster::handle_batch_request(
    std::vector<std::vector<Message>> conversations,
    std::vector<RequestParams> sps,
    BatchOutputCallback callback) {
  schedule_batch_request(
      std::move(conversations), std::move(sps), std::move(callback));
}

void VLMMaster::count_chat_tokens(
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
    Status status = request_factory_->count_chat_tokens(
        std::move(messages), params, MMInput{}, count);
    callback(std::move(status), count);
  });
}

bool VLMMaster::handle_rpc_response(const RequestOutput& output) {
  if (xservice_client_ == nullptr) {
    return false;
  }
  auto accepted = xservice_client_->generations({output});
  CHECK_EQ(accepted.size(), 1);
  return accepted.front();
}

std::vector<bool> VLMMaster::handle_rpc_responses(
    const std::vector<RequestOutput>& outputs) {
  if (xservice_client_ == nullptr) {
    return std::vector<bool>(outputs.size(), false);
  }
  return xservice_client_->generations(outputs);
}

bool VLMMaster::sleep() {
  if (vlm_engine_ == nullptr) {
    LOG(ERROR) << "Sleep is not supported for speculative engines.";
    return false;
  }
  if (ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      LoadConfig::get_instance().enable_vmm_weights() &&
      KVCacheConfig::get_instance().enable_vmm_kvcache()) {
    auto* cache = vlm_engine_->kv_cache_manager();
    std::promise<bool> completion;
    auto cleared = completion.get_future();
    cache->scheduler_tasks()->post(
        [cache, completion = std::move(completion)]() mutable {
          completion.set_value(cache->evict_device_prefix_cache());
        });
    if (!cleared.get()) {
      LOG(ERROR) << "Cannot suspend KV pages with live prefix-cache aliases.";
      return false;
    }
  }
  return model_residency_coordinator_->sleep(master_status_);
}

bool VLMMaster::requires_wakeup() const {
  return model_residency_coordinator_ != nullptr &&
         model_residency_coordinator_->is_suspended();
}

bool VLMMaster::wakeup(const WakeupOptions& options) {
  if (vlm_engine_ == nullptr) {
    LOG(ERROR) << "Wakeup is not supported for speculative engines.";
    return false;
  }
  WakeupOptions restore_options = options;
  restore_options.master_status = master_status_;
  return model_residency_coordinator_->wakeup(restore_options);
}

bool VLMMaster::link_p2p(const std::vector<std::string>& remote_addrs) {
  return distributed_worker_manager_->link_p2p(remote_addrs);
}

bool VLMMaster::unlink_p2p(const std::vector<std::string>& remote_addrs) {
  return distributed_worker_manager_->unlink_p2p(remote_addrs);
}

void VLMMaster::run() {
  if (!is_leader()) {
    Master::run();
    return;
  }

  const bool already_running = running_.load(std::memory_order_relaxed);
  if (already_running) {
    LOG(WARNING) << "VLMMaster is already running.";
    return;
  }

  running_.store(true, std::memory_order_relaxed);
  loop_thread_ = std::thread([this]() {
    running_.store(true, std::memory_order_relaxed);
    const auto timeout = absl::Milliseconds(500);
    while (!stoped_.load(std::memory_order_acquire) ||
           scheduler_->has_pending_prefetch()) {
      scheduler_->step(timeout);
    }
    running_.store(false, std::memory_order_relaxed);
  });

  if (!is_sleeping() && !requires_wakeup() &&
      !options_.enable_offline_inference() && !options_.enable_disagg_pd() &&
      !options_.disable_graph_warmup() && model_args_.image_token_id() != 0) {
    warmup_multimodal();
  }
}

void VLMMaster::warmup_multimodal() {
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

void VLMMaster::generate() {
  const bool already_running = running_.load(std::memory_order_relaxed);
  if (already_running) {
    LOG(WARNING) << "Generate is already running.";
    return;
  }

  running_.store(true, std::memory_order_relaxed);
  if (options_.enable_schedule_overlap()) {
    scheduler_->generate_with_schedule_overlap();
  } else {
    scheduler_->generate();
  }
  running_.store(false, std::memory_order_relaxed);
}

bool VLMMaster::start_profile() {
  return dispatch_engine([](auto* engine) { return engine->start_profile(); },
                         vlm_engine_.get(),
                         speculative_engine_.get());
}

bool VLMMaster::stop_profile() {
  return dispatch_engine([](auto* engine) { return engine->stop_profile(); },
                         vlm_engine_.get(),
                         speculative_engine_.get());
}

}  // namespace xllm
