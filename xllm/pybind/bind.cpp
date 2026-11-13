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

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <torch/python.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "api_service/call.h"
#include "core/common/message.h"
#include "core/common/native_library.h"
#include "core/common/options.h"
#include "core/common/rate_limiter.h"
#include "core/common/types.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model_loader/hf_model_config.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/request/request_output.h"
#include "core/framework/request/request_params.h"
#include "core/framework/request/sample_slot.h"
#include "core/util/pybind_helper.h"
#include "models/model_registry.h"

namespace xllm {
namespace py = pybind11;
using namespace pybind11::literals;

namespace {

// Request handlers and output callbacks acquire the GIL. Joining those
// threads while Python holds the GIL in tp_dealloc would deadlock.
struct OfflineMasterDeleter {
  void operator()(Master* master) const {
    py::gil_scoped_release release;
    delete master;
  }
};

using OfflineMaster = std::unique_ptr<LLMMaster, OfflineMasterDeleter>;

// Like the HTTP entry point, each offline submission transfers one slot
// per input to the request factory, including its error paths.
void admit_requests(Master& master,
                    size_t count,
                    size_t param_count,
                    std::optional<size_t> media_count = std::nullopt) {
  if (param_count != 1 && param_count != count) {
    throw std::invalid_argument(
        "Expected one set of parameters or one per input.");
  }
  if (media_count && *media_count != count) {
    throw std::invalid_argument("Expected one media payload per input.");
  }
  if (count == 0) {
    return;
  }
  const Status status = master.get_rate_limiter()->acquire(count);
  if (!status.ok()) {
    throw std::runtime_error(status.message());
  }
}

template <typename Input>
void submit_request(LLMMaster& master,
                    Input input,
                    std::optional<std::vector<int32_t>> tokens,
                    RequestParams params,
                    std::optional<Call*> call,
                    OutputCallback callback) {
  admit_requests(master, 1, 1);
  master.handle_request(std::move(input),
                        std::move(tokens),
                        std::move(params),
                        call,
                        std::move(callback));
}

template <typename Input>
void submit_batch(LLMMaster& master,
                  std::vector<Input> inputs,
                  std::vector<RequestParams> params,
                  BatchOutputCallback callback) {
  admit_requests(master, inputs.size(), params.size());
  master.handle_batch_request(
      std::move(inputs), std::move(params), std::move(callback));
}

void bind_generation_methods(py::class_<LLMMaster, OfflineMaster>& master) {
  master
      .def("handle_request",
           &submit_request<std::string>,
           py::call_guard<py::gil_scoped_release>())
      .def("handle_request",
           &submit_request<ChatMessages>,
           py::call_guard<py::gil_scoped_release>())
      .def("handle_batch_request",
           &submit_batch<std::string>,
           py::call_guard<py::gil_scoped_release>())
      .def("handle_batch_request",
           &submit_batch<ChatMessages>,
           py::call_guard<py::gil_scoped_release>())
      .def("run", &LLMMaster::run, py::call_guard<py::gil_scoped_release>())
      .def("generate",
           &LLMMaster::generate,
           py::call_guard<py::gil_scoped_release>())
      .def("options",
           &LLMMaster::options,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "build_sample_slots",
          [](const LLMMaster& self,
             const std::string& request_id,
             const std::string& prompt,
             const std::string& literal) {
            std::vector<SampleSlot> sample_slots;
            const bool ok = xllm::build_sample_slots(
                request_id, prompt, literal, self.tokenizer(), &sample_slots);
            return std::make_pair(ok, sample_slots);
          },
          py::arg("request_id"),
          py::arg("prompt"),
          py::arg("literal"),
          py::call_guard<py::gil_scoped_release>())
      .def("get_rate_limiter",
           &LLMMaster::get_rate_limiter,
           py::return_value_policy::reference_internal,
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace

PYBIND11_MODULE(xllm_export, m) {
  load_native_libraries();

  // 1. export Options
  py::class_<Options>(m, "Options")
      .def(py::init())
      .def(py::init([](const std::string& model_path,
                       bool language_model_only,
                       const std::string& extension_impl,
                       const std::string& model_impl) {
             const auto model = resolve_checkpoint_model(
                 model_path, language_model_only, extension_impl, model_impl);
             if (model.model_type.empty()) {
               throw py::value_error(
                   /*what_arg=*/"LLM requires a config.json with model_type");
             }
             if (!ModelRegistry::get_model_args_loader(
                     canonical_model_registration_name(model.model_type))) {
               throw py::value_error("Unsupported model_type: " +
                                     model.model_type);
             }
             auto options = std::make_unique<Options>();
             options->model_path(model_path)
                 .multimodal(model.multimodal)
                 .extension_impl(extension_impl)
                 .model_impl(model_impl);
             return options;
           }),
           py::arg(/*name=*/"model_path"),
           py::arg(/*name=*/"language_model_only") = false,
           py::arg(/*name=*/"extension_impl") = "",
           py::arg(/*name=*/"model_impl") = "")
      .def_readwrite("model_path", &Options::model_path_)
      .def_readwrite("random_seed", &Options::random_seed_)
      .def_readwrite("model_impl", &Options::model_impl_)
      .def_readwrite("extension_impl", &Options::extension_impl_)
      .def_readwrite("draft_model_path", &Options::draft_model_path_)
      .def_readonly("multimodal", &Options::multimodal_)
      .def_readwrite("limit_image_per_prompt",
                     &Options::limit_image_per_prompt_)
      .def_readwrite("block_size", &Options::block_size_)
      .def_readwrite("max_cache_size", &Options::max_cache_size_)
      .def_readwrite("max_memory_utilization",
                     &Options::max_memory_utilization_)
      .def_readwrite("enable_prefix_cache", &Options::enable_prefix_cache_)
      .def_readwrite("max_encoder_cache_size",
                     &Options::max_encoder_cache_size_)
      .def_readwrite("enable_return_mm_full_embeddings",
                     &Options::enable_return_mm_full_embeddings_)
      .def_readwrite("enable_return_embedding_modality_tags",
                     &Options::enable_return_embedding_modality_tags_)
      .def_readwrite("max_processor_cache_items",
                     &Options::max_processor_cache_items_)
      .def_readwrite("max_tokens_per_batch", &Options::max_tokens_per_batch_)
      .def_readwrite("max_seqs_per_batch", &Options::max_seqs_per_batch_)
      .def_readwrite("max_tokens_per_chunk_for_prefill",
                     &Options::max_tokens_per_chunk_for_prefill_)
      .def_property(
          "num_speculative_tokens",
          [](const Options& options) {
            return options.num_speculative_tokens();
          },
          [](Options& options, int32_t value) {
            options.num_speculative_tokens(value);
          })
      .def_readwrite("speculative_algorithm", &Options::speculative_algorithm_)
      .def_readwrite("num_request_handling_threads",
                     &Options::num_request_handling_threads_)
      .def_readwrite("max_concurrent_requests",
                     &Options::max_concurrent_requests_)
      .def_readwrite("enable_json_object_output",
                     &Options::enable_json_object_output_)
      .def_readwrite("communication_backend", &Options::communication_backend_)
      .def_readwrite("rank_tablefile", &Options::rank_tablefile_)
      .def_readwrite("expert_parallel_degree",
                     &Options::expert_parallel_degree_)
      .def_readwrite("task_type", &Options::task_type_)
      .def_readwrite("audio_max_upload_file_mb",
                     &Options::audio_max_upload_file_mb_)
      .def_readwrite("audio_max_decode_duration_s",
                     &Options::audio_max_decode_duration_s_)
      .def_readwrite("enable_chunked_prefill",
                     &Options::enable_chunked_prefill_)
      .def_readwrite("enable_dp_fair_token_budget",
                     &Options::enable_dp_fair_token_budget_)
      .def_readwrite("enable_mix_batch", &Options::enable_mix_batch_)
      .def_readwrite("prefill_scheduling_memory_usage_threshold",
                     &Options::prefill_scheduling_memory_usage_threshold_)
      .def_readwrite("chunked_match_frequency",
                     &Options::chunked_match_frequency_)
      .def_readwrite("aggressive_coeff", &Options::aggressive_coeff_)
      .def_readwrite("enable_starve_prevent", &Options::enable_starve_prevent_)
      .def_readwrite("starve_threshold", &Options::starve_threshold_)
      .def_readwrite("enable_flashcomm1", &Options::enable_flashcomm1_)
      .def_readwrite("flashcomm1_min_prefill_tokens",
                     &Options::flashcomm1_min_prefill_tokens_)
      .def_readwrite("enable_mmrs_fusion", &Options::enable_mmrs_fusion_)
      .def_readwrite("mmrs_comm_mode", &Options::mmrs_comm_mode_)
      .def_readwrite("master_node_addr", &Options::master_node_addr_)
      .def_readwrite("nnodes", &Options::nnodes_)
      .def_readwrite("node_rank", &Options::node_rank_)
      .def_readwrite("dp_size", &Options::dp_size_)
      .def_readwrite("cp_size", &Options::cp_size_)
      .def_readwrite("kv_split_size", &Options::kv_split_size_)
      .def_readwrite("layerwise_split_size", &Options::layerwise_split_size_)
      .def_readwrite("enable_mm_encoder_dp", &Options::enable_mm_encoder_dp_)
      .def_readwrite("ep_size", &Options::ep_size_)
      .def_readwrite("instance_name", &Options::instance_name_)
      .def_readwrite("enable_disagg_pd", &Options::enable_disagg_pd_)
      .def_readwrite("enable_schedule_overlap",
                     &Options::enable_schedule_overlap_)
      .def_readwrite("reasoning_parser", &Options::reasoning_parser_)
      .def_readwrite("instance_role", &Options::instance_role_)
      .def_readwrite("kv_cache_transfer_mode",
                     &Options::kv_cache_transfer_mode_)
      .def_readwrite("transfer_listen_port", &Options::transfer_listen_port_)
      .def_readwrite("disable_ttft_profiling",
                     &Options::disable_ttft_profiling_)
      .def_readwrite("enable_online_profile", &Options::enable_online_profile_)
      .def_readwrite("profile_backend", &Options::profile_backend_)
      .def_readwrite("profile_dir", &Options::profile_dir_)
      .def_readwrite("enable_graph", &Options::enable_graph_)
      .def_readwrite("enable_torch_compile", &Options::enable_torch_compile_)
      .def_readwrite("enable_dsa_multi_stream",
                     &Options::enable_dsa_multi_stream_)
      .def_readwrite("enable_attn_dp_weight_sharding",
                     &Options::enable_attn_dp_weight_sharding_)
      .def_readwrite("disable_graph_warmup", &Options::disable_graph_warmup_)
      .def_readwrite("enable_fia_decode", &Options::enable_fia_decode_)
      .def_readwrite("enable_graph_vmm_pool", &Options::enable_graph_vmm_pool_)
      .def_readwrite("enable_graph_mm_encoder",
                     &Options::enable_graph_mm_encoder_)
      .def_readwrite("mm_encoder_graph_capture_shapes",
                     &Options::mm_encoder_graph_capture_shapes_)
      .def_readwrite("acl_graph_decode_batch_size_limit",
                     &Options::acl_graph_decode_batch_size_limit_)
      .def_readwrite("enable_graph_double_buffer",
                     &Options::enable_graph_double_buffer_)
      .def_readwrite("enable_graph_mode_decode_no_padding",
                     &Options::enable_graph_mode_decode_no_padding_)
      .def_readwrite("enable_prefill_piecewise_graph",
                     &Options::enable_prefill_piecewise_graph_)
      .def_readwrite("max_tokens_for_graph_mode",
                     &Options::max_tokens_for_graph_mode_)
      .def_readwrite("enable_offline_inference",
                     &Options::enable_offline_inference_)
      .def_readwrite("disable_log_stats", &Options::disable_log_stats_)
      .def_readwrite("spawn_worker_path", &Options::spawn_worker_path_)
      .def_readwrite("enable_shm", &Options::enable_shm_)
      .def_readwrite("input_shm_size", &Options::input_shm_size_)
      .def_readwrite("output_shm_size", &Options::output_shm_size_)
      .def_readwrite("is_local", &Options::is_local_)
      .def_readwrite("kv_cache_dtype", &Options::kv_cache_dtype_)
      .def_readwrite("indexer_cache_dtype", &Options::indexer_cache_dtype_);

  // Offline generation inputs and admission
  py::class_<Message>(m, "Message")
      .def(py::init<std::string, std::string>(),
           py::arg("role"),
           py::arg("content"))
      .def_readwrite("role", &Message::role)
      .def_readwrite("content", &Message::content)
      .def_readwrite("reasoning_content", &Message::reasoning_content);
  py::class_<RateLimiter>(m, "RateLimiter")
      .def("is_sleeping", &RateLimiter::is_sleeping)
      .def("get_num_concurrent_requests",
           &RateLimiter::get_num_concurrent_requests);
  // 3. export SampleSlot
  py::class_<SampleSlot>(m, "SampleSlot")
      .def(py::init())
      .def_readwrite("request_id", &SampleSlot::request_id)
      .def_readwrite("sample_id", &SampleSlot::sample_id)
      .def_readwrite("token_position", &SampleSlot::token_position);

  // 4. export RequestParams
  py::class_<RequestParams>(m, "RequestParams")
      .def(py::init())
      .def(py::init([](py::kwargs kwargs) {
        RequestParams params;
        py::object obj = py::cast(params);
        for (const auto& item : kwargs) {
          if (!py::isinstance<py::str>(item.first)) {
            throw py::type_error("Keyword argument name must be a string");
          }
          py::setattr(obj, item.first, item.second);
        }
        return obj.cast<RequestParams>();
      }))
      .def("validate",
           [](const RequestParams& params) {
             params.verify_params([](RequestOutput output) -> bool {
               throw py::value_error(output.status->message());
             });
           })
      .def_readwrite("request_id", &RequestParams::request_id)
      .def_readwrite("service_request_id", &RequestParams::service_request_id)
      .def_readwrite("x_request_id", &RequestParams::x_request_id)
      .def_readwrite("x_request_time", &RequestParams::x_request_time)
      .def_readwrite("max_tokens", &RequestParams::max_tokens)
      .def_readwrite("n", &RequestParams::n)
      .def_readwrite("best_of", &RequestParams::best_of)
      .def_readwrite("echo", &RequestParams::echo)
      .def_readwrite("frequency_penalty", &RequestParams::frequency_penalty)
      .def_readwrite("presence_penalty", &RequestParams::presence_penalty)
      .def_readwrite("repetition_penalty", &RequestParams::repetition_penalty)
      .def_readwrite("temperature", &RequestParams::temperature)
      .def_readwrite("top_p", &RequestParams::top_p)
      .def_readwrite("min_p", &RequestParams::min_p)
      .def_readwrite("seed", &RequestParams::seed)
      .def_readwrite("min_tokens", &RequestParams::min_tokens)
      .def_readwrite("logit_bias", &RequestParams::logit_bias)
      .def_readwrite("allowed_token_ids", &RequestParams::allowed_token_ids)
      .def_readwrite("bad_words", &RequestParams::bad_words)
      .def_readwrite("top_k", &RequestParams::top_k)
      .def_readwrite("logprobs", &RequestParams::logprobs)
      .def_readwrite("top_logprobs", &RequestParams::top_logprobs)
      .def_readwrite("skip_special_tokens", &RequestParams::skip_special_tokens)
      .def_readwrite("include_stop_str_in_output",
                     &RequestParams::include_stop_str_in_output)
      .def_readwrite("ignore_eos", &RequestParams::ignore_eos)
      .def_readwrite("is_embeddings", &RequestParams::is_embeddings)
      .def_readwrite("stop", &RequestParams::stop)
      .def_readwrite("stop_token_ids", &RequestParams::stop_token_ids)
      .def_readwrite("add_special_tokens", &RequestParams::add_special_tokens)
      .def_readwrite("is_sample_request", &RequestParams::is_sample_request)
      .def_readwrite("sample_slots", &RequestParams::sample_slots);

  // 4. export Usage
  py::class_<Usage>(m, "Usage")
      .def(py::init())
      .def_readwrite("num_prompt_tokens", &Usage::num_prompt_tokens)
      .def_readwrite("num_generated_tokens", &Usage::num_generated_tokens)
      .def_readwrite("num_total_tokens", &Usage::num_total_tokens)
      .def_readwrite("num_cached_tokens", &Usage::num_cached_tokens)
      .def_property_readonly(
          "prompt_tokens",
          [](const Usage& self) { return self.num_prompt_tokens; })
      .def_property_readonly(
          "completion_tokens",
          [](const Usage& self) { return self.num_generated_tokens; })
      .def_property_readonly(
          "total_tokens",
          [](const Usage& self) { return self.num_total_tokens; })
      .def_property_readonly("cached_tokens", [](const Usage& self) {
        return self.num_cached_tokens;
      });
  // 5. export RequestOutput
  py::class_<RequestOutput>(m, "RequestOutput")
      .def(py::init())
      .def_readwrite("request_id", &RequestOutput::request_id)
      .def_readwrite("service_request_id", &RequestOutput::service_request_id)
      .def_readwrite("prompt", &RequestOutput::prompt)
      .def_readwrite("status", &RequestOutput::status)
      .def_readwrite("outputs", &RequestOutput::outputs)
      .def_readwrite("usage", &RequestOutput::usage)
      .def_readwrite("finished", &RequestOutput::finished)
      .def_readwrite("cancelled", &RequestOutput::cancelled);

  // 6. export StatusCode
  py::enum_<StatusCode>(m, "StatusCode")
      .value("OK", StatusCode::OK)
      .value("CANCELLED", StatusCode::CANCELLED)
      .value("UNKNOWN", StatusCode::UNKNOWN)
      .value("INVALID_ARGUMENT", StatusCode::INVALID_ARGUMENT)
      .value("DEADLINE_EXCEEDED", StatusCode::DEADLINE_EXCEEDED)
      .value("RESOURCE_EXHAUSTED", StatusCode::RESOURCE_EXHAUSTED)
      .export_values();

  // 7. export Status
  py::class_<Status>(m, "Status")
      .def(py::init<StatusCode, const std::string&>(),
           py::arg("code"),
           py::arg("message"))
      .def_property_readonly("code", &Status::code)
      .def_property_readonly("message", &Status::message)
      .def_property_readonly("ok", &Status::ok)
      .def("__repr__", [](const Status& self) {
        if (self.message().empty()) {
          return "Status(code={})"_s.format(self.code());
        }
        return "Status(code={}, message={!r})"_s.format(self.code(),
                                                        self.message());
      });

  // 8. export LogProbData
  py::class_<LogProbData>(m, "LogProbData")
      .def(py::init())
      .def_readwrite("token", &LogProbData::token)
      .def_readwrite("token_id", &LogProbData::token_id)
      .def_readwrite("logprob", &LogProbData::logprob)
      .def_readwrite("finished_token", &LogProbData::finished_token)
      .def("__repr__", [](const LogProbData& self) {
        return "LogProbData(token={!r}, token_id={}, logprob={})"_s.format(
            self.token, self.token_id, self.logprob);
      });

  // 9. export LogProb
  py::class_<LogProb, LogProbData>(m, "LogProb")
      .def(py::init())
      .def_readwrite("top_logprobs", &LogProb::top_logprobs)
      .def("__repr__", [](const LogProb& self) {
        return "LogProb(token={!r}, token_id={}, logprob={})"_s.format(
            self.token, self.token_id, self.logprob);
      });

  // 10. export SequenceOutput
  py::class_<SequenceOutput>(m, "SequenceOutput")
      .def(py::init())
      .def_readwrite("index", &SequenceOutput::index)
      .def_readwrite("text", &SequenceOutput::text)
      .def_readwrite("embedding", &SequenceOutput::embedding)
      .def_readwrite("token_ids", &SequenceOutput::token_ids)
      .def_readwrite("finish_reason", &SequenceOutput::finish_reason)
      .def_readwrite("logprobs", &SequenceOutput::logprobs)
      .def_readwrite("embeddings", &SequenceOutput::embeddings)
      .def("__repr__", [](const SequenceOutput& self) {
        return "SequenceOutput({}: {!r})"_s.format(self.index, self.text);
      });

  // 11. export MMType
  py::enum_<MMType::Value>(m, "MMType")
      .value("NONE", MMType::Value::NONE)
      .value("IMAGE", MMType::Value::IMAGE)
      .value("VIDEO", MMType::Value::VIDEO)
      .value("AUDIO", MMType::Value::AUDIO)
      .export_values();

  // 12. export MMData
  py::class_<MMData>(m, "MMData")
      .def(py::init<int, const MMDict&>(), py::arg("ty"), py::arg("data"))
      .def("get",
           [](const MMData& self, const MMKey& key) -> py::object {
             return optional_tensor(self.get<torch::Tensor>(key));
           })
      .def("get_list",
           [](const MMData& self, const MMKey& key) -> py::object {
             auto value = self.get<std::vector<torch::Tensor>>(key);
             if (value.has_value()) {
               return py::cast(value.value());
             }
             return py::none();
           })
      .def("__repr__", [](const MMData& self) {
        std::stringstream ss;
        ss << "MMData(" << self.type() << ": " << self.size() << " items)";
        return ss.str();
      });

  // 13. export LLMMaster
  // The offline Python API has no command-line flags, so Options.model_impl
  // is the only way to select the Python model executor there. Mirror it into
  // startup ModelConfig before Master captures it. Legacy loaders still
  // read ModelConfig.
  py::class_<LLMMaster, OfflineMaster> llm(m, "LLMMaster");
  bind_generation_methods(llm);
  llm.def("supports_multimodal", &LLMMaster::supports_multimodal);
  llm.def(py::init([](const Options& options) {
            if (!options.model_impl().empty()) {
              ModelConfig::get_instance().model_impl(options.model_impl());
            }
            return OfflineMaster(new LLMMaster(options));
          }),
          py::arg("options"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "handle_batch_request",
          [](LLMMaster& master,
             std::vector<std::string> prompts,
             std::vector<MMData> data,
             std::vector<RequestParams> params,
             BatchOutputCallback callback) {
            admit_requests(master, prompts.size(), params.size(), data.size());
            master.handle_batch_request(std::move(prompts),
                                        std::move(data),
                                        std::move(params),
                                        std::move(callback));
          },
          py::call_guard<py::gil_scoped_release>())
      // Offline-only entry aligned with vllm-ascend: prompts are used as-is
      // without re-applying the chat template. The online serving path keeps
      // applying the chat template via the messages-based request path.
      .def(
          "handle_batch_request_with_image_urls",
          [](LLMMaster& master,
             std::vector<std::string> prompts,
             std::vector<std::vector<std::string>> urls,
             std::vector<RequestParams> params,
             BatchOutputCallback callback) {
            admit_requests(master, prompts.size(), params.size(), urls.size());
            master.handle_batch_request_with_image_urls(std::move(prompts),
                                                        std::move(urls),
                                                        std::move(params),
                                                        std::move(callback));
          },
          py::call_guard<py::gil_scoped_release>())
      .def("__repr__", [](const LLMMaster& self) {
        return "LLMMaster({})"_s.format(self.options());
      });
}

}  // namespace xllm
