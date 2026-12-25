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

#include "core/runtime/py_executor_impl.h"

#include <c10/util/ScopeExit.h>
#include <glog/logging.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/encoder_cache/encoder_cache.h"
#include "core/framework/model/mtp_topk_state.h"
#include "core/framework/model/seq_lens.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/multimodal/multimodal_utils.h"
#include "core/framework/sampling/logits_processor.h"
#include "core/framework/sampling/sampler.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/dp_utils.h"
#include "core/platform/platform.h"
#include "core/runtime/acl_graph_bucket_policy.h"
#include "core/runtime/executor.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/py_attention_metadata.h"
#include "core/util/pybind_helper.h"
#include "core/util/timer.h"
#include "models/llm/py_causal_lm.h"
#include "models/py_model_helper.h"
#include "platform/layer_synchronizer.h"

#if defined(USE_NPU)
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "platform/npu/npu_layer_synchronizer.h"
#include "platform/npu/py_device_capture_guard.h"
#endif

namespace py = pybind11;

namespace xllm {
namespace {

py::object py_layer_synchronizer(const ModelParams& params) {
#if defined(USE_NPU)
  if (const auto& synchronizer = params.parallel.layer_synchronizer) {
    return py::cast(synchronizer);
  }
#else
  (void)params;
#endif
  return py::none();
}

py::object mtp_topk_indices(const ModelParams& params) {
  if (params.mtp_topk_state != nullptr) {
    const auto tensor = params.mtp_topk_state->as_tensor();
    CHECK(tensor.has_value())
        << "Python model requires a single-tensor MTP top-k state";
    return py::cast(*tensor);
  }
  return py::none();
}

void register_xllm_runtime_module(py::module_& m) {
  register_attention_metadata_views(m);
  m.def(/*name=*/"apply_token_bitmask_inplace", &apply_token_bitmask_inplace);

  py::class_<LayerSynchronizer, std::shared_ptr<LayerSynchronizer>>(
      m, "HostKVLoadSynchronizer")
      .def("wait_group",
           &LayerSynchronizer::wait_layer_on_current_stream,
           py::call_guard<py::gil_scoped_release>())
      .def("size", &LayerSynchronizer::size);

  m.def("tp_all_reduce", [](torch::Tensor tensor) {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm != nullptr) {
      py_causal_lm->tp_all_reduce(tensor);
    }
    return tensor;
  });
  m.def("tp_all_gather", [](torch::Tensor tensor, int64_t dim) {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm != nullptr) {
      return py_causal_lm->tp_all_gather(tensor, dim);
    }
    return tensor;
  });
  m.def("dp_all_gather",
        [](torch::Tensor tensor,
           const std::vector<int32_t>& execution_token_counts) {
          PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
          if (py_causal_lm != nullptr) {
            return py_causal_lm->dp_all_gather(tensor, execution_token_counts);
          }
          return tensor;
        });
  m.def("moe_tp_all_reduce", [](torch::Tensor tensor) {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm != nullptr) {
      py_causal_lm->moe_tp_all_reduce(tensor);
    }
    return tensor;
  });
  m.def("moe_ep_all_reduce", [](torch::Tensor tensor) {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm != nullptr) {
      py_causal_lm->moe_ep_all_reduce(tensor);
    }
    return tensor;
  });
  m.def("eplb_batch_isend_irecv",
        [](py::list operation_types, py::list tensors, py::list remote_ranks) {
          PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
          CHECK(py_causal_lm != nullptr)
              << "EPLB P2P transfer requires an active PyCausalLM.";
          py_causal_lm->eplb_batch_isend_irecv(
              operation_types, tensors, remote_ranks);
        });
  m.def("eplb_wait_batch_isend_irecv", []() {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    CHECK(py_causal_lm != nullptr)
        << "EPLB P2P transfer requires an active PyCausalLM.";
    py_causal_lm->eplb_wait_batch_isend_irecv();
  });

#if defined(USE_NPU)
  py::class_<npu::PyDeviceCaptureGuard>(m, "DeviceCaptureLock")
      .def(py::init<int32_t>(), py::arg("device_index"))
      .def("__enter__",
           &npu::PyDeviceCaptureGuard::acquire,
           py::call_guard<py::gil_scoped_release>())
      .def("__exit__",
           [](npu::PyDeviceCaptureGuard& self,
              const py::object& /*unused*/,
              const py::object& /*unused*/,
              const py::object& /*unused*/) { self.release(); });

  py::class_<NPULayerEventRecorder, std::shared_ptr<NPULayerEventRecorder>>(
      m, "LayerSynchronizer")
      .def("record_event", [](NPULayerEventRecorder& self, int64_t layer_id) {
        int32_t device_id =
            static_cast<int32_t>(c10_npu::getCurrentNPUStream().device_index());
        return self.record_event(layer_id, device_id);
      });
#endif
}

void ensure_xllm_runtime_module() {
  py::module_ sys = py::module_::import("sys");
  py::dict modules = py::reinterpret_borrow<py::dict>(sys.attr("modules"));
  const py::str module_name("xllm_runtime");
  if (modules.contains(module_name)) {
    return;
  }

  py::object module_object =
      py::module_::import("types").attr("ModuleType")(module_name);
  py::module_ module = py::reinterpret_borrow<py::module_>(module_object);
  register_xllm_runtime_module(module);
  modules[module_name] = module;
}

torch::Tensor decode_positions(const torch::Tensor& positions) {
  if (positions.dim() != 2) {
    return positions;
  }
  // All three mRoPE axes coincide on decode.
  return positions.slice(/*dim=*/0, /*start=*/0, /*end=*/1)
      .squeeze(0)
      .contiguous();
}

}  // namespace

PyExecutorImpl::PyExecutorImpl(CausalLM* model,
                               const ModelArgs& args,
                               const torch::Device& device,
                               const runtime::Options& options)
    : py_causal_lm_(dynamic_cast<PyCausalLM*>(model)),
      device_(device),
      enable_mla_(args.enable_mla()),
      layerwise_split_(options.layerwise_split_size() > 1),
      query_width_(SpeculativeConfig::num_decode_tokens_per_req(
          options.num_speculative_tokens(),
          options.speculative_algorithm(),
          options.is_draft_engine())) {
  CHECK(py_causal_lm_ != nullptr) << "PyExecutorImpl requires PyCausalLM";
  const int64_t encoder_cache_bytes = options.encoder_cache_size_bytes(args);
  if (encoder_cache_bytes > 0) {
    encoder_cache_ = std::make_unique<EncoderCache>(encoder_cache_bytes);
  }
  py::gil_scoped_acquire gil;
  const py::object& parallel_config = py_causal_lm_->parallel_config();
  const int32_t kv_split_size =
      parallel_config["kv_split_size"].cast<int32_t>();
  context_parallel_ = parallel_config["cp_size"].cast<int32_t>() > 1;
  if (!enable_mla_ && kv_split_size > 1 && !context_parallel_) {
    kv_shard_layout_.emplace(options.block_size(),
                             kv_split_size,
                             parallel_config["kv_split_rank"].cast<int32_t>());
  }
  ensure_xllm_runtime_module();
  py::module_ executor_module =
      py::module_::import("xllm.python.model_executor.executor");
  py::dict executor_config =
      py_causal_lm_->model_config().attr(/*key=*/"copy")();
  executor_config["enable_vision"] = args.supports_multimodal();
  executor_config["kv_cache_dtype"] = options.kv_cache_dtype();
  executor_config["indexer_cache_dtype"] = options.indexer_cache_dtype();
  executor_config["block_size"] = options.block_size();
  executor_config["enable_mega_moe"] = py_causal_lm_->has_mega_moe();
  executor_config["enable_graph"] = options.enable_graph();
  executor_config["enable_torch_compile"] = options.enable_torch_compile();
  executor_config["enable_disagg_pd"] = options.enable_disagg_pd();
  executor_config["max_encoder_cache_size"] =
      encoder_cache_bytes / (1024 * 1024);
  executor_config["max_seqs_per_batch"] = options.max_seqs_per_batch();
  executor_config["acl_graph_decode_batch_size_limit"] =
      options.acl_graph_decode_batch_size_limit();
  executor_config["num_speculative_tokens"] = options.num_speculative_tokens();
  executor_config["speculative_algorithm"] = options.speculative_algorithm();
  executor_config["query_width"] = query_width_;
  executor_config["private_swa_window"] =
      options.is_draft_engine() &&
      SpeculativeConfig::is_dspark_algorithm(options.speculative_algorithm());
  executor_config["fixed_dp_graph_layout"] =
      args.model_type() == "deepseek_v41" && !options.is_draft_engine() &&
      options.num_speculative_tokens() > 0;
  executor_config["enable_probabilistic_draft"] =
      options.enable_probabilistic_draft();
  // Ordinary capacity graphs must capture all tiers before the first replay.
  if (options.task_type() == "generate" &&
      (!options.disable_graph_warmup() ||
       options.num_speculative_tokens() > 0) &&
      !context_parallel_ && kv_split_size == 1 &&
      parallel_config["dp_size"].cast<int32_t>() == 1 && !layerwise_split_) {
    executor_config["kv_capacity_mode"] =
        npu::kv_capacity_mode(args,
                              options.speculative_algorithm(),
                              options.num_speculative_tokens());
  }
  executor_config["enable_graph_mode_decode_no_padding"] =
      options.enable_graph_mode_decode_no_padding();
  executor_config["enable_graph_mm_encoder"] =
      options.enable_graph_mm_encoder() && !options.enable_offline_inference();
  // Draft workers prepare each step right before running it.
  executor_config["enable_graph_double_buffer"] =
      Platform::is_npu() && options.prepares_graph_input() &&
      !options.is_draft_engine();
  executor_config["mm_encoder_graph_capture_shapes"] =
      options.mm_encoder_graph_capture_shapes();
  py_executor_ = executor_module.attr("ModelExecutor")(
      py_causal_lm_->python_model(), executor_config, parallel_config);
  prepares_graph_input_ =
      py_executor_.attr("prepares_graph_input").cast<bool>();
  supports_layerwise_kv_load_ =
      py_executor_.attr("supports_layerwise_kv_load").cast<bool>();
}

PyExecutorImpl::~PyExecutorImpl() {
  if (PyCausalLM::active_instance() == py_causal_lm_) {
    PyCausalLM::set_active_instance(nullptr);
  }
  clear_python_object(py_executor_);
}

void PyExecutorImpl::bind_kv_caches(const std::vector<KVCache>& kv_caches) {
  py::gil_scoped_acquire gil;
  auto restore =
      c10::make_scope_exit([previous = PyCausalLM::active_instance()] {
        PyCausalLM::set_active_instance(previous);
      });
  PyCausalLM::set_active_instance(py_causal_lm_);
  py_executor_.attr(/*key=*/"bind_kv_caches")(
      build_python_kv_caches(kv_caches));
  // A backend may discover MLA at binding and switch to prepared slots.
  prepares_graph_input_ =
      py_executor_.attr("prepares_graph_input").cast<bool>();
}

void PyExecutorImpl::clear_multimodal_cache() {
  if (encoder_cache_ != nullptr) {
    encoder_cache_->clear();
  }
}

std::shared_ptr<layer::AttentionMetadata> PyExecutorImpl::resolve_attn_metadata(
    const ModelParams& params) {
  std::shared_ptr<layer::AttentionMetadata> metadata = params.attn_metadata;
  if (!metadata) {
    const layer::AttentionMetadataBuildOptions build_options{
        .materialize_fia_attn_mask_ = false,
        .skip_cu_seq_lens = Platform::is_npu()};
    metadata = std::make_shared<layer::AttentionMetadata>(
        layer::AttentionMetadataBuilder::build(params,
                                               enable_mla_,
                                               /*attn_mask=*/std::nullopt,
                                               device_,
                                               build_options));
  }
  if (kv_shard_layout_) {
    metadata->kv_shard_batch_metadata =
        layer::build_kv_shard_batch_metadata(*metadata, *kv_shard_layout_);
  }
  return metadata;
}

std::shared_ptr<layer::AttentionMetadata> PyExecutorImpl::claim_attn_metadata(
    const ModelParams& params) {
  CHECK(!layerwise_split_ || params.meta.batch_forward_type.is_decode())
      << "Python GLM5.2 layerwise split is decode-only";
  {
    std::lock_guard<std::mutex> lock(prepared_metadata_mutex_);
    if (prepared_batch_id_ == params.meta.batch_id &&
        prepared_attn_metadata_ != nullptr) {
      prepared_batch_id_ = -1;
      return std::move(prepared_attn_metadata_);
    }
  }
  return resolve_attn_metadata(params);
}

py::dict PyExecutorImpl::sampling_batch(const SamplingParameters& p) {
  py::dict batch;
  auto add = [&](const char* key, const torch::Tensor& value) {
    if (value.defined()) {
      batch[key] = value;
    }
  };
#define ADD_TENSOR(field) add(#field, p.field())
  ADD_TENSOR(min_token_ids);
  ADD_TENSOR(min_tokens_remaining);
  ADD_TENSOR(bad_words);
  ADD_TENSOR(bad_word_suffix);
  ADD_TENSOR(filter_bitmask);
  ADD_TENSOR(logits_bias);
  if (p.unique_token_ids().defined()) {
    ADD_TENSOR(prefix_tokens);
    ADD_TENSOR(frequency_penalties);
    ADD_TENSOR(presence_penalties);
    ADD_TENSOR(repetition_penalties);
    batch["unique_token_ids"] = p.unique_token_ids();
    ADD_TENSOR(unique_token_counts);
    ADD_TENSOR(unique_token_ids_lens);
  }
  if (!p.is_all_greedy()) {
    ADD_TENSOR(temperatures);
    ADD_TENSOR(min_p);
    ADD_TENSOR(top_k);
    ADD_TENSOR(top_p);
    if (p.sampling_mode() != SamplingMode::GREEDY) {
      batch["random"] = true;
      ADD_TENSOR(do_sample);
      ADD_TENSOR(seeds);
      ADD_TENSOR(seed_offsets);
    }
    if (p.logprobs()) {
      batch["max_top_logprobs"] = p.max_top_logprobs();
      if (ModelConfig::get_instance().enable_qwen3_reranker()) {
        batch["rerank_token_ids"] = py::make_tuple(kNoTokenId, kYesTokenId);
      }
    }
  }
#undef ADD_TENSOR
  return batch;
}

SampleOutput PyExecutorImpl::unpack_sample(const py::tuple& result) {
  SampleOutput sample;
  sample.next_tokens = tensor_from_python(result[0]);
  sample.logprobs = tensor_from_python(result[1]);
  sample.top_logprobs = tensor_from_python(result[2]);
  sample.top_tokens = tensor_from_python(result[3]);
  sample.selected_embeddings = tensor_from_python(result[4]);
  const double sampling = result[5].cast<double>();
  COUNTER_ADD(execution_latency_seconds_sampling, sampling);
  if (sample.next_tokens.defined() && sample.next_tokens.dim() == 2) {
    COUNTER_ADD(speculative_execution_latency_seconds_validation, sampling);
  }
  return sample;
}

PyExecutorImpl& PyExecutorImpl::from(Executor& executor) {
  auto* impl = dynamic_cast<PyExecutorImpl*>(executor.impl_.get());
  if (!impl) {
    throw std::invalid_argument(/*what_arg=*/"Expected a Python executor");
  }
  return *impl;
}

std::vector<torch::Tensor> PyExecutorImpl::sample(
    const torch::Tensor& hidden,
    const SamplingParameters& params,
    const torch::Tensor& query) {
  py::gil_scoped_acquire gil;
  Timer timer;
  auto result =
      py_executor_.attr(/*key=*/"sample")(hidden, sampling_batch(params), query)
          .cast<py::tuple>();
  const double sampling = result[1].cast<double>();
  COUNTER_ADD(execution_latency_seconds_model,
              timer.elapsed_seconds() - sampling);
  COUNTER_ADD(execution_latency_seconds_sampling, sampling);
  return result[0].cast<std::vector<torch::Tensor>>();
}

SampleOutput PyExecutorImpl::sample(
    const torch::Tensor& hidden,
    const SamplingParameters& params,
    const std::vector<torch::Tensor>& proposal) {
  py::gil_scoped_acquire gil;
  Timer timer;
  auto result =
      py_executor_
          .attr(/*key=*/"sample")(hidden, sampling_batch(params), proposal)
          .cast<py::tuple>();
  const double projection = timer.elapsed_seconds() - result[5].cast<double>();
  COUNTER_ADD(execution_latency_seconds_model, projection);
  COUNTER_ADD(speculative_execution_latency_seconds_target, projection);
  return unpack_sample(result);
}

void PyExecutorImpl::write_context_kv(const ModelParams& params,
                                      const torch::Tensor& hidden,
                                      const torch::Tensor& positions,
                                      const torch::Tensor& accepted) {
  py::gil_scoped_acquire gil;
  const auto& attention = params.attention.device;
  py::kwargs kwargs;
  auto slots = attention.new_cache_slots;
  if (accepted.defined()) {
    slots = slots.flatten().masked_fill(accepted.flatten() < 0, kPadSlotId);
  } else if (!params.multi_block_tables.empty()) {
    kwargs["swa"] = py::make_tuple(params.multi_block_tables.front(),
                                   attention.q_cu_seq_lens,
                                   attention.kv_seq_lens);
    const auto& starts = params.meta.swa_replay.decoder_starts;
    if (const size_t count = starts.size()) {
      const auto& host = params.attention.host;
      const auto lengths = util::q_seq_lens_view(host.q_cu_seq_lens);
      CHECK_EQ(count, lengths.size());
      std::vector<int32_t> tail(count);
      for (size_t i = 0; i < count; ++i) {
        tail[i] =
            std::clamp(host.kv_seq_lens[i] - starts[i], /*lo=*/0, lengths[i]);
      }
      kwargs["tail"] = tail;
    }
  }
  py_executor_.attr(/*key=*/"write_context_kv")(
      hidden, positions, slots, py_layer_synchronizer(params), **kwargs);
}

void PyExecutorImpl::set_parallel_kwargs(py::kwargs& kwargs,
                                         const ModelParams& params) const {
  if (context_parallel_ && !params.meta.batch_forward_type.is_decode()) {
    kwargs["execution_mode"] = "context_parallel";
  } else if (!params.meta.swa_replay.engram_history.empty() ||
             (params.parallel.dp_global_token_nums.size() > 1 &&
              !layer::all_dp_ranks_are_decode(params))) {
    kwargs["execution_mode"] = "no_graph";
  }
}

ModelOutput PyExecutorImpl::run(const torch::Tensor& tokens,
                                const torch::Tensor& positions,
                                std::vector<KVCache>& /*kv_caches*/,
                                ModelParams& params) {
  torch::NoGradGuard no_grad;
  PyCausalLM::set_active_instance(py_causal_lm_);

  const std::shared_ptr<layer::AttentionMetadata> attn_metadata =
      claim_attn_metadata(params);
  const auto& kv_load_synchronizer =
      params.parallel.layer_wise_load_synchronizer;
  const bool decode = params.meta.batch_forward_type.is_decode();
  const bool layerwise_kv_load =
      kv_load_synchronizer != nullptr && supports_layerwise_kv_load_ && !decode;
  if (kv_load_synchronizer) {
    VLOG(1) << "[HostKV][PythonLoad] batch_id=" << params.meta.batch_id
            << ", mode=" << (layerwise_kv_load ? "layerwise" : "wait_all")
            << ", groups=" << kv_load_synchronizer->size();
    if (!layerwise_kv_load) {
      CHECK(kv_load_synchronizer->wait_all_on_current_stream())
          << "Python model Host KV reload failed.";
    }
  }
  py::gil_scoped_acquire gil;

  py::object py_metadata =
      py::cast(PyAttentionMetadataView(attn_metadata, params, query_width_));
  COUNTER_INC(num_model_execution_total_eager);

  py::object input_embedding =
      optional_tensor(params.embedding.input_embedding);
  py::object deepstack_input_embeds = py::none();
  py::object topk_indices = mtp_topk_indices(params);
  const auto& execution_tokens = params.graph.input_tokens_override.defined()
                                     ? params.graph.input_tokens_override
                                     : tokens;

  // Full encoder outputs belong to the MM items; the shared gather selects
  // this step's chunk rows and builds modality masks before Python merges them.
  if (params.has_multimodal_input()) {
    auto& mm_data = params.multimodal->mm_data;
    if (encoder_cache_) {
      EncoderCacheLookupVisitor lookup(encoder_cache_.get());
      CHECK(mm_data.foreach (lookup));
    }
    EncoderInputGatherVisitor input_gather;
    CHECK(mm_data.foreach (input_gather));
    CHECK(input_gather.finish(mm_data));

    torch::Tensor pixel_values =
        mm_data.get<torch::Tensor>("pixel_values").value_or(torch::Tensor());
    torch::Tensor image_grid_thw =
        mm_data.get<torch::Tensor>("image_grid_thw").value_or(torch::Tensor());
    torch::Tensor pixel_values_videos =
        mm_data.get<torch::Tensor>("pixel_values_videos")
            .value_or(torch::Tensor());
    torch::Tensor video_grid_thw =
        mm_data.get<torch::Tensor>("video_grid_thw").value_or(torch::Tensor());

    torch::Tensor input_features =
        mm_data.get<torch::Tensor>("input_features").value_or(torch::Tensor());
    torch::Tensor speech_lengths =
        mm_data.get<torch::Tensor>("speech_lengths").value_or(torch::Tensor());
    CHECK_EQ(input_features.defined(), speech_lengths.defined())
        << "input_features and speech_lengths must be provided together";

    py::object top_model = py_causal_lm_->python_model();
    MMDict encoded;
    // Models whose image encoder needs every gathered multimodal key (e.g.
    // DeepSeek-OCR's separate global-view and crop tensors) expose
    // encode_with_inputs; they take over the whole batch dict and the
    // per-modality 2-argument encode branches below are skipped. The
    // pixel_values guard keeps chunked prefill safe: later chunks see their
    // image items already embedded, EncoderInputGatherVisitor skips them,
    // and the gathered dict is empty — encoding is skipped, and
    // EncoderEmbeddingGatherVisitor below re-slices the per-item embeddings
    // stored by the first chunk.
    if (py::hasattr(top_model, "encode_with_inputs") &&
        pixel_values.defined()) {
      py::dict inputs;
      for (const auto& [key, value] : mm_data.data()) {
        inputs[py::str(key)] = py::cast(value);
      }
      torch::Tensor raw =
          top_model.attr("encode_with_inputs")(inputs).cast<torch::Tensor>();
      encoded[get_embedding_key(MMType::IMAGE)] =
          split_by_token_nums(raw, get_mm_token_nums(mm_data, MMType::IMAGE));
    } else if (pixel_values.defined() && image_grid_thw.defined()) {
      torch::Tensor raw = top_model.attr("encode")(pixel_values, image_grid_thw)
                              .cast<torch::Tensor>();
      encoded[get_embedding_key(MMType::IMAGE)] =
          split_by_token_nums(raw, get_mm_token_nums(mm_data, MMType::IMAGE));
    }
    if (pixel_values_videos.defined() && video_grid_thw.defined()) {
      torch::Tensor raw =
          top_model.attr("encode")(pixel_values_videos, video_grid_thw)
              .cast<torch::Tensor>();
      encoded[get_embedding_key(MMType::VIDEO)] =
          split_by_token_nums(raw, get_mm_token_nums(mm_data, MMType::VIDEO));
    }
    if (input_features.defined()) {
      torch::Tensor audio_meta = mm_data.get<torch::Tensor>("audio_encode_meta")
                                     .value_or(torch::Tensor());
      CHECK(audio_meta.defined()) << "Missing audio encoder metadata";
      encoded[get_embedding_key(MMType::AUDIO)] =
          top_model.attr("encode")(input_features, speech_lengths, audio_meta)
              .cast<std::vector<torch::Tensor>>();
    }

    EncoderOutputScatterVisitor scatter(encoded);
    CHECK(mm_data.foreach (scatter));
    CHECK(scatter.finish());
    if (encoder_cache_) {
      EncoderCacheInsertVisitor insert(encoder_cache_.get());
      CHECK(mm_data.foreach (insert));
    }
    EncoderEmbeddingGatherVisitor gather(device_,
                                         mm_data.type(),
                                         params.attention.host.kv_seq_lens,
                                         params.attention.host.q_cu_seq_lens);
    CHECK(mm_data.foreach (gather));
    CHECK(gather.finish(mm_data));

    py::object image_embeds = optional_tensor(
        mm_data.get<torch::Tensor>(get_embedding_key(MMType::IMAGE)));
    py::object video_embeds = optional_tensor(
        mm_data.get<torch::Tensor>(get_embedding_key(MMType::VIDEO)));
    py::object audio_embeds = optional_tensor(
        mm_data.get<torch::Tensor>(get_embedding_key(MMType::AUDIO)));
    if (!image_embeds.is_none() || !video_embeds.is_none() ||
        !audio_embeds.is_none()) {
      py::kwargs embedding_kwargs;
      if (py::getattr(top_model, "accepts_visual_masks", py::bool_(false))
              .cast<bool>()) {
        embedding_kwargs["image_mask"] =
            optional_tensor(mm_data.get<torch::Tensor>("image|mask"));
        embedding_kwargs["video_mask"] =
            optional_tensor(mm_data.get<torch::Tensor>("video|mask"));
      }
      if (!audio_embeds.is_none()) {
        const auto audio_mask = mm_data.get<torch::Tensor>("audio|mask");
        CHECK(audio_mask.has_value());
        CHECK_EQ(audio_mask->numel(), execution_tokens.numel());
        embedding_kwargs["audio_embeds"] = audio_embeds;
        embedding_kwargs["audio_mask"] =
            audio_mask->view(execution_tokens.sizes());
      }
      py::object embeddings = top_model.attr("get_input_embeddings")(
          execution_tokens, image_embeds, video_embeds, **embedding_kwargs);
      input_embedding = embeddings.attr("input_embedding");
      deepstack_input_embeds = embeddings.attr("deepstack_input_embeds");
    }
  }

  torch::Tensor positions_arg =
      decode ? decode_positions(positions) : positions;
  py::object expert_load_data = optional_tensor(params.expert.expert_load_data);
  py::object eplb_decode_token_mask =
      optional_tensor(params.expert.eplb_decode_token_mask);

  py::kwargs execution_kwargs;
  if (!deepstack_input_embeds.is_none()) {
    execution_kwargs["deepstack_input_embeds"] = deepstack_input_embeds;
  }
  if (layerwise_kv_load) {
    execution_kwargs["kv_load_synchronizer"] = py::cast(kv_load_synchronizer);
    execution_kwargs["kv_load_layers_per_event"] =
        params.parallel.layers_per_event;
  }
  set_parallel_kwargs(execution_kwargs, params);
  py::object hidden_obj =
      py_executor_.attr("execute")(execution_tokens,
                                   positions_arg,
                                   py_metadata,
                                   input_embedding,
                                   py_layer_synchronizer(params),
                                   topk_indices,
                                   expert_load_data,
                                   eplb_decode_token_mask,
                                   params.meta.is_graph_warmup,
                                   **execution_kwargs);
  if (py::isinstance<py::tuple>(hidden_obj)) {
    py::tuple output = hidden_obj.cast<py::tuple>();
    CHECK(output.size() == 2 || output.size() == 3)
        << "Python model tuple output must be (hidden_states, "
           "aux_hidden_states) or (hidden_states, aux_hidden_states, "
           "mtp_topk_indices)";
    ModelOutput model_output(output[0].cast<torch::Tensor>());
    if (!output[1].is_none()) {
      model_output.aux_hidden_states = output[1].cast<torch::Tensor>();
    }
    if (output.size() == 3 && !output[2].is_none()) {
      model_output.mtp_topk_state =
          MtpTopkState::from_tensor(output[2].cast<torch::Tensor>());
    }
    return model_output;
  }
  return ModelOutput(hidden_obj.cast<torch::Tensor>());
}

void PyExecutorImpl::prepare_graph_input(const torch::Tensor& tokens,
                                         const torch::Tensor& positions,
                                         std::vector<KVCache>& /*kv_caches*/,
                                         ModelParams& params) {
  if (!prepares_graph_input_) {
    return;
  }
  torch::NoGradGuard no_grad;
  std::shared_ptr<layer::AttentionMetadata> attn_metadata =
      resolve_attn_metadata(params);
  {
    std::lock_guard<std::mutex> lock(prepared_metadata_mutex_);
    prepared_attn_metadata_ = attn_metadata;
    prepared_batch_id_ = params.meta.batch_id;
  }
  if (!params.meta.batch_forward_type.is_decode() ||
      !layer::all_dp_ranks_are_decode(params)) {
    return;
  }
  py::gil_scoped_acquire gil;
  PyCausalLM::set_active_instance(py_causal_lm_);
  py_executor_.attr("prepare_graph_input")(
      tokens,
      decode_positions(positions),
      py::cast(PyAttentionMetadataView(attn_metadata, params, query_width_)));
}

}  // namespace xllm
