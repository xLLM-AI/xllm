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

#include "xllm-omni/core/runtime/py_dit_model.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm-omni/core/framework/model_context/dit_model_context.h"
#include "xllm-omni/core/framework/model_policy/dit_model_policy.h"
#include "xllm/core/framework/parallel_state/parallel_state.h"
#include "xllm/core/framework/parallel_state/process_group.h"
#include "xllm/core/util/pybind_helper.h"
#include "xllm/models/py_model_helper.h"

namespace xllm_omni {
namespace py = pybind11;

namespace {
int32_t group_rank(const xllm::ProcessGroup* group) {
  return group == nullptr ? 0 : group->rank();
}

int32_t group_size(const xllm::ProcessGroup* group) {
  return group == nullptr ? 1 : group->world_size();
}

py::dict build_generation_params(const DiTGenerationParams& params) {
  py::dict result;
  result["enable_cache_dit"] = params.enable_cache_dit;
  py::dict cache;
  cache["Fn_compute_blocks"] = params.cache_dit_params.fn_compute_blocks;
  cache["Bn_compute_blocks"] = params.cache_dit_params.bn_compute_blocks;
  cache["max_warmup_steps"] = params.cache_dit_params.max_warmup_steps;
  cache["residual_diff_threshold"] =
      params.cache_dit_params.residual_diff_threshold;
  cache["max_continuous_cached_steps"] =
      params.cache_dit_params.max_continuous_cached_steps;
  cache["enable_taylorseer"] = params.cache_dit_params.enable_taylorseer;
  cache["taylorseer_order"] = params.cache_dit_params.taylorseer_order;
  if (!params.cache_dit_params.static_step_mask.empty()) {
    cache["static_step_mask"] = params.cache_dit_params.static_step_mask;
  }
  result["cache_dit_params"] = std::move(cache);
  result["width"] = params.width;
  result["height"] = params.height;
  result["num_inference_steps"] = params.num_inference_steps;
  result["true_cfg_scale"] = params.true_cfg_scale;
  result["guidance_scale"] = params.guidance_scale;
  result["num_images_per_prompt"] = params.num_images_per_prompt;
  result["num_videos_per_prompt"] = params.num_videos_per_prompt;
  result["seed"] = params.seed;
  result["seed_is_set"] = params.seed_is_set;
  result["max_sequence_length"] = params.max_sequence_length;
  result["strength"] = params.strength;
  result["audio_sampling_rate"] = params.audio_sampling_rate;
  result["num_frames"] = params.num_frames;
  result["video_fps"] = params.video_fps;
  result["guidance_scale_2"] = params.guidance_scale_2;
  result["seconds"] = params.seconds;
  result["use_exact_duration"] = params.use_exact_duration;
  result["boundary_ratio"] = params.boundary_ratio;
  result["flow_shift"] = params.flow_shift;
  return result;
}
}  // namespace

PyDiTModel::PyDiTModel(const DiTModelContext& context)
    : device_(context.tensor_options.device()) {
  const DiTModelCapabilities& policy = DiTModelPolicy::resolve(context);
  const auto& parallel = context.parallel;
  xllm::ProcessGroup* const tp = parallel.tp.get();
  xllm::ProcessGroup* const sp = parallel.sp.get();
  xllm::ProcessGroup* const vae = parallel.vae.get();

  xllm::ensure_embedded_python();
  const torch::DeviceGuard device_guard(device());
  py::gil_scoped_acquire gil;
  py::object pipeline_class =
      py::module_::import("xllm_omni.python.dit.registry")
          .attr("get_pipeline_class")(context.model_type);
  const DiTConfig& config = DiTConfig::get_instance();
  const bool minimax_h3 = policy.minimax_h3;
  py::kwargs pipeline_args;
  if (policy.image_vae_options) {
    pipeline_args["vae_image_size"] = config.dit_vae_image_size();
    pipeline_args["vae_tiling"] = config.dit_enable_vae_tiling();
  }
  if (policy.wan_vae) {
    pipeline_args["vae_decode_dtype"] = config.dit_vae_decode_dtype();
  }
  if (policy.dual_transformer) {
    pipeline_args["dual_transformer"] =
        context.loader.has_component("transformer_2");
  }
  pipeline_args["laser_attention_enabled"] =
      config.dit_laser_attention_enabled();
#if defined(USE_NPU)
  if (policy.wan_vae && group_size(tp) > 1) {
    pipeline_args["tp_comm_name"] = py::cpp_function([tp]() {
      py::gil_scoped_release release;
      return tp->hccl_comm_name(/*init_comm=*/true);
    });
  }
  if (policy.sparse_attention && config.dit_sparse_attention_enabled()) {
    py::dict rainfusion;
    rainfusion["version"] = config.dit_sparse_attention_version();
    rainfusion["sparsity"] = config.dit_sparse_attention_sparsity();
    rainfusion["start_step"] = config.dit_sparse_attention_sparse_start_step();
    pipeline_args["rainfusion"] = std::move(rainfusion);
  }
  if (policy.online_quantization) {
    py::dict quantization;
    for (const char* component : {"transformer", "transformer_ref"}) {
      if (!context.loader.has_component(component)) {
        continue;
      }
      const xllm::QuantArgs& args = context.loader.get_quant_args(component);
      if (!args.quant_method().empty() || !args.quant_descs().empty()) {
        quantization[component] =
            py::make_tuple(args.quant_method(), args.quant_descs());
      }
    }
    pipeline_args["component_quantization"] = std::move(quantization);
    pipeline_args["w8a8_enabled"] = config.w8a8_dynamic_enabled();
  }
  if (minimax_h3) {
    pipeline_args["video_vae_fp16"] = config.dit_vae_decode_dtype() == "fp16";
  }
#endif
  auto bind_encoder_tp = [&pipeline_args](xllm::ProcessGroup* group) {
    pipeline_args["encoder_tp"] =
        py::make_tuple(group_rank(group),
                       group_size(group),
                       py::cpp_function([group](torch::Tensor input) {
                         py::gil_scoped_release release;
                         return xllm::parallel_state::reduce(input, group);
                       }));
  };
  if (policy.minimax_h3_image) {
    bind_encoder_tp(parallel.world.get());
  }
  if (minimax_h3) {
    if (config.dit_video_encoder_device() == "shared") {
      const int32_t size = config.encoder_group_size(
          parallel.world_size, parallel.sizes.text_encoder_tp);
      pipeline_args["conditioning_cache_mib"] =
          config.dit_video_conditioning_cache_mib();
      pipeline_args["encoder_rank"] = parallel.rank;
      pipeline_args["encoder_offload"] = config.dit_video_encoder_offload();
      pipeline_args["encoder_broadcast"] = py::cpp_function(
          [world = parallel.world.get()](torch::Tensor tensor, int32_t root) {
            py::gil_scoped_release release;
            world->broadcast(tensor, root);
          });
      if ((config.dit_video_encoder_parallel() != "tp" &&
           config.dit_video_encoder_parallel() != "auto") ||
          parallel.rank < size) {
        xllm::ProcessGroup* group = size == parallel.world_size
                                        ? parallel.world.get()
                                        : parallel.text_encoder_tp.get();
        CHECK_EQ(group_size(group), size);
        bind_encoder_tp(group);
      }
    }
    pipeline_args["rainfusion_enabled"] =
        config.dit_minimax_h3_rainfusion_enabled();
    pipeline_args["rainfusion_wide"] = config.dit_minimax_h3_rainfusion_wide();
    pipeline_args["task_type"] = config.dit_h3_task_type();
    pipeline_args["tp_broadcast"] =
        py::cpp_function([tp](const torch::Tensor& input, int32_t root_rank) {
          torch::Tensor tensor = input.contiguous();
          if (tp != nullptr) {
            py::gil_scoped_release release;
            tp->broadcast(tensor, root_rank);
          }
          return tensor;
        });
  }
  if (minimax_h3 && config.dit_h3_task_type() == "ref2va") {
    if (config.dit_minimax_h3_vae_decoder_partition()) {
      CHECK_EQ(group_rank(tp), group_rank(vae) % 2)
          << "MiniMax-H3 video VAE decoder partition requires each TP2 pair to "
             "own adjacent VAE ranks";
      pipeline_args["vae_decoder_partition"] = true;
      pipeline_args["vae_barrier"] = py::cpp_function([vae]() {
        py::gil_scoped_release release;
        if (vae != nullptr) {
          vae->barrier();
        }
      });
    }
  }
  if (policy.sp_communication_overlap && group_size(sp) > 1 &&
      config.dit_sp_communication_overlap()) {
    pipeline_args["sp_exchange_async"] =
        py::cpp_function([sp](const torch::Tensor& input, bool scatter_heads) {
          const int32_t scatter_dim = scatter_heads ? 2 : 1;
          const int32_t gather_dim = scatter_heads ? 1 : 2;
          std::function<torch::Tensor()> work;
          {
            py::gil_scoped_release release;
            work = xllm::parallel_state::all_to_all_4D(
                input, scatter_dim, gather_dim, /*async_ops=*/true, sp);
          }
          return py::cpp_function([work = std::move(work)]() mutable {
            py::gil_scoped_release release;
            return work();
          });
        });
  }
  pipeline_ = pipeline_class(
      c10::str(device()),
      parallel.rank == 0,
      group_rank(tp),
      group_size(tp),
      group_rank(sp),
      group_size(sp),
      group_rank(vae),
      group_size(vae),
      py::cpp_function([tp](torch::Tensor input) {
        py::gil_scoped_release release;
        return xllm::parallel_state::reduce(input, tp);
      }),
      py::cpp_function([tp](const torch::Tensor& input) {
        py::gil_scoped_release release;
        return xllm::parallel_state::gather(input, tp, /*dim=*/-1);
      }),
      py::cpp_function([sp](const torch::Tensor& input) {
        py::gil_scoped_release release;
        return xllm::parallel_state::gather(input, sp, /*dim=*/1);
      }),
      py::cpp_function([sp](const torch::Tensor& input, bool scatter_heads) {
        py::gil_scoped_release release;
        const int32_t scatter_dim = scatter_heads ? 2 : 1;
        const int32_t gather_dim = scatter_heads ? 1 : 2;
        return xllm::parallel_state::all_to_all_4D(
            input, scatter_dim, gather_dim, /*async_ops=*/false, sp)();
      }),
      py::cpp_function([vae](const torch::Tensor& input) {
        py::gil_scoped_release release;
        if (vae == nullptr || vae->world_size() == 1) {
          return input.unsqueeze(0);
        }
        return vae->allgather_base_sync(input);
      }),
      **pipeline_args);
#if defined(USE_NPU)
  if ((minimax_h3 || policy.minimax_h3_image) && group_size(tp) > 1) {
    pipeline_.attr("set_tp_collectives")(
        py::cpp_function([tp]() {
          py::gil_scoped_release release;
          return tp->hccl_comm_name(/*init_comm=*/true);
        }),
        py::cpp_function([tp](const torch::Tensor& input) {
          py::gil_scoped_release release;
          return tp->allgather_base_sync(input).flatten(0, 1);
        }));
  }
#endif
  if (config.enable_cache_dit() && policy.cache_dit == CacheDiTMode::PRELOAD) {
    py::module_::import("xllm_omni.python.dit.cache_dit.runtime")
        .attr("load_cache_dit")();
  }
  if (policy.supports_cache_dit()) {
    pipeline_.attr("set_cache_reduce_mean")(
        py::cpp_function([tp, sp](torch::Tensor stats) {
          py::gil_scoped_release release;
          stats = xllm::parallel_state::reduce(stats, tp);
          stats = xllm::parallel_state::reduce(stats, sp);
          return stats.div_(group_size(tp) * group_size(sp));
        }));
  }
}

PyDiTModel::~PyDiTModel() { xllm::clear_python_object(pipeline_); }

void PyDiTModel::load_model(DiTModelLoader& loader) {
  const torch::DeviceGuard device_guard(device());
  using ComponentLoad = std::tuple<std::string, bool, bool>;
  const auto components = [this]() {
    py::gil_scoped_acquire gil;
    xllm::ensure_xllm_weight_loader_module();
    return pipeline_.attr("checkpoint_components")()
        .cast<std::vector<ComponentLoad>>();
  }();
  const std::vector<std::unique_ptr<xllm::StateDict>> no_weights;
  for (const auto& [name, required, load_weights] : components) {
    if (!loader.has_component(name)) {
      CHECK(!required) << "Missing Python DiT component " << name;
      continue;
    }
    auto component = loader.take_component_loader(name);
    const auto& state_dicts =
        load_weights ? component->get_state_dicts() : no_weights;
    py::gil_scoped_acquire gil;
    py::list shards;
    // Python consumes the borrowed StateDict views within load_component.
    for (const auto& state_dict : state_dicts) {
      shards.append(py::cast(xllm::PyStateDict(state_dict.get()),
                             py::return_value_policy::move));
    }
    pipeline_.attr("load_component")(
        name, component->model_weights_path(), shards);
  }
  LOG(INFO) << "Loaded Python DiT model " << loader.get_model_type() << " on "
            << device();
}

DiTForwardOutput PyDiTModel::forward(const DiTModelParams& params) {
  py::gil_scoped_acquire gil;
  py::object progress_callback = py::none();
  if (params.progress_callback) {
    progress_callback = py::cpp_function(
        [callback = params.progress_callback](int32_t step, int32_t total) {
          py::gil_scoped_release release;
          return callback(step, total);
        });
  }
  if (params.stage == DiTModelParams::Stage::RELEASE) {
    for (const auto& id : params.conditioning_request_ids) {
      pipeline_.attr("release_conditioning")(id);
    }
    return {};
  }
  if (params.stage == DiTModelParams::Stage::ENCODE) {
    py::dict inputs;
    for (const auto& source : params.tensor_sources.entries()) {
      inputs[py::str(source.name)] = source.tensor;
    }
    const auto& metadata =
        params.tensor_sources.get_named_tensor("input_ids")->get().parameters;
    const bool hit =
        pipeline_
            .attr("prepare_conditioning")(
                inputs,
                std::get<std::string>(metadata.at("conditioning_key")),
                params.conditioning_request_ids,
                metadata.contains("probe_cache"),
                progress_callback)
            .cast<bool>();
    return DiTForwardOutput{
        .tensors = {torch::tensor({static_cast<int64_t>(hit)}, torch::kLong)}};
  }
  py::dict batch;
  batch["batch_size"] = params.batch_size;
  batch["prompts"] = py::cast(params.prompts);
  batch["prompts_2"] = py::cast(params.prompts_2);
  batch["negative_prompts"] = py::cast(params.negative_prompts);
  batch["negative_prompts_2"] = py::cast(params.negative_prompts_2);
  if (params.progress_callback) {
    batch["progress_callback"] = progress_callback;
  }
  batch["generation_params"] =
      build_generation_params(params.generation_params);

  py::list tensor_sources;
  for (const NamedTensor& source : params.tensor_sources.entries()) {
    tensor_sources.append(
        py::make_tuple(source.name, source.tensor, source.parameters));
  }
  batch["tensor_sources"] = std::move(tensor_sources);

  py::list media_sources;
  for (const MediaNamedTensor& source : params.media_sources.entries()) {
    media_sources.append(py::make_tuple(
        source.name, source.modality, source.tensor, source.parameters));
  }
  batch["media_sources"] = std::move(media_sources);

  auto [tensors, audio_tensors] =
      pipeline_.attr("forward")(batch)
          .cast<std::tuple<std::vector<torch::Tensor>,
                           std::vector<torch::Tensor>>>();
  return DiTForwardOutput{.tensors = std::move(tensors),
                          .audio_tensors = std::move(audio_tensors)};
}

}  // namespace xllm_omni
