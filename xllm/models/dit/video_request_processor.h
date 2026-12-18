/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <glog/logging.h>
#include <pybind11/stl.h>

#include <tuple>

#include "core/framework/config/dit_config.h"
#include "core/framework/request/dit_request_params.h"
#include "core/util/pybind_helper.h"
#include "models/dit/dit_model_policy.h"

namespace xllm {

class __attribute__((visibility("hidden"))) ParsedVideoRequest final {
 public:
  ~ParsedVideoRequest() {
    clear_python_object(cached);
    clear_python_object(spec);
  }
  pybind11::object cached;
  bool cache_hit = false;
  pybind11::object spec;
  std::string x_request_id;
  proto::VideoGenerationRequest request;
  int32_t num_frames = 0;
  int32_t num_outputs_per_prompt = 0;
  std::string task;
  std::string size;
};

class __attribute__((visibility("hidden"))) VideoRequestProcessor final {
 public:
  VideoRequestProcessor(const std::string& path,
                        const std::string& model,
                        const VideoRequestPolicy& policy)
      : policy_(policy) {
    CHECK(Py_IsInitialized())
        << "Video prompt encoding requires the Python runtime";
    const auto& config = DiTConfig::get_instance();
    pybind11::gil_scoped_acquire gil;
    python_processor_ = pybind11::module_::import(policy.module)
                            .attr("VideoRequestProcessor")(
                                path,
                                model,
                                config.dit_video_encoder_device(),
                                policy.task,
                                config.dit_generation_image_area_max(),
                                config.dit_video_conditioning_cache_mib());
  }
  ~VideoRequestProcessor() { clear_python_object(python_processor_); }

  const char* parse(pybind11::handle body,
                    pybind11::handle uploads,
                    ParsedVideoRequest& parsed_request) const {
    auto& spec = parsed_request.spec;
    spec = python_processor_.attr("parse")(body, uploads);
    parsed_request.num_outputs_per_prompt =
        spec.attr("num_outputs_per_prompt").cast<int32_t>();
    parsed_request.task = spec.attr("task").cast<std::string>();
    if (policy_.validate_references) {
      size_t images = 0, videos = 0, audio = 0;
      for (auto item : spec.attr("media_sources")) {
        const std::string kind = item.attr("modality").cast<std::string>();
        images += kind == "image";
        videos += kind == "video";
        audio += kind == "audio";
      }
      if (const char* reason =
              policy_.validate_references(images, videos, audio)) {
        return reason;
      }
    }
    parsed_request.size = spec.attr("size").cast<std::string>();
    parsed_request.num_frames = spec.attr("frames").cast<int32_t>();
    auto& request = parsed_request.request;
    request.set_model(spec.attr("model").cast<std::string>());
    request.mutable_input()->set_prompt(
        spec.attr("prompt").cast<std::string>());
    auto& params = *request.mutable_parameters();
    std::string size = parsed_request.size;
    std::ranges::replace(size, 'x', '*');
    params.set_size(std::move(size));
    params.set_seed(spec.attr("seed").cast<int64_t>());
    params.set_num_inference_steps(
        spec.attr("num_inference_steps").cast<int32_t>());
    params.set_output_type("binary");
    params.set_fps(policy_.fps);
    if (!spec.attr("enable_cache_dit").is_none()) {
      params.set_enable_cache_dit(spec.attr("enable_cache_dit").cast<bool>());
    }
    auto cache = spec.attr("cache_dit_params");
    if (!cache.is_none()) {
      auto& overrides = *params.mutable_cache_dit_params();
      if (auto v = cache.attr("fn_compute_blocks"); !v.is_none()) {
        overrides.set_fn_compute_blocks(v.cast<int32_t>());
      }
      if (auto v = cache.attr("bn_compute_blocks"); !v.is_none()) {
        overrides.set_bn_compute_blocks(v.cast<int32_t>());
      }
      if (auto v = cache.attr("max_warmup_steps"); !v.is_none()) {
        overrides.set_max_warmup_steps(v.cast<int32_t>());
      }
      if (auto v = cache.attr("residual_diff_threshold"); !v.is_none()) {
        overrides.set_residual_diff_threshold(v.cast<double>());
      }
      if (auto v = cache.attr("max_continuous_cached_steps"); !v.is_none()) {
        overrides.set_max_continuous_cached_steps(v.cast<int32_t>());
      }
      if (auto v = cache.attr("enable_taylorseer"); !v.is_none()) {
        overrides.set_enable_taylorseer(v.cast<bool>());
      }
      if (auto v = cache.attr("taylorseer_order"); !v.is_none()) {
        overrides.set_taylorseer_order(v.cast<int32_t>());
      }
      if (auto v = cache.attr("static_step_mask"); !v.is_none()) {
        overrides.set_static_step_mask(v.cast<std::string>());
      }
    }
    DiTGenerationParams generation;
    std::tie(generation.width, generation.height) =
        spec.attr("dimensions").cast<std::pair<int32_t, int32_t>>();
    generation.num_frames = parsed_request.num_frames;
    generation.num_inference_steps = params.num_inference_steps();
    generation.video_fps = params.fps();
    generation.use_exact_duration = !spec.attr("seconds").is_none();
    if (generation.use_exact_duration) {
      generation.seconds = spec.attr("seconds").cast<int32_t>();
      params.set_seconds(generation.seconds);
    } else {
      params.set_num_frames(parsed_request.num_frames);
    }
    if (const char* reason = policy_.validate(generation)) {
      return reason;
    }
    // Do not pin large cached visual inputs while waiting in the host queue.
    if (DiTConfig::get_instance().dit_video_encoder_device() != "shared") {
      parsed_request.cached = python_processor_.attr("lookup")(spec);
      parsed_request.cache_hit = !parsed_request.cached.is_none();
    }
    return nullptr;
  }

  Status prepare(ParsedVideoRequest& parsed_request,
                 DiTRequestParams& params,
                 DiTRequestControl& control,
                 const std::function<bool(size_t)>& reserve_media) const {
    namespace py = pybind11;
    py::gil_scoped_acquire gil;
    try {
      butil::IOBuf media;
      auto& input = *parsed_request.request.mutable_input();
      for (auto item : parsed_request.spec.attr("media_sources")) {
        auto& source = *input.add_media_sources();
        source.set_type("binary");
        source.set_modality(item.attr("modality").cast<std::string>());
        if (!item.attr("name").is_none()) {
          source.set_name(item.attr("name").cast<std::string>());
        }
        const std::string_view data =
            item.attr("data").cast<std::string_view>();
        source.mutable_binary()->set_offset(media.size());
        source.mutable_binary()->set_length(data.size());
        media.append(data.data(), data.size());
        if (item.attr("use_audio").cast<bool>()) {
          auto& audio = *input.add_media_sources();
          audio = source;
          audio.set_modality("audio");
          audio.set_name("prompt_audio_in_video");
        }
      }
      {
        py::gil_scoped_release release;
        params = DiTRequestParams(parsed_request.request,
                                  parsed_request.x_request_id,
                                  /*x_rtime=*/"",
                                  BinaryPayload(std::move(media)),
                                  reserve_media);
      }
      if (!params.request_parse_status.ok()) {
        return params.request_parse_status;
      }
      if (control.cancelled.load()) {
        return {StatusCode::CANCELLED, "Cancelled before prompt encoding"};
      }
      control.stage.store(DiTRequestControl::Stage::ENCODING);
      py::list decoded;
      for (const auto& source : params.input_params.media_sources.entries()) {
        decoded.append(
            py::make_tuple(source.name, source.tensor, source.parameters));
      }
      auto result =
          parsed_request.cache_hit
              ? std::move(parsed_request.cached)
              : python_processor_.attr("encode")(parsed_request.spec, decoded);
      const auto values = result.cast<py::tuple>();
      if (py::isinstance<py::dict>(values[0])) {
        auto& inputs = params.input_params.encoder_inputs;
        for (auto item : values[0].cast<py::dict>()) {
          auto name = item.first.cast<std::string>();
          TensorParameters metadata;
          if (name == "input_ids") {
            metadata["prompt_token_tags"] =
                values[1].cast<std::vector<int64_t>>();
            params.input_params.conditioning_key =
                parsed_request.spec.attr("conditioning_key")
                    .attr("hex")()
                    .cast<std::string>();
            metadata["conditioning_key"] = params.input_params.conditioning_key;
            if (values[2].cast<bool>()) {
              metadata["probe_cache"] = true;
            }
          }
          inputs.add(std::move(name),
                     item.second.cast<torch::Tensor>().contiguous(),
                     std::move(metadata));
        }
        return Status();
      }
      auto [embedding, tags, hit] =
          result.cast<std::tuple<torch::Tensor, std::vector<int64_t>, bool>>();
      parsed_request.cache_hit = hit;
      params.input_params.tensor_sources.add(
          "prompt_embed",
          std::move(embedding),
          {{"prompt_token_tags", std::move(tags)}});
      return Status();
    } catch (const py::error_already_set& e) {
      if (e.matches(PyExc_ValueError) || e.matches(PyExc_OverflowError)) {
        return {StatusCode::INVALID_ARGUMENT,
                "Invalid video conditioning inputs"};
      }
      LOG(ERROR) << "Video conditioning failed for "
                 << parsed_request.x_request_id << ": "
                 << Py_TYPE(e.value().ptr())->tp_name;
      return {StatusCode::UNKNOWN, "Video conditioning failed"};
    } catch (const py::cast_error&) {
      LOG(ERROR) << "Invalid video encoder output for "
                 << parsed_request.x_request_id;
      return {StatusCode::UNKNOWN, "Invalid video encoder output"};
    }
  }

 private:
  VideoRequestPolicy policy_;
  pybind11::object python_processor_;
};
}  // namespace xllm
