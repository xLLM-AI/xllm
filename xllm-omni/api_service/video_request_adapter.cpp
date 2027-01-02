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

#include "xllm-omni/api_service/video_request_adapter.h"

#include <glog/logging.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm/core/util/binary_payload.h"
#include "xllm/core/util/pybind_helper.h"

namespace xllm_omni::api_service {
namespace py = pybind11;
namespace {

py::object parse_body(py::handle processor,
                      const butil::IOBuf& body,
                      const xllm::api_service::MultipartFormData* form) {
  py::list uploads;
  if (!form) {
    return processor.attr("parse")(py::bytes(body.to_string()), uploads);
  }
  py::dict fields;
  for (const auto& part : form->parts) {
    if (part.name == "media" || part.name == "input_reference") {
      uploads.append(py::bytes(part.value.to_string()));
    } else {
      fields[py::str(part.name)] = py::str(part.value.to_string());
    }
  }
  return processor.attr("parse")(fields, uploads);
}

void apply_cache_overrides(py::handle spec,
                           xllm::proto::VideoParameters& params) {
  if (auto enabled = spec.attr("enable_cache_dit"); !enabled.is_none()) {
    params.set_enable_cache_dit(enabled.cast<bool>());
  }
  auto cache = spec.attr("cache_dit_params");
  if (cache.is_none()) {
    return;
  }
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

const char* fill_video_request(py::handle spec,
                               const VideoRequestPolicy& policy,
                               ParsedVideoRequest& parsed) {
  parsed.num_outputs_per_prompt =
      spec.attr("num_outputs_per_prompt").cast<int32_t>();
  parsed.task = spec.attr("task").cast<std::string>();
  if (policy.validate_references) {
    size_t images = 0, videos = 0, audio = 0;
    for (auto item : spec.attr("media_sources")) {
      const std::string kind = item.attr("modality").cast<std::string>();
      images += kind == "image";
      videos += kind == "video";
      audio += kind == "audio";
    }
    if (const char* reason =
            policy.validate_references(images, videos, audio)) {
      return reason;
    }
  }

  parsed.size = spec.attr("size").cast<std::string>();
  parsed.num_frames = spec.attr("frames").cast<int32_t>();
  auto& request = parsed.request;
  request.set_model(spec.attr("model").cast<std::string>());
  request.mutable_input()->set_prompt(spec.attr("prompt").cast<std::string>());
  auto& params = *request.mutable_parameters();
  params.set_size(parsed.size);
  std::ranges::replace(*params.mutable_size(), 'x', '*');
  params.set_seed(spec.attr("seed").cast<int64_t>());
  params.set_num_inference_steps(
      spec.attr("num_inference_steps").cast<int32_t>());
  params.set_output_type("binary");
  params.set_fps(policy.fps);
  apply_cache_overrides(spec, params);

  DiTGenerationParams generation;
  std::tie(generation.width, generation.height) =
      spec.attr("dimensions").cast<std::pair<int32_t, int32_t>>();
  generation.num_frames = parsed.num_frames;
  generation.num_inference_steps = params.num_inference_steps();
  generation.video_fps = policy.fps;
  if (auto seconds = spec.attr("seconds"); !seconds.is_none()) {
    generation.use_exact_duration = true;
    generation.seconds = seconds.cast<int32_t>();
    params.set_seconds(generation.seconds);
  } else {
    params.set_num_frames(parsed.num_frames);
  }
  return policy.validate(generation);
}

xllm::BinaryPayload pack_media(py::handle spec,
                               xllm::proto::VideoInput& input) {
  butil::IOBuf media;
  for (auto item : spec.attr("media_sources")) {
    auto& source = *input.add_media_sources();
    source.set_type("binary");
    source.set_modality(item.attr("modality").cast<std::string>());
    if (auto name = item.attr("name"); !name.is_none()) {
      source.set_name(name.cast<std::string>());
    }
    const std::string_view data = item.attr("data").cast<std::string_view>();
    source.mutable_binary()->set_offset(media.size());
    source.mutable_binary()->set_length(data.size());
    media.append(data.data(), data.size());
    if (item.attr("use_audio").cast<bool>()) {
      // Both decoders read the same uploaded video bytes.
      auto& audio = *input.add_media_sources();
      audio = source;
      audio.set_modality("audio");
      audio.set_name("prompt_audio_in_video");
    }
  }
  return xllm::BinaryPayload(std::move(media));
}

void set_conditioning(py::handle spec,
                      py::handle result,
                      DiTInputParams& inputs,
                      bool& cache_hit) {
  auto [conditioning, tags, hit] =
      result.cast<std::tuple<py::object, std::vector<int64_t>, bool>>();
  if (!py::isinstance<py::dict>(conditioning)) {
    cache_hit = hit;
    inputs.tensor_sources.add("prompt_embed",
                              conditioning.cast<torch::Tensor>(),
                              {{"prompt_token_tags", std::move(tags)}});
    return;
  }

  // The shared encoder reads prompt metadata from input_ids on the worker.
  for (auto item : conditioning.cast<py::dict>()) {
    std::string name = item.first.cast<std::string>();
    xllm::TensorParameters metadata;
    if (name == "input_ids") {
      inputs.conditioning_key =
          spec.attr("conditioning_key").attr("hex")().cast<std::string>();
      metadata["prompt_token_tags"] = std::move(tags);
      metadata["conditioning_key"] = inputs.conditioning_key;
      if (hit) {
        metadata["probe_cache"] = true;
      }
    }
    inputs.encoder_inputs.add(std::move(name),
                              item.second.cast<torch::Tensor>().contiguous(),
                              std::move(metadata));
  }
}
}  // namespace

ParsedVideoRequest::~ParsedVideoRequest() {
  xllm::clear_python_object(cached_);
  xllm::clear_python_object(spec_);
}

VideoRequestAdapter::VideoRequestAdapter(const std::string& path,
                                         const std::string& model,
                                         VideoRequestPolicy policy)
    : policy_(std::move(policy)) {
  CHECK(Py_IsInitialized())
      << "Video prompt encoding requires the Python runtime";
  const auto& video_config = DiTVideoConfig::get_instance();
  py::gil_scoped_acquire gil;
  processor_ =
      py::module_::import(policy_.module)
          .attr("VideoRequestProcessor")(
              path,
              model,
              video_config.dit_video_encoder_device(),
              policy_.task,
              DiTModelConfig::get_instance().dit_generation_image_area_max(),
              video_config.dit_video_conditioning_cache_mib());
}

VideoRequestAdapter::~VideoRequestAdapter() {
  xllm::clear_python_object(processor_);
}

xllm::Status VideoRequestAdapter::parse(
    const butil::IOBuf& body,
    const xllm::api_service::MultipartFormData* form,
    ParsedVideoRequest& parsed) const {
  py::gil_scoped_acquire gil;
  try {
    parsed.spec_ = parse_body(processor_, body, form);
    if (const char* reason =
            fill_video_request(parsed.spec_, policy_, parsed)) {
      return {xllm::StatusCode::INVALID_ARGUMENT, reason};
    }
    // Avoid pinning shared visual inputs while the job waits in the host queue.
    if (!DiTVideoConfig::get_instance().uses_shared_encoder()) {
      parsed.cached_ = processor_.attr("lookup")(parsed.spec_);
      parsed.cache_hit = !parsed.cached_.is_none();
    }
    return {};
  } catch (const py::error_already_set& e) {
    if (e.matches(PyExc_ValueError) || e.matches(PyExc_TypeError) ||
        e.matches(PyExc_OverflowError) || e.matches(PyExc_RecursionError)) {
      return {xllm::StatusCode::INVALID_ARGUMENT,
              "Invalid video request or incompatible task"};
    }
    LOG(ERROR) << "Video request parsing failed: "
               << Py_TYPE(e.value().ptr())->tp_name;
    return {xllm::StatusCode::UNKNOWN, "Failed to parse video request"};
  } catch (const py::cast_error&) {
    return {xllm::StatusCode::INVALID_ARGUMENT, "Video parameter out of range"};
  }
}

xllm::Status VideoRequestAdapter::prepare(
    ParsedVideoRequest& parsed,
    DiTRequestParams& params,
    DiTRequestControl& control,
    const std::function<bool(size_t)>& reserve_media) const {
  py::gil_scoped_acquire gil;
  try {
    {
      auto media = pack_media(parsed.spec_, *parsed.request.mutable_input());
      py::gil_scoped_release release;
      params = DiTRequestParams(parsed.request,
                                parsed.x_request_id,
                                /*x_rtime=*/"",
                                media,
                                reserve_media);
    }
    if (!params.request_parse_status.ok()) {
      return params.request_parse_status;
    }
    if (control.cancelled.load()) {
      return {xllm::StatusCode::CANCELLED, "Cancelled before prompt encoding"};
    }
    control.stage.store(DiTRequestControl::Stage::ENCODING);
    py::object result = std::move(parsed.cached_);
    if (!parsed.cache_hit) {
      py::list decoded;
      for (const auto& source : params.input_params.media_sources.entries()) {
        decoded.append(
            py::make_tuple(source.name, source.tensor, source.parameters));
      }
      result = processor_.attr("encode")(parsed.spec_, decoded);
    }
    set_conditioning(
        parsed.spec_, result, params.input_params, parsed.cache_hit);
    return {};
  } catch (const py::error_already_set& e) {
    if (e.matches(PyExc_ValueError) || e.matches(PyExc_OverflowError)) {
      return {xllm::StatusCode::INVALID_ARGUMENT,
              "Invalid video conditioning inputs"};
    }
    LOG(ERROR) << "Video conditioning failed for " << parsed.x_request_id
               << ": " << Py_TYPE(e.value().ptr())->tp_name;
    return {xllm::StatusCode::UNKNOWN, "Video conditioning failed"};
  } catch (const py::cast_error&) {
    LOG(ERROR) << "Invalid video encoder output for " << parsed.x_request_id;
    return {xllm::StatusCode::UNKNOWN, "Invalid video encoder output"};
  }
}
}  // namespace xllm_omni::api_service
