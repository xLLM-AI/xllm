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

#include "xllm-omni/api_service/image_request_adapter.h"

#include <absl/strings/numbers.h>
#include <butil/strings/string_util.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <vector>

#include "xllm/api_service/multipart_form_data.h"
#include "xllm/core/framework/config/model_config.h"

namespace xllm_omni::api_service {
namespace {
using Json = nlohmann::json;
namespace py = pybind11;

const char* parse_request(const Json& body,
                          const std::string& model,
                          ImageRequest& parsed) {
  if (!body.is_object()) {
    return "Expected a JSON object";
  }
  if (body.contains("model") && body["model"] != model) {
    return "Unknown model";
  }
  parsed.request.set_model(model);
  auto* input = parsed.request.mutable_input();
  auto* params = parsed.request.mutable_parameters();
  params->set_seed(42);
  for (const auto& [key, value] : body.items()) {
    if (key == "model") {
      continue;
    }
    if (key == "prompt" || key == "negative_prompt") {
      if (!value.is_string()) {
        return "Expected a string prompt";
      }
      if (key == "prompt") {
        input->set_prompt(value.get<std::string>());
      } else {
        input->set_negative_prompt(value.get<std::string>());
      }
    } else if (key == "n") {
      if (!value.is_number_integer() || value < 1 || value > 10) {
        return "n must be an integer from 1 to 10";
      }
      parsed.count = value.get<int32_t>();
    } else if (key == "response_format") {
      if (value != "b64_json" && value != "url") {
        return "response_format must be b64_json or url";
      }
      parsed.urls = value == "url";
    } else if (key == "size") {
      if (!value.is_string()) {
        return "Expected size WxH";
      }
      const auto& size = value.get_ref<const std::string&>();
      const auto pos = size.find_first_of("x*");
      int32_t width, height;
      if (pos == std::string::npos ||
          !absl::SimpleAtoi(size.substr(0, pos), &width) ||
          !absl::SimpleAtoi(size.substr(pos + 1), &height) || width < 1 ||
          height < 1 || width > 4096 || height > 4096) {
        return "Expected size WxH with dimensions in [1, 4096]";
      }
      params->set_size(std::to_string(width) + "*" + std::to_string(height));
    } else if (key == "seed") {
      if (!value.is_number_integer() || value < 0 ||
          (value.is_number_unsigned() &&
           value.get<uint64_t>() > std::numeric_limits<int64_t>::max())) {
        return "seed must be a nonnegative int64";
      }
      params->set_seed(value.get<int64_t>());
    } else if (key == "num_inference_steps") {
      if (!value.is_number_integer() || value < 1 || value > 1000) {
        return "num_inference_steps must be in [1, 1000]";
      }
      params->set_num_inference_steps(value.get<int32_t>());
    } else if (key == "guidance_scale" || key == "true_cfg_scale") {
      if (!value.is_number() || !std::isfinite(value.get<float>())) {
        return "Expected a finite guidance scale";
      }
      if (key == "guidance_scale") {
        params->set_guidance_scale(value.get<float>());
      } else {
        params->set_true_cfg_scale(value.get<float>());
      }
    } else {
      return "Unsupported image parameter";
    }
  }
  if (input->prompt().find_first_not_of(" \t\r\n") == std::string::npos) {
    return "prompt is required";
  }
  if (params->seed() >
      std::numeric_limits<int64_t>::max() - (parsed.count - 1)) {
    return "seed plus n - 1 exceeds int64";
  }
  return nullptr;
}

xllm::Status parse_edit(const xllm::api_service::MultipartFormData& form,
                        const std::string& model,
                        ImageRequest& parsed) {
  using xllm::StatusCode;
  Json fields = Json::object();
  std::vector<size_t> parts;
  for (size_t i = 0; i < form.parts.size(); ++i) {
    const auto& part = form.parts[i];
    const auto& key = part.name;
    if (key == "image" || key == "image[]" || key == "mask" ||
        key == "mask_image" || key == "url" || key == "image_url") {
      parts.push_back(i);
      continue;
    }
    if (fields.contains(key) || !part.filename.empty()) {
      return {StatusCode::INVALID_ARGUMENT,
              "Unexpected file or duplicate form parameter"};
    }
    const std::string value = part.value.to_string();
    if (!butil::IsStringUTF8(value)) {
      return {StatusCode::INVALID_ARGUMENT, "Invalid UTF-8 form value"};
    }
    if (key == "n" || key == "seed" || key == "num_inference_steps" ||
        key == "guidance_scale" || key == "true_cfg_scale") {
      fields[key] = Json::parse(value, nullptr, false);
    } else {
      fields[key] = value;
    }
  }
  if (const char* reason = parse_request(fields, model, parsed)) {
    return {StatusCode::INVALID_ARGUMENT, reason};
  }
  py::gil_scoped_acquire gil;
  try {
    py::list sources;
    for (size_t index : parts) {
      const auto& part = form.parts[index];
      sources.append(py::make_tuple(part.name,
                                    !part.filename.empty(),
                                    py::bytes(part.value.to_string())));
    }
    const auto& origins =
        xllm::ModelConfig::get_instance().mm_allowed_media_origins();
    auto images = py::module_::import("xllm_omni.python.dit.image_edit")
                      .attr("load_images")(sources, origins);
    for (auto item : images) {
      auto pair = item.cast<py::tuple>();
      auto* source = parsed.request.mutable_input()->add_media_sources();
      source->set_name(pair[0].cast<std::string>());
      source->set_type("binary");
      const std::string bytes = pair[1].cast<std::string>();
      source->mutable_binary()->set_offset(parsed.payload.size());
      source->mutable_binary()->set_length(bytes.size());
      parsed.payload.append(bytes.data(), bytes.size());
    }
    return {};
  } catch (const py::error_already_set& e) {
    if (e.matches(PyExc_ValueError)) {
      return {StatusCode::INVALID_ARGUMENT,
              "Invalid image input or disallowed image URL"};
    }
    return {StatusCode::UNKNOWN, "Image processing failed"};
  }
}

}  // namespace

xllm::Status parse_image_request(brpc::Controller& ctrl,
                                 const std::string& model,
                                 bool edit,
                                 ImageRequest& parsed) {
  const auto& type = ctrl.http_request().content_type();
  const auto& body = ctrl.request_attachment();
  if (edit) {
    xllm::api_service::MultipartFormData form;
    auto status = xllm::api_service::parse_multipart_form_data(
        type, body, 32U << 20, form);
    if (!status.ok()) {
      return status;
    }
    return parse_edit(form, model, parsed);
  }
  const auto fields = Json::parse(body.to_string(), nullptr, false);
  if (ctrl.http_request().uri().path() != "/v1/images/generations" &&
      fields.contains("response_format") &&
      fields["response_format"] != "url") {
    return {xllm::StatusCode::INVALID_ARGUMENT,
            "Async jobs only support URL results"};
  }
  if (const char* reason = parse_request(fields, model, parsed)) {
    return {xllm::StatusCode::INVALID_ARGUMENT, reason};
  }
  return {};
}

}  // namespace xllm_omni::api_service
