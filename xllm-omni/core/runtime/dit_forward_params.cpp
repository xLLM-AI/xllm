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

#include "xllm-omni/core/runtime/dit_forward_params.h"

#include <glog/logging.h>

#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "xllm-omni/core/framework/request/dit_input_sources.h"
#include "xllm-omni/proto/dit.pb.h"
#include "xllm/core/util/tensor_codec.h"
#include "xllm/core/util/utils.h"
#include "xllm/proto/tensor.pb.h"

namespace xllm_omni {

namespace {

std::optional<std::pair<torch::Tensor, xllm::TensorParameters>>
parse_named_tensor(const xllm::proto::Tensor& proto_tensor,
                   std::string_view source_name) {
  torch::Tensor tensor = xllm::util::proto_to_torch(proto_tensor);
  if (!tensor.defined()) {
    LOG(ERROR) << "Failed to deserialize named tensor: " << source_name;
    return std::nullopt;
  }
  std::optional<xllm::TensorParameters> parameters =
      proto_to_tensor_parameters(proto_tensor);
  if (!parameters.has_value()) {
    return std::nullopt;
  }
  return std::make_pair(std::move(tensor), std::move(*parameters));
}

template <typename Source, typename ProtoSource>
bool serialize_named_tensor(const Source& source, ProtoSource* proto_source) {
  proto_source->set_name(source.name);
  if (!source.tensor.defined() || !source.tensor.device().is_cpu() ||
      !source.tensor.is_contiguous() ||
      !xllm::util::torch_to_proto(source.tensor,
                                  proto_source->mutable_tensor()) ||
      !tensor_parameters_to_proto(source.parameters,
                                  proto_source->mutable_tensor())) {
    LOG(ERROR) << "Failed to serialize named tensor: " << source.name;
    return false;
  }
  return true;
}

}  // namespace

bool DiTForwardInput::to_proto(
    xllm::proto::DiTForwardInput* proto_input) const {
  if (proto_input == nullptr) {
    return false;
  }

  xllm::proto::DiTForwardInput encoded_input;
  encoded_input.set_batch_size(model_params.batch_size);
  encoded_input.mutable_conditioning_request_ids()->Add(
      model_params.conditioning_request_ids.begin(),
      model_params.conditioning_request_ids.end());
  encoded_input.set_stage(
      static_cast<xllm::proto::DiTForwardInput::Stage>(model_params.stage));
  encoded_input.mutable_prompts()->Add(model_params.prompts.begin(),
                                       model_params.prompts.end());
  encoded_input.mutable_prompts_2()->Add(model_params.prompts_2.begin(),
                                         model_params.prompts_2.end());
  encoded_input.mutable_negative_prompts()->Add(
      model_params.negative_prompts.begin(),
      model_params.negative_prompts.end());
  encoded_input.mutable_negative_prompts_2()->Add(
      model_params.negative_prompts_2.begin(),
      model_params.negative_prompts_2.end());
  encoded_input.mutable_media_sources()->Reserve(
      static_cast<int32_t>(model_params.media_sources.size()));
  for (const MediaNamedTensor& source : model_params.media_sources.entries()) {
    xllm::proto::MediaNamedTensor* proto_source =
        encoded_input.mutable_media_sources()->Add();
    proto_source->set_modality(source.modality);
    if (!serialize_named_tensor(source, proto_source)) {
      return false;
    }
  }
  encoded_input.mutable_tensor_sources()->Reserve(
      static_cast<int32_t>(model_params.tensor_sources.size()));
  for (const NamedTensor& source : model_params.tensor_sources.entries()) {
    if (!serialize_named_tensor(source, encoded_input.add_tensor_sources())) {
      return false;
    }
  }
  if (!model_params.generation_params.to_proto(
          encoded_input.mutable_generation_params())) {
    LOG(ERROR) << "Failed to serialize generation params";
    return false;
  }
  proto_input->Swap(&encoded_input);
  return true;
}

bool DiTForwardInput::from_proto(
    const xllm::proto::DiTForwardInput& proto_input) {
  if (!xllm::proto::DiTForwardInput::Stage_IsValid(proto_input.stage())) {
    return false;
  }
  DiTForwardInput decoded_input;
  decoded_input.model_params.batch_size = proto_input.batch_size();
  decoded_input.model_params.conditioning_request_ids.assign(
      proto_input.conditioning_request_ids().begin(),
      proto_input.conditioning_request_ids().end());
  decoded_input.model_params.stage =
      static_cast<DiTModelParams::Stage>(proto_input.stage());
  decoded_input.model_params.prompts.assign(proto_input.prompts().begin(),
                                            proto_input.prompts().end());
  decoded_input.model_params.prompts_2.assign(proto_input.prompts_2().begin(),
                                              proto_input.prompts_2().end());
  decoded_input.model_params.negative_prompts.assign(
      proto_input.negative_prompts().begin(),
      proto_input.negative_prompts().end());
  decoded_input.model_params.negative_prompts_2.assign(
      proto_input.negative_prompts_2().begin(),
      proto_input.negative_prompts_2().end());
  const auto append_media_source = [&decoded_input](const auto& proto_source,
                                                    std::string modality) {
    std::optional<std::pair<torch::Tensor, xllm::TensorParameters>> source =
        parse_named_tensor(proto_source.tensor(), proto_source.name());
    if (!source.has_value()) {
      return false;
    }
    decoded_input.model_params.media_sources.add(proto_source.name(),
                                                 std::move(modality),
                                                 std::move(source->first),
                                                 std::move(source->second));
    return true;
  };
  for (const xllm::proto::MediaNamedTensor& proto_source :
       proto_input.media_sources()) {
    if (!append_media_source(proto_source, proto_source.modality())) {
      return false;
    }
  }
  decoded_input.model_params.tensor_sources.entries().reserve(
      proto_input.tensor_sources_size());
  for (const xllm::proto::NamedTensor& proto_source :
       proto_input.tensor_sources()) {
    std::optional<std::pair<torch::Tensor, xllm::TensorParameters>> source =
        parse_named_tensor(proto_source.tensor(), proto_source.name());
    if (!source.has_value()) {
      return false;
    }
    decoded_input.model_params.tensor_sources.add(proto_source.name(),
                                                  std::move(source->first),
                                                  std::move(source->second));
  }
  if (!decoded_input.model_params.generation_params.from_proto(
          proto_input.generation_params())) {
    LOG(ERROR) << "Failed to deserialize generation params";
    return false;
  }
  *this = std::move(decoded_input);
  return true;
}

bool DiTForwardOutput::to_proto(
    xllm::proto::DiTForwardOutput* proto_output) const {
  if (proto_output == nullptr) {
    return false;
  }

  xllm::proto::DiTForwardOutput encoded_output;
  auto* proto_tensors = encoded_output.mutable_tensors()->mutable_tensors();
  proto_tensors->Reserve(static_cast<int32_t>(tensors.size()));
  for (const torch::Tensor& tensor : tensors) {
    if (!tensor.defined() || !tensor.device().is_cpu() ||
        !tensor.is_contiguous() ||
        !xllm::util::torch_to_proto(tensor, proto_tensors->Add())) {
      LOG(ERROR) << "Failed to serialize DiT output tensor";
      return false;
    }
  }
  auto* proto_audio_tensors =
      encoded_output.mutable_audio_tensors()->mutable_tensors();
  proto_audio_tensors->Reserve(static_cast<int32_t>(audio_tensors.size()));
  for (const torch::Tensor& tensor : audio_tensors) {
    if (!tensor.defined() || !tensor.device().is_cpu() ||
        !tensor.is_contiguous() ||
        !xllm::util::torch_to_proto(tensor, proto_audio_tensors->Add())) {
      LOG(ERROR) << "Failed to serialize DiT audio output tensor";
      return false;
    }
  }
  proto_output->Swap(&encoded_output);
  return true;
}

bool DiTForwardOutput::from_proto(
    const xllm::proto::DiTForwardOutput& proto_output) {
  DiTForwardOutput decoded_output;
  const auto& proto_tensors = proto_output.tensors().tensors();
  decoded_output.tensors.reserve(proto_tensors.size());
  for (const xllm::proto::Tensor& proto_tensor : proto_tensors) {
    torch::Tensor tensor = xllm::util::proto_to_torch(proto_tensor);
    if (!tensor.defined()) {
      LOG(ERROR) << "Failed to deserialize DiT output tensor";
      return false;
    }
    decoded_output.tensors.emplace_back(std::move(tensor));
  }
  const auto& proto_audio_tensors = proto_output.audio_tensors().tensors();
  decoded_output.audio_tensors.reserve(proto_audio_tensors.size());
  for (const xllm::proto::Tensor& proto_tensor : proto_audio_tensors) {
    torch::Tensor tensor = xllm::util::proto_to_torch(proto_tensor);
    if (!tensor.defined()) {
      LOG(ERROR) << "Failed to deserialize DiT audio output tensor";
      return false;
    }
    decoded_output.audio_tensors.emplace_back(std::move(tensor));
  }
  *this = std::move(decoded_output);
  return true;
}

}  // namespace xllm_omni
