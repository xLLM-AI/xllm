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

#include "xllm-diffusion/runtime/dit_forward_params.h"

#include <glog/logging.h>

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/util/tensor_codec.h"
#include "dit.pb.h"
#include "tensor.pb.h"
#include "xllm-diffusion/request/dit_input_sources.h"

namespace xllm {
namespace {

bool encode_tensor(const torch::Tensor& tensor, proto::Tensor* encoded) {
  return tensor.defined() && tensor.device().is_cpu() &&
         tensor.is_contiguous() && util::torch_to_proto(tensor, encoded);
}

template <typename Source, typename ProtoSources>
bool encode_sources(const std::vector<Source>& sources, ProtoSources* encoded) {
  encoded->Reserve(static_cast<int32_t>(sources.size()));
  for (const auto& source : sources) {
    auto* item = encoded->Add();
    item->set_name(source.name);
    if constexpr (std::is_same_v<Source, MediaNamedTensor>) {
      item->set_modality(source.modality);
    }
    auto* tensor = item->mutable_tensor();
    if (!encode_tensor(source.tensor, tensor) ||
        !tensor_parameters_to_proto(source.parameters, tensor)) {
      LOG(ERROR) << "Failed to serialize named tensor: " << source.name;
      return false;
    }
  }
  return true;
}

template <typename ProtoSources, typename Source>
bool decode_sources(const ProtoSources& encoded, std::vector<Source>& sources) {
  sources.reserve(encoded.size());
  for (const auto& item : encoded) {
    auto& source = sources.emplace_back();
    source.name = item.name();
    if constexpr (std::is_same_v<Source, MediaNamedTensor>) {
      source.modality = item.modality();
    }
    source.tensor = util::proto_to_torch(item.tensor());
    if (!source.tensor.defined()) {
      LOG(ERROR) << "Failed to deserialize named tensor: " << item.name();
      return false;
    }
    auto parameters = proto_to_tensor_parameters(item.tensor());
    if (!parameters) {
      return false;
    }
    source.parameters = std::move(*parameters);
  }
  return true;
}

bool encode_tensors(const std::vector<torch::Tensor>& tensors,
                    proto::TensorList* encoded) {
  encoded->mutable_tensors()->Reserve(static_cast<int32_t>(tensors.size()));
  for (const auto& tensor : tensors) {
    if (!encode_tensor(tensor, encoded->add_tensors())) {
      LOG(ERROR) << "Failed to serialize DiT output tensor";
      return false;
    }
  }
  return true;
}

bool decode_tensors(const proto::TensorList& encoded,
                    std::vector<torch::Tensor>& tensors) {
  tensors.reserve(encoded.tensors_size());
  for (const auto& item : encoded.tensors()) {
    auto tensor = util::proto_to_torch(item);
    if (!tensor.defined()) {
      LOG(ERROR) << "Failed to deserialize DiT output tensor";
      return false;
    }
    tensors.push_back(std::move(tensor));
  }
  return true;
}

}  // namespace

bool DiTForwardInput::to_proto(proto::DiTForwardInput* proto_input) const {
  if (proto_input == nullptr) {
    return false;
  }

  proto::DiTForwardInput encoded_input;
  encoded_input.set_batch_size(model_params.batch_size);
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
  if (!encode_sources(model_params.media_sources.entries(),
                      encoded_input.mutable_media_sources()) ||
      !encode_sources(model_params.tensor_sources.entries(),
                      encoded_input.mutable_tensor_sources())) {
    return false;
  }
  if (!model_params.audio_prompt_text.empty()) {
    encoded_input.set_audio_prompt_text(model_params.audio_prompt_text);
  }
  if (!model_params.generation_params.to_proto(
          encoded_input.mutable_generation_params())) {
    LOG(ERROR) << "Failed to serialize generation params";
    return false;
  }
  proto_input->Swap(&encoded_input);
  return true;
}

bool DiTForwardInput::from_proto(const proto::DiTForwardInput& proto_input) {
  DiTForwardInput decoded_input;
  auto& params = decoded_input.model_params;
  params.batch_size = proto_input.batch_size();
  params.prompts.assign(proto_input.prompts().begin(),
                        proto_input.prompts().end());
  params.prompts_2.assign(proto_input.prompts_2().begin(),
                          proto_input.prompts_2().end());
  params.negative_prompts.assign(proto_input.negative_prompts().begin(),
                                 proto_input.negative_prompts().end());
  params.negative_prompts_2.assign(proto_input.negative_prompts_2().begin(),
                                   proto_input.negative_prompts_2().end());
  if (!decode_sources(proto_input.media_sources(),
                      params.media_sources.entries()) ||
      !decode_sources(proto_input.tensor_sources(),
                      params.tensor_sources.entries())) {
    return false;
  }
  if (!params.generation_params.from_proto(proto_input.generation_params())) {
    LOG(ERROR) << "Failed to deserialize generation params";
    return false;
  }
  if (proto_input.has_audio_prompt_text()) {
    params.audio_prompt_text = proto_input.audio_prompt_text();
  }
  *this = std::move(decoded_input);
  return true;
}

bool DiTForwardOutput::to_proto(proto::DiTForwardOutput* proto_output) const {
  if (proto_output == nullptr) {
    return false;
  }

  proto::DiTForwardOutput encoded;
  if (!encode_tensors(tensors, encoded.mutable_tensors()) ||
      !encode_tensors(audio_tensors, encoded.mutable_audio_tensors())) {
    return false;
  }
  proto_output->Swap(&encoded);
  return true;
}

bool DiTForwardOutput::from_proto(const proto::DiTForwardOutput& proto_output) {
  DiTForwardOutput decoded;
  if (!decode_tensors(proto_output.tensors(), decoded.tensors) ||
      !decode_tensors(proto_output.audio_tensors(), decoded.audio_tensors)) {
    return false;
  }
  *this = std::move(decoded);
  return true;
}

}  // namespace xllm
