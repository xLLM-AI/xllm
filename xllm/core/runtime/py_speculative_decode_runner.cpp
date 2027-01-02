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

#include "core/runtime/py_speculative_decode_runner.h"

#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <string>
#include <vector>

#include "common/metrics.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/py_attention_metadata.h"
#include "core/runtime/py_executor_impl.h"
#include "core/util/pybind_helper.h"
#include "models/llm/py_causal_lm.h"

namespace py = pybind11;

namespace xllm {

PySpeculativeDecodeRunner::PySpeculativeDecodeRunner(Executor& target,
                                                     Executor& draft)
    : target_(PyExecutorImpl::from(target)),
      draft_(PyExecutorImpl::from(draft)) {
  py::gil_scoped_acquire gil;
  const std::vector<std::string> fields = {"next_tokens",
                                           "logprobs",
                                           "top_logprobs",
                                           "top_tokens",
                                           "prefill_hidden",
                                           "sampling_seconds",
                                           "draft_seconds",
                                           "target_seconds",
                                           "draft_sampling_seconds"};
  CHECK(py::module_::import(/*name=*/"xllm.python.model_executor.runners.base")
            .attr(/*key=*/"ForwardOutput")
            .attr(/*key=*/"_fields")
            .cast<std::vector<std::string>>() == fields)
      << "Incompatible Python ForwardOutput layout";
  runner_ = py::module_::import(
                /*name=*/"xllm.python.model_executor.spec_decode.runner")
                .attr(/*key=*/"SpeculativeDecodeRunner")(draft_.py_executor_,
                                                         target_.py_executor_);
}

PySpeculativeDecodeRunner::~PySpeculativeDecodeRunner() {
  clear_python_object(runner_);
}

SampleOutput PySpeculativeDecodeRunner::run(const ForwardInput& target,
                                            const ForwardInput* draft) {
  torch::NoGradGuard no_grad;
  auto& params = target.input_params;
  const auto& sampling = target.sampling_params;
  auto draft_metadata =
      draft ? draft_.claim_attn_metadata(draft->input_params) : nullptr;
  PyCausalLM::set_active_instance(target_.py_causal_lm_);
  auto metadata = target_.claim_attn_metadata(params);
  py::gil_scoped_acquire gil;
  COUNTER_ADD(num_model_execution_total_eager, draft ? 2 : 1);
  py::kwargs kwargs;
  target_.set_parallel_kwargs(kwargs, params);
  auto batch = PyExecutorImpl::sampling_batch(sampling);
  if (draft) {
    auto& query = draft->input_params;
    kwargs["draft"] = py::make_tuple(
        draft->token_ids,
        draft->positions,
        PyAttentionMetadataView(draft_metadata, query, draft_.query_width_));
  } else if (sampling.num_sample_seqs()) {
    kwargs["indices"] = sampling.logits_indices();
    if (sampling.min_token_positions().defined()) {
      batch["min_token_positions"] = sampling.min_token_positions();
    }
  }
  const auto& tokens = params.graph.input_tokens_override.defined()
                           ? params.graph.input_tokens_override
                           : target.token_ids;
  auto result =
      runner_
          .attr(/*key=*/"run")(
              tokens,
              target.positions,
              PyAttentionMetadataView(metadata, params, target_.query_width_),
              batch,
              params.meta.is_graph_warmup,
              **kwargs)
          .cast<py::tuple>();
  const double draft_time = result[6].cast<double>();
  const double target_time = result[7].cast<double>();
  const double draft_sampling = result[8].cast<double>();
  COUNTER_ADD(execution_latency_seconds_model,
              target_time + (draft ? draft_time - draft_sampling : 0.0));
  COUNTER_ADD(execution_latency_seconds_sampling, draft_sampling);
  COUNTER_ADD(speculative_execution_latency_seconds_draft, draft_time);
  COUNTER_ADD(speculative_execution_latency_seconds_target, target_time);
  return PyExecutorImpl::unpack_sample(result);
}

}  // namespace xllm
