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

#include <gtest/gtest.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch/torch.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/model/model_params.h"
#include "core/kernels/xllm_torch_ops.h"
#include "core/layers/common/attention_metadata.h"
#include "core/runtime/py_attention_metadata.h"

namespace py = pybind11;

namespace xllm {
namespace {

void prepend_python_model_path() {
  std::filesystem::path repo_root(__FILE__);
  for (int32_t depth = 0; depth < 5; ++depth) {
    repo_root = repo_root.parent_path();
  }
  py::list sys_path = py::module_::import("sys").attr("path");
  sys_path.attr("insert")(0, repo_root.string());
}

TEST(MtpAsyncInputBuilderTest, PybindViewOwnsGlobalDpKvMaxSequenceLengths) {
  ensure_xllm_torch_ops_registered();
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", 1);
    Py_InitializeEx(0);
  }
  py::gil_scoped_acquire gil;
  prepend_python_model_path();
  py::module_::import("xllm.python._npu_bootstrap");
  py::module_::import("xllm.python").attr("initialize_runtime")();
  py::module_ main_module = py::module_::import("__main__");
  if (!py::hasattr(main_module, "AttentionMetadataView")) {
    register_attention_metadata_views(main_module);
  }

  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->kv_seq_lens_vec = {1};
  metadata->max_seq_len = 1;

  const std::vector<std::vector<int32_t>> histories = {{32769, 0}, {0, 32769}};
  for (const std::vector<int32_t>& expected : histories) {
    py::object py_metadata;
    {
      ModelParams storage;
      ModelParams& params = storage;
      params.parallel.dp_global_token_nums = {expected[0] == 0 ? 0 : 1,
                                              expected[1] == 0 ? 0 : 1};
      params.parallel.dp_global_kv_max_seq_lens = expected;
      py_metadata = py::cast(PyAttentionMetadataView(metadata, params));
      EXPECT_EQ(py_metadata.attr("raw_dp_execution_token_counts")
                    .cast<std::vector<int32_t>>(),
                params.parallel.dp_global_token_nums);
      EXPECT_EQ(py_metadata.attr("dp_global_kv_max_seq_lens")
                    .cast<std::vector<int32_t>>(),
                expected);

      params.parallel.dp_global_kv_max_seq_lens = {7, 9};
      EXPECT_EQ(py_metadata.attr("dp_global_kv_max_seq_lens")
                    .cast<std::vector<int32_t>>(),
                expected);
    }

    EXPECT_EQ(py_metadata.attr("dp_global_kv_max_seq_lens")
                  .cast<std::vector<int32_t>>(),
              expected);
    py::list lengths = py_metadata.attr("dp_global_kv_max_seq_lens");
    lengths[0] = py::int_(123);
    EXPECT_EQ(py_metadata.attr("dp_global_kv_max_seq_lens")
                  .cast<std::vector<int32_t>>(),
              expected);
    EXPECT_THROW(
        py::setattr(py_metadata, "dp_global_kv_max_seq_lens", py::none()),
        py::error_already_set);
  }
}

TEST(MtpAsyncInputBuilderTest, PybindViewExposesLinearSlotsAndPaddedDraftRows) {
  ensure_xllm_torch_ops_registered();
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", 1);
    Py_InitializeEx(0);
  }
  py::gil_scoped_acquire gil;
  prepend_python_model_path();
  py::module_::import("xllm.python._npu_bootstrap");
  py::module_::import("xllm.python").attr("initialize_runtime")();
  py::module_ main_module = py::module_::import("__main__");
  if (!py::hasattr(main_module, "AttentionMetadataView")) {
    register_attention_metadata_views(main_module);
  }

  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->use_ragged_kv_ = true;

  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.embedding.linear_state_ids = {3, 7};
  params.embedding.linear_state_indices = torch::tensor({3, 7}, torch::kInt);
  params.embedding.linear_state_read_ids = {2, 6};
  params.meta.batch_forward_type = BatchForwardType::PREFILL;
  params.meta.num_speculative_tokens = 2;
  params.parallel.dp_global_token_nums = {2, 0};

  py::object py_metadata = py::cast(PyAttentionMetadataView(metadata, params));
  EXPECT_TRUE(torch::equal(
      py_metadata.attr("linear_state_indices").cast<torch::Tensor>(),
      torch::tensor({3, 7}, torch::kInt)));
  EXPECT_TRUE(torch::equal(
      py_metadata.attr("linear_state_read_indices").cast<torch::Tensor>(),
      torch::tensor({2, 6}, torch::kInt)));
  // An idle rank executes a full verification block without committing tokens.
  EXPECT_EQ(py_metadata.attr("raw_dp_execution_token_counts")
                .cast<std::vector<int32_t>>(),
            (std::vector<int32_t>{2, 0}));
  EXPECT_EQ(py_metadata.attr("dp_execution_token_counts")
                .cast<std::vector<int32_t>>(),
            (std::vector<int32_t>{2, 3}));
}

TEST(MtpAsyncInputBuilderTest, PybindViewsPreserveGraphMetadataStorage) {
  ensure_xllm_torch_ops_registered();
  if (!Py_IsInitialized()) {
    setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0", 1);
    Py_InitializeEx(0);
  }
  py::gil_scoped_acquire gil;
  prepend_python_model_path();
  py::module_::import("xllm.python._npu_bootstrap");
  py::module_::import("xllm.python").attr("initialize_runtime")();
  py::module_ main_module = py::module_::import("__main__");
  if (!py::hasattr(main_module, "AttentionMetadataView")) {
    register_attention_metadata_views(main_module);
  }

  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.meta.num_sequences = 6;
  params.parallel.dp_global_token_nums = {6, 0};
  params.parallel = params.parallel.to(torch::Device(torch::kCPU));
  // Sparse graph views borrow the final arena tensors without Host/CSR data.
  const torch::Tensor table = torch::tensor({{10, 11}}, torch::kInt);
  const torch::Tensor lengths = torch::tensor({128}, torch::kInt);
  const torch::Tensor slots = torch::tensor({1407}, torch::kInt);
  auto sparse = std::make_shared<layer::AttentionMetadata>();
  sparse->block_table = table;
  sparse->kv_seq_lens = lengths;
  sparse->slot_mapping = slots;
  py::object sparse_view = py::cast(PyAttentionMetadataView(sparse, params));
  const torch::Tensor view_table =
      sparse_view.attr("block_table").cast<torch::Tensor>();
  const torch::Tensor view_lengths =
      sparse_view.attr("kv_seq_lens").cast<torch::Tensor>();
  const torch::Tensor view_slots =
      sparse_view.attr("slot_mapping").cast<torch::Tensor>();
  EXPECT_EQ(view_table.data_ptr(), table.data_ptr());
  EXPECT_EQ(view_lengths.data_ptr(), lengths.data_ptr());
  EXPECT_EQ(view_slots.data_ptr(), slots.data_ptr());

  // The Python view retains the owner as the request crosses a page boundary.
  sparse.reset();
  lengths.fill_(129);
  slots.fill_(1408);
  EXPECT_EQ(sparse_view.attr("kv_seq_lens").cast<torch::Tensor>().data_ptr(),
            view_lengths.data_ptr());
  EXPECT_EQ(sparse_view.attr("slot_mapping").cast<torch::Tensor>().data_ptr(),
            view_slots.data_ptr());
  EXPECT_EQ(view_lengths.item<int32_t>(), 129);
  EXPECT_EQ(view_slots.item<int32_t>(), 1408);
}

}  // namespace
}  // namespace xllm
