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
#include <memory>
#include <string>
#include <vector>

#include "core/framework/model/model_params.h"
#include "core/layers/common/attention_metadata.h"
#include "core/runtime/py_attention_metadata.h"

namespace py = pybind11;

namespace xllm {
namespace {

class MtpAsyncInputBuilderTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!Py_IsInitialized()) {
      setenv(/*name=*/"TORCH_DEVICE_BACKEND_AUTOLOAD",
             /*value=*/"0",
             /*overwrite=*/1);
      Py_InitializeEx(/*initsigs=*/0);
    }
    py::gil_scoped_acquire gil;
    py::module_::import(/*name=*/"torch");
    py::module_ main_module = py::module_::import(/*name=*/"__main__");
    if (!py::hasattr(main_module, /*name=*/"AttentionMetadataView")) {
      register_attention_metadata_views(main_module);
    }
  }
};

TEST_F(MtpAsyncInputBuilderTest, PybindViewOwnsGlobalDpKvMaxSequenceLengths) {
  py::gil_scoped_acquire gil;
  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->kv_seq_lens_vec = {1};
  metadata->max_seq_len = 1;

  const std::vector<int32_t> expected{0, 32769};
  py::object py_metadata;
  {
    ModelParams params;
    params.parallel.dp_global_token_nums = {0, 1};
    params.parallel.dp_global_kv_max_seq_lens = expected;
    py_metadata = py::cast(PyAttentionMetadataView(metadata, params));
    EXPECT_EQ(py_metadata.attr(/*key=*/"raw_dp_execution_token_counts")
                  .cast<std::vector<int32_t>>(),
              params.parallel.dp_global_token_nums);
    params.parallel.dp_global_kv_max_seq_lens = {7, 9};
  }

  py::list lengths = py_metadata.attr(/*key=*/"dp_global_kv_max_seq_lens");
  lengths[0] = py::int_(/*value=*/123);
  EXPECT_EQ(py_metadata.attr(/*key=*/"dp_global_kv_max_seq_lens")
                .cast<std::vector<int32_t>>(),
            expected);
}

TEST_F(MtpAsyncInputBuilderTest,
       PybindViewExposesLinearSlotsAndPaddedDraftRows) {
  py::gil_scoped_acquire gil;
  auto metadata = std::make_shared<layer::AttentionMetadata>();

  ModelParams params;
  params.embedding.linear_state_ids = {3, 7};
  params.embedding.linear_state_indices = torch::tensor({3, 7}, torch::kInt);
  params.embedding.linear_state_read_ids = {2, 6};
  metadata->has_initial_states = torch::ones({2}, torch::kBool);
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

TEST_F(MtpAsyncInputBuilderTest, PybindViewsPreserveGraphMetadataStorage) {
  py::gil_scoped_acquire gil;
  ModelParams params;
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
