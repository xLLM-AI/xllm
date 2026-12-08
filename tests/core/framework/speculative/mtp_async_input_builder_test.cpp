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
#include "core/layers/common/expanded_decode_metadata_builder.h"
#include "core/runtime/py_attention_metadata.h"

namespace py = pybind11;

namespace xllm {
namespace {

constexpr int32_t kBlockSize = 4;

void populate_expanded_kv_metadata(ModelParams& draft, int32_t kv_seq_len) {
  ModelParams source;
  source.attention.device.block_tables =
      torch::tensor(/*data=*/{{10, 11}}, /*options=*/torch::kInt);
  source.attention.host.kv_seq_lens = {kv_seq_len};
  draft.attention.device.kv_seq_lens =
      torch::tensor({kv_seq_len - 1, kv_seq_len}, /*options=*/torch::kInt);
  layer::ExpandedDecodeMetadataBuilder::populate(draft, source, kBlockSize);
}

void prepend_python_model_path() {
  std::filesystem::path repo_root(__FILE__);
  for (int32_t depth = 0; depth < 5; ++depth) {
    repo_root = repo_root.parent_path();
  }
  py::list sys_path = py::module_::import("sys").attr("path");
  sys_path.attr("insert")(0, repo_root.string());
}

TEST(MtpAsyncInputBuilderTest, BuildsExpandedMetadataAcrossBlockBoundary) {
  ModelParams draft;

  populate_expanded_kv_metadata(draft, /*kv_seq_len=*/5);

  const auto& attention = draft.attention.device;
  EXPECT_TRUE(torch::equal(draft.graph.expanded_kv_seq_lens,
                           torch::tensor({4, 5}, torch::kInt)));
  EXPECT_EQ(draft.graph.expanded_kv_seq_lens_vec, (std::vector<int32_t>{4, 5}));
  EXPECT_TRUE(torch::equal(attention.paged_kv_indptr,
                           torch::tensor({0, 1, 3}, torch::kInt)));
  EXPECT_TRUE(torch::equal(attention.paged_kv_indices,
                           torch::tensor({10, 10, 11}, torch::kInt)));
  EXPECT_TRUE(torch::equal(attention.paged_kv_last_page_len,
                           torch::tensor({4, 1}, torch::kInt)));
}

TEST(MtpAsyncInputBuilderTest, KeepsGenericPagedMetadataSeparate) {
  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.attention.device.paged_kv_indptr = torch::tensor({0, 1}, torch::kInt);
  params.attention.device.paged_kv_indices = torch::tensor({99}, torch::kInt);
  params.attention.device.paged_kv_last_page_len =
      torch::tensor({1}, torch::kInt);
  params.graph.expanded_kv_seq_lens =
      torch::tensor(/*data=*/{3, 4}, /*options=*/torch::kInt);
  params.graph.expanded_block_tables =
      torch::tensor(/*data=*/{{10}, {10}}, /*options=*/torch::kInt);
  params.graph.expanded_kv_seq_lens_vec = {3, 4};
  layer::ExpandedDecodeMetadataBuilder::populate_expanded_layout(params,
                                                                 kBlockSize);

  EXPECT_TRUE(torch::equal(params.attention.device.paged_kv_indptr,
                           torch::tensor({0, 1}, torch::kInt)));
  EXPECT_TRUE(torch::equal(params.attention.device.paged_kv_indices,
                           torch::tensor({99}, torch::kInt)));
  EXPECT_TRUE(torch::equal(params.graph.expanded_paged_kv_indptr,
                           torch::tensor({0, 1, 2}, torch::kInt)));
  EXPECT_TRUE(torch::equal(params.graph.expanded_paged_kv_indices,
                           torch::tensor({10, 10}, torch::kInt)));
}

TEST(MtpAsyncInputBuilderTest, SupportsMaximumBlockTableWidth) {
  ModelParams draft;

  populate_expanded_kv_metadata(draft, /*kv_seq_len=*/8);

  const auto& attention = draft.attention.device;
  EXPECT_TRUE(torch::equal(attention.paged_kv_indptr,
                           torch::tensor({0, 2, 4}, torch::kInt)));
  EXPECT_TRUE(torch::equal(attention.paged_kv_indices,
                           torch::tensor({10, 11, 10, 11}, torch::kInt)));
  EXPECT_TRUE(torch::equal(attention.paged_kv_last_page_len,
                           torch::tensor({3, 4}, torch::kInt)));
}

TEST(MtpAsyncInputBuilderTest, RejectsPageCountBeyondBlockTableWidth) {
  ModelParams draft;

  EXPECT_DEATH(populate_expanded_kv_metadata(draft, /*kv_seq_len=*/9),
               "KV length exceeds block-table capacity");
}

TEST(MtpAsyncInputBuilderTest, PybindViewUsesBatchPhaseForChunkedPrefill) {
  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->batch_forward_type = BatchForwardType::DECODE;
  metadata->set_query_lengths(/*lengths=*/{2});
  ModelParams storage;
  PyAttentionMetadataView view(metadata, storage);
  EXPECT_FALSE(view.is_chunked_prefill());
  metadata->batch_forward_type = BatchForwardType::MIXED;
  EXPECT_TRUE(view.is_chunked_prefill());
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
  metadata->is_dummy = true;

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

TEST(MtpAsyncInputBuilderTest, PybindViewExposesLinearStateReadAndWriteSlots) {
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
  metadata->batch_forward_type = BatchForwardType::PREFILL;
  metadata->is_dummy = true;

  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.embedding.linear_state_ids = {3, 7};
  params.embedding.linear_state_indices = torch::tensor({3, 7}, torch::kInt);
  params.embedding.linear_state_read_ids = {2, 6};
  params.meta.batch_forward_type = BatchForwardType::PREFILL;

  py::object py_metadata = py::cast(PyAttentionMetadataView(metadata, params));
  EXPECT_TRUE(torch::equal(
      py_metadata.attr("linear_state_indices").cast<torch::Tensor>(),
      torch::tensor({3, 7}, torch::kInt)));
  EXPECT_TRUE(torch::equal(
      py_metadata.attr("linear_state_read_indices").cast<torch::Tensor>(),
      torch::tensor({2, 6}, torch::kInt)));
  EXPECT_TRUE(py_metadata.attr("is_dummy").cast<bool>());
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

  auto metadata = std::make_shared<layer::AttentionMetadata>();
  metadata->slot_mapping = torch::arange(4, torch::kInt);
  metadata->expanded_decode.kv_seq_lens =
      torch::tensor({3, 4, 7, 8}, torch::kInt);
  metadata->expanded_decode.block_table =
      torch::tensor({{10, 11}, {10, 11}, {20, 21}, {20, 21}}, torch::kInt);
  metadata->expanded_decode.paged_kv_indptr =
      torch::tensor({0, 1, 2, 4, 6}, torch::kInt);
  metadata->expanded_decode.paged_kv_indices =
      torch::tensor({10, 10, 20, 21, 20, 21}, torch::kInt);
  metadata->expanded_decode.paged_kv_last_page_len =
      torch::tensor({3, 4, 3, 4}, torch::kInt);
  metadata->expanded_decode.kv_seq_lens_host_vec = {3, 4, 7, 8};

  py::module_ runner_module = py::module_::import(
      "xllm.python.model_executor.runners.decode_acl_graph");
  py::object runner_class = runner_module.attr("DecodeAclGraphRunner");
  py::object runner = runner_class.attr("__new__")(runner_class);
  py::module_ types = py::module_::import("types");
  runner.attr("attention_backend") = types.attr("SimpleNamespace")(
      py::arg("page_size") = kBlockSize, py::arg("is_mla") = false);

  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.meta.num_sequences = 6;
  params.parallel.dp_global_token_nums = {6, 0};
  params.parallel = params.parallel.to(torch::Device(torch::kCPU));
  py::object py_metadata = py::cast(PyAttentionMetadataView(metadata, params));
  EXPECT_EQ(py_metadata.attr("dp_execution_token_counts")
                .cast<std::vector<int32_t>>(),
            (std::vector<int32_t>{6, 1}));
  py::object expanded_view =
      py::module_::import(
          /*name=*/"xllm.python.attention.expanded_decode_metadata")
          .attr(/*key=*/"resolve_expanded_decode_metadata")(
              py_metadata, py::arg("block_size") = kBlockSize);
  py::object selected =
      runner.attr("_decode_metadata")(py_metadata, expanded_view);

  EXPECT_TRUE(torch::equal(selected.attr("block_table").cast<torch::Tensor>(),
                           metadata->expanded_decode.block_table));
  EXPECT_TRUE(torch::equal(selected.attr("kv_seq_lens").cast<torch::Tensor>(),
                           metadata->expanded_decode.kv_seq_lens));
  EXPECT_EQ(selected.attr(/*key=*/"kv_seq_lens_host_values")
                .cast<std::vector<int64_t>>(),
            metadata->expanded_decode.kv_seq_lens_host_vec);
  EXPECT_TRUE(
      torch::equal(selected.attr("paged_kv_indptr").cast<torch::Tensor>(),
                   metadata->expanded_decode.paged_kv_indptr));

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
