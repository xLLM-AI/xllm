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

#include "models/llm/py_causal_lm.h"

#include <gtest/gtest.h>
#include <pybind11/eval.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model_context/model_context.h"
#include "core/framework/model_loader/hf_model_args.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/quantization/quant_args.h"
#include "core/util/json_reader.h"
#include "core/util/scope_guard.h"

namespace py = pybind11;

namespace xllm::detail {
namespace {

constexpr const char* kBridgeTestModelType = "py_causal_lm_bridge_test";
constexpr const char* kBridgeTestModule = "xllm_py_causal_lm_bridge_test";

void register_bridge_test_model() {
  py::module_ module_type = py::module_::import("types");
  py::object module = module_type.attr("ModuleType")(kBridgeTestModule);
  py::dict module_dict =
      py::reinterpret_borrow<py::dict>(module.attr("__dict__"));
  const char* script = R"PY(
class BridgeTestModel:
    def __init__(self, config, parallel_config, device):
        self.config = config
        self.parallel_config = parallel_config

    def eval(self):
        return self

)PY";
  py::exec(script, module_dict);

  py::module_::import("sys").attr("modules")[kBridgeTestModule] = module;
  py::module_ registry = py::module_::import("xllm.python.registry");
  registry.attr("register_model")(kBridgeTestModelType)(
      module.attr("BridgeTestModel"));

  py::dict support;
  support["cpu"] = true;
  support["cuda"] = true;
  support["npu"] = true;
  py::module_::import("xllm.python.model_platform_support")
      .attr("MODEL_PLATFORM_SUPPORT")[kBridgeTestModule] = support;
}

TEST(PyCausalLMMegaMoeCapacityTest, DecodeCoversGraphAndEagerFallbackLayouts) {
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/16,
                /*num_decode_tokens_per_req=*/1,
                /*dp_size=*/1),
            16);
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/16,
                /*num_decode_tokens_per_req=*/1,
                /*dp_size=*/16),
            31);
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/17,
                /*num_decode_tokens_per_req=*/1,
                /*dp_size=*/16),
            32);
}

TEST(PyCausalLMMegaMoeCapacityTest, SpeculativeDecodeScalesRowsBySpecWidth) {
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/16,
                /*num_decode_tokens_per_req=*/4,
                /*dp_size=*/16),
            79);
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/17,
                /*num_decode_tokens_per_req=*/4,
                /*dp_size=*/16),
            128);
}

// Shared scaffolding for tests that construct a PyCausalLM: registers the
// dependency-free BridgeTestModel and returns a CPU ModelContext carrying the
// given model_type (the Python side instantiates BridgeTestModel regardless —
// real model classes such as deepseek_v4 require full vocab/layer configs).
ModelContext make_bridge_model_context(const char* model_type,
                                       ModelArgs model_args = {},
                                       EplbWorkerConfig eplb_config = {},
                                       int32_t num_speculative_tokens = 0,
                                       std::string speculative_algorithm = {},
                                       bool is_draft_engine = false) {
  {
    py::gil_scoped_acquire gil;
    [[maybe_unused]] static const bool registered = [] {
      register_bridge_test_model();
      return true;
    }();
  }
  // The context only copies ParallelArgs' raw group pointers, so the group
  // must outlive every PyCausalLM built from the context. Keep it in
  // function-local static storage: the tests are CPU-only and never
  // communicate, and a stack-local would dangle after this helper returns.
  static ProcessGroup process_group(/*rank=*/0,
                                    /*world_size=*/1,
                                    torch::Device(torch::kCPU));
  ParallelArgs parallel_args(/*rank=*/0,
                             /*world_size=*/1,
                             &process_group);
  parallel_args.tp_group_ = &process_group;
  parallel_args.moe_tp_group_ = &process_group;
  parallel_args.eplb_worker_config(eplb_config);
  parallel_args.eplb_group_ = eplb_config.enabled ? &process_group : nullptr;
  parallel_args.python_rendezvous_host_ = "127.0.0.1";
  parallel_args.python_rendezvous_port_ = 1;

  model_args.model_type(model_type);
  return ModelContext(
      parallel_args,
      model_args,
      QuantArgs(),
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32),
      num_speculative_tokens,
      /*enable_chunked_prefill=*/true,
      ModelBatchLimits{},
      /*enable_fia_decode=*/false,
      is_draft_engine,
      std::move(speculative_algorithm));
}

TEST(PyCausalLMConfigBridgeTest, AscendCheckpointCreatesEngramOffloadGroup) {
  ModelArgs args;
  args.engram_layer_ids({1});
  const auto base = make_bridge_model_context("deepseek_v41", args);
  auto parallel = base.get_parallel_args();
  ProcessGroup tp(0, 2, torch::Device(torch::kCPU));
  parallel.tp_group_ = &tp;
  JsonReader checkpoint;
  ASSERT_TRUE(checkpoint.parse_text(
      R"({"quantization_config":{"quant_method":"ascend"}})"));
  QuantArgs quant;
  ASSERT_TRUE(load_quant_cfg(checkpoint, quant));
  ModelContext context(
      parallel,
      base.get_model_args(),
      quant,
      torch::TensorOptions().device(torch::Device(torch::kPrivateUse1, 0)));
  py::gil_scoped_acquire gil;
  py::object distributed = py::module_::import("xllm.python.distributed");
  py::object original = distributed.attr("init_process_group");
  py::module_ registry = py::module_::import(/*name=*/"xllm.python.registry");
  py::object lookup = registry.attr(/*key=*/"get_model_class");
  registry.attr(/*key=*/"get_model_class") =
      py::cpp_function([lookup](const std::string&, py::kwargs) {
        return lookup(kBridgeTestModelType);
      });
  ScopeGuard restore_lookup(
      [&] { registry.attr(/*key=*/"get_model_class") = lookup; });
  std::vector<std::string> groups;
  distributed.attr("init_process_group") = py::cpp_function(
      [&](const std::string& name, py::args) { groups.push_back(name); });
  ScopeGuard restore(
      [&] { distributed.attr("init_process_group") = original; });
  PyCausalLM model(context);
  EXPECT_TRUE(model.model()
                  .python_model()
                  .attr(/*key=*/"config")[/*key=*/"enable_engram_host_offload"]
                  .cast<bool>());
  EXPECT_EQ(groups, std::vector<std::string>{"engram_tp"});
}

TEST(PyCausalLMConfigBridgeTest, UsesWorkerEplbInsteadOfGlobalConfig) {
  EPLBConfig& global_config = EPLBConfig::get_instance();
  const bool previous_enabled = global_config.enable_eplb();
  ScopeGuard restore_config(
      [&] { global_config.enable_eplb(previous_enabled); });
  global_config.enable_eplb(/*value=*/false);

  EplbWorkerConfig enabled_config;
  enabled_config.enabled = true;
  const ModelContext context = make_bridge_model_context(
      kBridgeTestModelType, ModelArgs{}, enabled_config);
  PyCausalLM enabled_model(context);

  global_config.enable_eplb(/*value=*/true);
  PyCausalLM disabled_model(make_bridge_model_context(kBridgeTestModelType));

  py::gil_scoped_acquire gil;
  EXPECT_TRUE(enabled_model.model()
                  .python_model()
                  .attr(/*key=*/"config")[/*key=*/"enable_eplb"]
                  .cast<bool>());
  EXPECT_FALSE(disabled_model.model()
                   .python_model()
                   .attr(/*key=*/"config")[/*key=*/"enable_eplb"]
                   .cast<bool>());
}

TEST(PyCausalLMConfigBridgeTest,
     PreservesPythonExecutionSettingsAcrossContextCopies) {
  ExecutionConfig& global_config = ExecutionConfig::get_instance();
  const bool previous_enabled = global_config.enable_dsa_multi_stream();
  const bool previous_sharding = global_config.enable_attn_dp_weight_sharding();
  ScopeGuard restore_config([&] {
    global_config.enable_dsa_multi_stream(previous_enabled)
        .enable_attn_dp_weight_sharding(previous_sharding);
  });

  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    global_config.enable_dsa_multi_stream(!enabled)
        .enable_attn_dp_weight_sharding(enabled);
    ModelContext context = make_bridge_model_context(kBridgeTestModelType);
    context.set_enable_dsa_multi_stream(enabled);
    context.set_enable_attn_dp_weight_sharding(!enabled);
    const ModelContext copied_context = context;
    context.set_enable_dsa_multi_stream(!enabled);
    context.set_enable_attn_dp_weight_sharding(enabled);

    PyCausalLM model(copied_context);
    global_config.enable_dsa_multi_stream(enabled)
        .enable_attn_dp_weight_sharding(!enabled);
    py::gil_scoped_acquire gil;
    EXPECT_EQ(model.model()
                  .python_model()
                  .attr(/*key=*/"config")[/*key=*/"enable_dsa_multi_stream"]
                  .cast<bool>(),
              enabled);
    EXPECT_EQ(
        model.model()
            .python_model()
            .attr(/*key=*/"config")[/*key=*/"enable_attn_dp_weight_sharding"]
            .cast<bool>(),
        !enabled);
  }

  global_config.enable_dsa_multi_stream(/*value=*/true)
      .enable_attn_dp_weight_sharding(/*value=*/true);
  const ModelContext default_context =
      make_bridge_model_context(kBridgeTestModelType);
  PyCausalLM default_model(default_context);
  global_config.enable_dsa_multi_stream(/*value=*/false)
      .enable_attn_dp_weight_sharding(/*value=*/false);
  py::gil_scoped_acquire gil;
  EXPECT_FALSE(default_model.model()
                   .python_model()
                   .attr(/*key=*/"config")[/*key=*/"enable_dsa_multi_stream"]
                   .cast<bool>());
  EXPECT_FALSE(
      default_model.model()
          .python_model()
          .attr(/*key=*/"config")[/*key=*/"enable_attn_dp_weight_sharding"]
          .cast<bool>());
}

TEST(PyCausalLMPoolingTest,
     DefaultModelPreservesSelectedRowsWithoutNormalization) {
  ModelContext context = make_bridge_model_context(kBridgeTestModelType);
  PyCausalLM model(context);
  const torch::Tensor hidden = torch::tensor({{3.0F, 4.0F}, {0.0F, 5.0F}});
  const torch::Tensor selected = torch::tensor({1, 0}, torch::kInt32);
  EXPECT_TRUE(torch::equal(model.pooler(hidden, selected),
                           hidden.index_select(0, selected)));
  EXPECT_TRUE(torch::equal(model.pooler(hidden, torch::Tensor()), hidden));
  EXPECT_EQ(model.pooler(hidden, torch::empty({0}, torch::kInt64)).size(0), 0);
}

TEST(PyCausalLMPoolingTest, DispatchesQwen3PoolerAndPreservesEmptySelection) {
  ModelContext context = make_bridge_model_context(kBridgeTestModelType);
  PyCausalLM model(context);
  {
    py::gil_scoped_acquire gil;
    py::object pooler = py::module_::import("xllm.python.models.qwen3")
                            .attr("Qwen3ForCausalLM")
                            .attr(/*key=*/"pooler");
    model.model().python_model().attr(/*key=*/"pooler") =
        py::module_::import(/*name=*/"types")
            .attr(/*key=*/"MethodType")(pooler, model.model().python_model());
  }
  const torch::Tensor hidden = torch::tensor({{3.0F, 4.0F}, {0.0F, 5.0F}});
  const torch::Tensor selected = torch::tensor({1, 0}, torch::kInt32);
  const torch::Tensor expected = torch::tensor({{0.0F, 1.0F}, {0.6F, 0.8F}});
  EXPECT_TRUE(torch::allclose(model.pooler(hidden, selected), expected));
  EXPECT_TRUE(torch::allclose(model.pooler(hidden, torch::Tensor()),
                              expected.flip({0})));
  EXPECT_EQ(model.pooler(hidden, torch::empty({0}, torch::kInt64)).size(0), 0);
}

TEST(PyCausalLMConfigBridgeTest, PreservesBlockDraftWindowEnablement) {
  std::string pattern =
      (std::filesystem::temp_directory_path() / "xllm_draft_window_XXXXXX")
          .string();
  const char* directory = ::mkdtemp(pattern.data());
  ASSERT_NE(directory, nullptr);
  const std::filesystem::path model_path(directory);
  ScopeGuard remove_directory([&] { std::filesystem::remove_all(model_path); });
  KernelConfig& kernel_config = KernelConfig::get_instance();
  const std::string previous_backend = kernel_config.npu_kernel_backend();
  ScopeGuard restore_backend(
      [&] { kernel_config.npu_kernel_backend(previous_backend); });
  kernel_config.npu_kernel_backend("TORCH");

  struct WindowCase {
    const char* draft_type;
    std::optional<bool> enabled;
    std::optional<int32_t> window;
    bool nested;
  };
  const WindowCase cases[] = {
      {"dflash2", std::nullopt, 8, false},
      {"dflash2", false, 8, false},
      {"dflash2", std::nullopt, 8, true},
      {"dflash2", false, 8, true},
      {"dspark", std::nullopt, 8, true},
      {"dspark", false, 8, true},
      {"dspark", std::nullopt, std::nullopt, true},
      {"dspark", std::nullopt, 0, true},
      {"", std::nullopt, 8, false},
  };
  for (const WindowCase& test : cases) {
    const std::string draft_type = test.draft_type;
    nlohmann::json config = {
        {"model_type", "qwen3"},
        {"hidden_size", 4},
        {"num_hidden_layers", 1},
        {"num_attention_heads", 1},
        {"num_key_value_heads", 1},
        {"head_dim", 4},
        {"intermediate_size", 8},
        {"vocab_size", 8},
    };
    config["sliding_window"] = test.window.has_value()
                                   ? nlohmann::json(*test.window)
                                   : nlohmann::json(nullptr);
    if (test.enabled.has_value()) {
      config["use_sliding_window"] = *test.enabled;
    }
    if (draft_type == "dflash2") {
      config["dflash_config"] = {{"conv_group_size", 2},
                                 {"conv_kernel_size", 2},
                                 {"selector_rank", 2},
                                 {"selector_top_k", 2}};
    } else if (draft_type == "dspark") {
      config["markov_rank"] = 2;
    }
    if (test.nested) {
      config = {{"speculators_model_type", draft_type},
                {"transformer_layer_config", config}};
    }
    SCOPED_TRACE(config.dump());
    {
      std::ofstream output(model_path / "config.json");
      output << config;
      ASSERT_TRUE(output.good());
    }
    ModelArgs args;
    ASSERT_TRUE(load_hf_model_args(model_path, /*backend=*/"llm", &args));
    const int32_t expected_window =
        test.enabled.value_or(/*default_value=*/true)
            ? test.window.value_or(/*default_value=*/0)
            : 0;
    EXPECT_EQ(args.sliding_window(), expected_window);
    if (draft_type.empty()) {
      continue;
    }
    const bool is_dflash2 = draft_type == "dflash2";
    ModelContext context =
        make_bridge_model_context(kBridgeTestModelType,
                                  std::move(args),
                                  {},
                                  /*num_speculative_tokens=*/3,
                                  draft_type,
                                  /*is_draft_engine=*/true);
    PyCausalLM model(context);
    py::gil_scoped_acquire gil;
    const char* module = is_dflash2 ? "xllm.python.models.qwen3_dflash2"
                                    : "xllm.python.models.qwen3_dspark";
    const char* config_class =
        is_dflash2 ? "DFlash2Qwen3Config" : "Qwen3DSparkConfig";
    py::object python_config =
        py::module_::import(module)
            .attr(config_class)
            .attr(/*key=*/"from_dict")(
                model.model().python_model().attr(/*key=*/"config"),
                model.model().python_model().attr(/*key=*/"parallel_config"));
    EXPECT_EQ(python_config.attr("sliding_window").cast<int32_t>(),
              expected_window);
  }
}

}  // namespace
}  // namespace xllm::detail
