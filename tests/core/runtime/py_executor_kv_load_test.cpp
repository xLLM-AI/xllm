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
#include <torch/python.h>

#include <memory>
#include <utility>
#include <vector>

#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/layers/common/attention_metadata.h"
#include "core/platform/layer_synchronizer.h"
#include "core/runtime/py_executor_impl.h"
#include "core/util/scope_guard.h"
#include "models/llm/py_causal_lm.h"

namespace py = pybind11;

namespace xllm {
namespace {

class TestLoadSynchronizer final : public LayerSynchronizer {
 public:
  explicit TestLoadSynchronizer(torch::Tensor ready)
      : ready_(std::move(ready)) {
    waited_.reserve(3);
  }

  bool synchronize_layer(int64_t /*layer_index*/) override {
    ADD_FAILURE() << "Python reload should enqueue a consumer stream wait.";
    return false;
  }
  bool wait_layer_on_current_stream(int64_t layer_index) override {
    waited_.emplace_back(layer_index);
    ready_.select(/*dim=*/0, layer_index).fill_(7);
    return true;
  }
  bool record_stream(int64_t /*layer_index*/, Stream* /*stream*/) override {
    return false;
  }
  void abort() override {}
  uint32_t size() const override { return 3; }

  const std::vector<int64_t>& waited() const { return waited_; }

 private:
  torch::Tensor ready_;
  std::vector<int64_t> waited_;
};

// Exercise the real C++ Python bridge with a small Python executor double.
// Neither checkpoint weights nor accelerator allocations are needed.
TEST(PyExecutorKVLoadTest, PrefillWaitsAtConsumersAndGraphKeepsCompositeFence) {
  py::gil_scoped_acquire gil;
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  KVCacheConfig& cache_config = KVCacheConfig::get_instance();
  const ExecutionConfig previous_execution_config = execution_config;
  const KVCacheConfig previous_cache_config = cache_config;
  ScopeGuard restore_config([&] {
    execution_config = previous_execution_config;
    cache_config = previous_cache_config;
  });
  py::dict scope;
  scope["torch"] = py::module_::import("torch");
  const torch::Tensor ready = torch::zeros({3});
  scope["ready"] = py::cast(ready);
  const char* script = R"PY(
import sys
import types
import unittest.mock

class TestModel:
    def __init__(self, config: dict) -> None:
        pass
    def eval(self) -> "TestModel":
        return self

class TestExecutor:
    requires_input_batch_metadata = False
    def __init__(self, model: object, config: dict, *args: object) -> None:
        self.supports_layerwise_kv_load = layerwise
        executor_configs.append(config.copy())
        executor_limits.append(args[1])
    def bind_kv_caches(self, caches: object) -> None:
        pass
    def execute(self, tokens: torch.Tensor, positions: torch.Tensor,
                metadata: object, *args: object, **kwargs: object) -> torch.Tensor:
        if 'kv_load_synchronizer' in kwargs:
            assert kwargs['kv_load_layers_per_event'] == 1
            load = kwargs['kv_load_synchronizer']
            assert load.size() == 3
            for group in range(2):
                assert ready[group].item() == 0
                assert load.wait_group(group)
                assert ready[group].item() == 7
                assert ready[group + 1].item() == 0
            # The target body must not wait for the draft before computing.
            assert ready[2].item() == 0
        else:
            assert bool((ready == 7).all())
        return tokens.float().view(-1, 1) + ready[0]

executor_configs = []
executor_limits = []
registry = types.ModuleType('xllm.python.registry')
registry.get_model_class = lambda name, *, backend="llm": TestModel
executor_module = types.ModuleType('xllm.python.model_executor.executor')
executor_module.ModelExecutor = TestExecutor
patch = unittest.mock.patch.dict(sys.modules, {
    'xllm.python.registry': registry,
    'xllm.python.model_executor.executor': executor_module,
})
patch.__enter__()
)PY";
  py::exec(script, scope);
  {
    const torch::Device device(torch::kCPU);
    ProcessGroup group(/*rank=*/0, /*world_size=*/1, device);
    ParallelArgs parallel(/*rank=*/0, /*world_size=*/1, &group);
    parallel.moe_tp_group_ = &group;
    ModelArgs args;
    args.model_type("deepseek_v4")
        .dtype("float32")
        .n_heads(1)
        .n_kv_heads(1)
        .head_dim(8)
        .n_layers(1)
        .vocab_size(16);
    // This executor double runs on the CPU.
    ModelContext context(
        parallel, args, QuantArgs(), torch::TensorOptions().device(device));
    PyCausalLM model(context);
    py::dict model_config = model.config_dict().cast<py::dict>();
    model_config["enable_graph_mode_decode_no_padding"] = true;
    model_config["enable_prefix_cache"] = true;
    model_config["enable_graph_mm_encoder"] = true;
    model_config["mm_encoder_graph_capture_shapes"] = 77;
    std::vector<KVCache> caches;
    for (bool layerwise : {false, true}) {
      scope["layerwise"] = layerwise;
      execution_config.enable_graph_mm_encoder(!layerwise)
          .mm_encoder_graph_capture_shapes(99);
      cache_config.enable_prefix_cache(!layerwise);
      const int32_t capture_shapes = layerwise ? 3 : 0;
      runtime::Options options;
      options.enable_graph_mode_decode_no_padding(layerwise)
          .acl_graph_decode_batch_size_limit(layerwise ? 3 : 7)
          .enable_prefix_cache(layerwise)
          .enable_graph_mm_encoder(layerwise)
          .mm_encoder_graph_capture_shapes(capture_shapes);
      PyExecutorImpl executor(&model, args, device, options);
      // The bridge must use the worker snapshot despite conflicting checkpoint
      // and process settings, without mutating the shared checkpoint config.
      const py::dict config = scope["executor_configs"]
                                  .cast<py::list>()[layerwise ? 1 : 0]
                                  .cast<py::dict>();
      EXPECT_EQ(config["enable_graph_mode_decode_no_padding"].cast<bool>(),
                layerwise);
      EXPECT_EQ(config["enable_prefix_cache"].cast<bool>(), layerwise);
      EXPECT_EQ(config["enable_graph_mm_encoder"].cast<bool>(), layerwise);
      EXPECT_EQ(config["mm_encoder_graph_capture_shapes"].cast<int32_t>(),
                capture_shapes);
      EXPECT_TRUE(
          model_config["enable_graph_mode_decode_no_padding"].cast<bool>());
      EXPECT_TRUE(model_config["enable_prefix_cache"].cast<bool>());
      EXPECT_TRUE(model_config["enable_graph_mm_encoder"].cast<bool>());
      EXPECT_EQ(model_config["mm_encoder_graph_capture_shapes"].cast<int32_t>(),
                77);
      EXPECT_EQ(scope["executor_limits"]
                    .cast<py::list>()[layerwise ? 1 : 0]
                    .cast<int32_t>(),
                layerwise ? 3 : 7);
      for (bool graph : {false, true}) {
        ready.zero_();
        auto load = std::make_shared<TestLoadSynchronizer>(ready);
        LlmModelParams storage;
        storage.attn_metadata = std::make_shared<layer::AttentionMetadata>();
        storage.attn_metadata->is_prefill = true;
        storage.parallel.layer_wise_load_synchronizer = load;
        storage.parallel.layers_per_event = 1;
        storage.enable_graph = graph;
        const ModelOutput output = executor.run(torch::tensor({3}),
                                                torch::tensor({0}),
                                                caches,
                                                ModelParamsView(storage));
        EXPECT_EQ(load->waited(),
                  (layerwise ? std::vector<int64_t>{0, 1}
                             : std::vector<int64_t>{0, 1, 2}));
        EXPECT_EQ(ready[2].item<float>(), layerwise ? 0.0F : 7.0F);
        EXPECT_EQ(output.hidden_states.item<float>(), 10.0F);
      }
    }
    execution_config.enable_graph_mm_encoder(true);
    cache_config.enable_prefix_cache(true);
    runtime::Options offline_options;
    offline_options.enable_offline_inference(true)
        .enable_prefix_cache(false)
        .enable_graph_mm_encoder(true)
        .mm_encoder_graph_capture_shapes(4);
    PyExecutorImpl offline_executor(&model, args, device, offline_options);
    const py::dict offline_config =
        scope["executor_configs"].cast<py::list>()[2].cast<py::dict>();
    EXPECT_FALSE(offline_config["enable_graph_mm_encoder"].cast<bool>());
    EXPECT_FALSE(offline_config["enable_prefix_cache"].cast<bool>());
    EXPECT_EQ(offline_config["mm_encoder_graph_capture_shapes"].cast<int32_t>(),
              4);
    EXPECT_TRUE(model_config["enable_graph_mm_encoder"].cast<bool>());
    EXPECT_TRUE(execution_config.enable_graph_mm_encoder());
    EXPECT_TRUE(cache_config.enable_prefix_cache());
    EXPECT_EQ(execution_config.mm_encoder_graph_capture_shapes(), 99);
  }
  scope["patch"].attr("__exit__")(py::none(), py::none(), py::none());
}

}  // namespace
}  // namespace xllm
