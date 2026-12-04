/* Copyright 2025-2026 The xLLM Authors.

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

#pragma once

#include <gtest/gtest.h>

#include "core/disaggregation/disagg_pd_connector.h"
#include "core/framework/batch/batch.h"

namespace xllm::test {
inline void submit_pd_push(DisaggPDConnector& connector,
                           Batch& batch,
                           uint32_t split) {
  auto plan = connector.build_transfer_plan(
      DisaggPDConnector::PushOption(0, batch, split));
  ASSERT_TRUE(plan.hasValue());
  ASSERT_TRUE(*plan);
  ASSERT_TRUE(connector.submit(std::move(*plan)).ok());
}
}  // namespace xllm::test
