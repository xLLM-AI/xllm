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

#if defined(USE_NPU)
#include "models/deepseek_ocr.h"        // IWYU pragma: keep
#include "models/deepseek_v4.h"         // IWYU pragma: keep
#include "models/deepseek_v41.h"        // IWYU pragma: keep
#include "models/deepseek_v4_mtp.h"     // IWYU pragma: keep
#include "models/glm5_dspark.h"         // IWYU pragma: keep
#include "models/glm5_next.h"           // IWYU pragma: keep
#include "models/glm_loop.h"            // IWYU pragma: keep
#include "models/minimax_m3.h"          // IWYU pragma: keep
#include "models/minimax_m3_dspark.h"   // IWYU pragma: keep
#include "models/npu_model_metadata.h"  // IWYU pragma: keep
#include "models/qwen2_5_vl.h"          // IWYU pragma: keep
#include "models/qwen3.h"               // IWYU pragma: keep
#include "models/qwen3_5.h"             // IWYU pragma: keep
#include "models/qwen3_5_mtp_args.h"    // IWYU pragma: keep
#include "models/qwen3_moe.h"           // IWYU pragma: keep
#include "models/qwen3_vl.h"            // IWYU pragma: keep

#elif defined(USE_MLU)
#include "models/deepseek_v2.h"          // IWYU pragma: keep
#include "models/deepseek_v3.h"          // IWYU pragma: keep
#include "models/deepseek_v32.h"         // IWYU pragma: keep
#include "models/glm5.h"                 // IWYU pragma: keep
#include "models/glm52.h"                // IWYU pragma: keep
#include "models/glm5_next.h"            // IWYU pragma: keep
#include "models/mlu/deepseek_mtp.h"     // IWYU pragma: keep
#include "models/mlu/deepseek_v4.h"      // IWYU pragma: keep
#include "models/mlu/deepseek_v4_mtp.h"  // IWYU pragma: keep
#include "models/mlu/glm5_mtp.h"         // IWYU pragma: keep
#include "models/mlu/glm5_next.h"        // IWYU pragma: keep
#include "models/mlu/glm5_next_mtp.h"    // IWYU pragma: keep
#include "models/mlu/qwen3_5_mtp.h"      // IWYU pragma: keep
#include "models/mtp_model_base.h"       // IWYU pragma: keep
#include "models/qwen2.h"                // IWYU pragma: keep
#include "models/qwen2_5_vl.h"           // IWYU pragma: keep
#include "models/qwen2_vl.h"             // IWYU pragma: keep
#include "models/qwen3.h"                // IWYU pragma: keep
#include "models/qwen3_5.h"              // IWYU pragma: keep
#include "models/qwen3_moe.h"            // IWYU pragma: keep
#include "models/qwen3_vl.h"             // IWYU pragma: keep
#include "models/qwen3_vl_moe.h"         // IWYU pragma: keep
#elif defined(USE_ILU)
#include "models/qwen2.h"      // IWYU pragma: keep
#include "models/qwen3.h"      // IWYU pragma: keep
#include "models/qwen3_moe.h"  // IWYU pragma: keep
#elif defined(USE_MUSA)
#include "models/qwen3_5.h"      // IWYU pragma: keep
#include "models/qwen3_5_mtp.h"  // IWYU pragma: keep
#include "models/qwen3_next.h"   // IWYU pragma: keep
#elif defined(USE_CUDA)
#include "models/mimo.h"          // IWYU pragma: keep
#include "models/mimo_mtp.h"      // IWYU pragma: keep
#include "models/qwen2.h"         // IWYU pragma: keep
#include "models/qwen2_5_vl.h"    // IWYU pragma: keep
#include "models/qwen2_vl.h"      // IWYU pragma: keep
#include "models/qwen3.h"         // IWYU pragma: keep
#include "models/qwen3_5.h"       // IWYU pragma: keep
#include "models/qwen3_moe.h"     // IWYU pragma: keep
#include "models/qwen3_vl.h"      // IWYU pragma: keep
#include "models/qwen3_vl_moe.h"  // IWYU pragma: keep
#elif defined(USE_DCU)
#include "models/deepseek_v2.h"   // IWYU pragma: keep
#include "models/deepseek_v3.h"   // IWYU pragma: keep
#include "models/mimo.h"          // IWYU pragma: keep
#include "models/mimo_mtp.h"      // IWYU pragma: keep
#include "models/qwen2.h"         // IWYU pragma: keep
#include "models/qwen2_5_vl.h"    // IWYU pragma: keep
#include "models/qwen2_vl.h"      // IWYU pragma: keep
#include "models/qwen3.h"         // IWYU pragma: keep
#include "models/qwen3_5.h"       // IWYU pragma: keep
#include "models/qwen3_moe.h"     // IWYU pragma: keep
#include "models/qwen3_vl.h"      // IWYU pragma: keep
#include "models/qwen3_vl_moe.h"  // IWYU pragma: keep
#else
#error "Unsupported device type, only support NPU, CUDA, MLU, ILU and MUSA now."
#endif
