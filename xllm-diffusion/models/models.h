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

#pragma once

#if defined(USE_NPU)
#include "xllm-diffusion/models/pipelines/pipeline_flux.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_flux2.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_flux_control.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_flux_fill.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_minimax_h3.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_qwenimage_edit_plus.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_wan_i2v.h"  // IWYU pragma: keep
#elif defined(USE_MLU)
#include "xllm-diffusion/models/pipelines/pipeline_flux.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_flux_control.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_flux_fill.h"  // IWYU pragma: keep
#elif defined(USE_CUDA)
#include "xllm-diffusion/models/pipelines/pipeline_longcat_audiodit.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_longcat_image.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_longcat_image_edit.h"  // IWYU pragma: keep
#elif defined(USE_DCU)
#include "xllm-diffusion/models/pipelines/pipeline_flux.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_longcat_image.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_qwenimage_edit_plus.h"  // IWYU pragma: keep
#include "xllm-diffusion/models/pipelines/pipeline_wan_i2v.h"  // IWYU pragma: keep
#endif
