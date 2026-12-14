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

#include <cstdint>

#include "core/framework/config/dit_config.h"
#include "core/framework/parallel_state/parallel_args.h"

namespace xllm {

enum class MiniMaxH3Ref2VATarget {
  DISABLED,
  UNSUPPORTED,
  ASCEND_A3,
  ASCEND_910B2,
};

inline const char* minimax_h3_ref2va_topology_reject_reason(
    MiniMaxH3Ref2VATarget target,
    const ParallelArgs& parallel,
    const DiTConfig& config) {
  const int32_t ranks = parallel.world_size();
  const bool a3 = target == MiniMaxH3Ref2VATarget::ASCEND_A3;
  const bool b2 = target == MiniMaxH3Ref2VATarget::ASCEND_910B2;
  if (config.dit_minimax_h3_vae_decoder_partition() && (!a3 || ranks != 16)) {
    return "dit_minimax_h3_vae_decoder_partition requires Python MiniMax-H3 "
           "Ref2VA on 16 Ascend A3 ranks with TP2, SP8 and VAE16";
  }
  if (config.dit_minimax_h3_rainfusion_enabled() && !b2 &&
      (!a3 || ranks != 16)) {
    return "RainFusion requires Python MiniMax-H3 Ref2VA on 4 or 8 Ascend "
           "910B2 ranks or 16 Ascend A3 ranks";
  }
  if (target == MiniMaxH3Ref2VATarget::DISABLED) {
    return nullptr;
  }
  const bool tp2 = parallel.tp_size() == 2 && parallel.sp_size() == ranks / 2;
  const bool valid_a3 = a3 && tp2 && (ranks == 4 || ranks == 8 || ranks == 16);
  const bool valid_b2 =
      b2 && ((ranks == 4 && tp2) ||
             (ranks == 8 &&
              (tp2 || (parallel.tp_size() == 4 && parallel.sp_size() == 2) ||
               (parallel.tp_size() == 8 && parallel.sp_size() == 1))));
  if ((!valid_a3 && !valid_b2) || parallel.vae_size() != ranks ||
      parallel.cfg_size() != 1 || parallel.dp_size() != 1) {
    return "Python MiniMax-H3 Ref2VA requires TP2 on 4, 8 or 16 Ascend A3 "
           "ranks, TP2 on 4 Ascend 910B2 ranks or TP2, TP4 or TP8 on 8 "
           "Ascend 910B2 ranks, with TP*SP=world, VAE=world, CFG1 and DP1";
  }
  return nullptr;
}

}  // namespace xllm
