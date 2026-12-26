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

#include "xllm-omni/core/framework/parallel_state/dit_parallel_args.h"

#include <glog/logging.h>

#include <vector>

#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm/core/framework/parallel_state/rank_generator.h"
#include "xllm/core/util/net.h"

namespace xllm_omni {

void DiTParallelArgs::create_process_groups(const std::string& master_addr,
                                            const torch::Device& device) {
  CHECK_LE(sizes.cfg, 2);
  CHECK_GT(sizes.vae, 0);
  CHECK_EQ(world_size % sizes.vae, 0);
  CHECK_GT(sizes.text_encoder_tp, 0);
  CHECK_EQ(world_size % sizes.text_encoder_tp, 0);

  const xllm::RankGenerator generator(world_size);
  const std::vector<int32_t> dims = {sizes.tp, sizes.sp, sizes.cfg, sizes.dp};
  const std::vector<std::string> order = {"tp", "sp", "cfg", "dp"};
  std::string host;
  int32_t port = 0;
  xllm::net::parse_host_port_from_addr(master_addr, host, port);
  world = xllm::create_process_group(
      rank, world_size, world_size, ++port, false, host, "world_group", device);
  // Reserve a port for every replica so all ranks advance in the same order.
  auto create = [&](const std::string& name, const xllm::RankGroup& group) {
    const int32_t group_port = port + group.index + 1;
    port += group.count;
    if (DiTConfig::get_instance().dit_debug_print()) {
      LOG(INFO) << "Creating " << name << " group " << group.index
                << " for rank " << rank << ", local rank " << group.rank
                << ", size " << group.ranks.size() << ", port " << group_port;
    }
    return xllm::create_process_group(rank,
                                      group.rank,
                                      group.ranks,
                                      world_size,
                                      group.ranks.size(),
                                      group_port,
                                      host,
                                      name + "_group",
                                      device);
  };
  tp = create("tp", generator.get_rank_group("tp", dims, order, rank));
  sp = create("sp", generator.get_rank_group("sp", dims, order, rank));
  cfg = create("cfg", generator.get_rank_group("cfg", dims, order, rank));
  dp = create("dp", generator.get_rank_group("dp", dims, order, rank));

  // VAE and text encoders partition the world independently of the denoiser.
  auto replicas = [&](const std::string& name, int32_t size) {
    return generator.get_rank_group(
        name, {size, world_size / size}, {name, "replica"}, rank);
  };
  vae = create("vae", replicas("vae", sizes.vae));
  text_encoder_tp = create("text_encoder_tp",
                           replicas("text_encoder_tp", sizes.text_encoder_tp));
}

}  // namespace xllm_omni
