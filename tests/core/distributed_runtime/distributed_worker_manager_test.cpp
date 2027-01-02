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

#include "core/distributed_runtime/distributed_worker_manager.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/runtime/worker_client.h"

namespace xllm {
namespace {

class RecordingWorkerClient final : public WorkerClient {
 public:
  void get_cache_info(uint64_t& cluster_id,
                      std::string& addr,
                      uint16_t& port) override {
    cluster_id = cache_cluster_id_;
    addr = cache_addr_;
    port = cache_port_;
  }

  bool link_p2p(const std::string& remote_addr) override {
    remote_addr_ = remote_addr;
    return link_p2p_result_;
  }

  bool unlink_p2p(const std::string& remote_addr) override {
    ++unlink_p2p_calls_;
    return remote_addr == remote_addr_;
  }

  uint64_t cache_cluster_id_ = 0;
  std::string cache_addr_;
  uint16_t cache_port_ = 0;
  bool link_p2p_result_ = true;
  int32_t unlink_p2p_calls_ = 0;
  std::string remote_addr_;
};

}  // namespace

TEST(DistributedWorkerManagerTest, AppendsCacheEndpointsInWorkerRankOrder) {
  auto first = std::make_shared<RecordingWorkerClient>();
  first->cache_cluster_id_ = 22;
  first->cache_addr_ = "worker-rank-0";
  first->cache_port_ = 1002;
  auto second = std::make_shared<RecordingWorkerClient>();
  second->cache_cluster_id_ = 11;
  second->cache_addr_ = "worker-rank-1";
  second->cache_port_ = 1001;
  DistributedWorkerManager distributed_worker_manager({first, second});
  std::vector<uint64_t> ids = {99};
  std::vector<std::string> addresses = {"existing"};
  std::vector<uint16_t> source_ports = {999};

  distributed_worker_manager.get_cache_info(ids, addresses, source_ports);

  EXPECT_EQ(ids, (std::vector<uint64_t>{99, 22, 11}));
  EXPECT_EQ(
      addresses,
      (std::vector<std::string>{"existing", "worker-rank-0", "worker-rank-1"}));
  EXPECT_EQ(source_ports, (std::vector<uint16_t>{999, 1002, 1001}));
}

TEST(DistributedWorkerManagerTest, P2pFailureStillDispatchesEveryRank) {
  auto first = std::make_shared<RecordingWorkerClient>();
  auto second = std::make_shared<RecordingWorkerClient>();
  DistributedWorkerManager distributed_worker_manager({first, second});
  EXPECT_FALSE(distributed_worker_manager.link_p2p({}));
  first->link_p2p_result_ = false;
  EXPECT_FALSE(distributed_worker_manager.link_p2p({"p2p-0", "p2p-1"}));
  EXPECT_TRUE(distributed_worker_manager.unlink_p2p({"p2p-0", "p2p-1"}));
  EXPECT_EQ(first->unlink_p2p_calls_, 1);
  EXPECT_EQ(second->unlink_p2p_calls_, 1);
  EXPECT_EQ(first->remote_addr_, "p2p-0");
  EXPECT_EQ(second->remote_addr_, "p2p-1");
}

}  // namespace xllm
