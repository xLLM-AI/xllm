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

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "core/common/types.h"
#include "core/transport/shared_memory_transport.h"
#include "runtime/worker.h"
#include "worker.pb.h"

namespace xllm {

class WorkerService : public proto::DistributeWorker {
 public:
  WorkerService(runtime::Options options, const torch::Device& device);

  virtual ~WorkerService();

  // Call after RPC ingress stops and before joining outstanding requests.
  void begin_shutdown();

  void set_worker(std::unique_ptr<Worker> worker);

  void create_polling_shm_thread(
      std::unique_ptr<SharedMemoryTransport> input_shm_manager,
      std::unique_ptr<SharedMemoryTransport> output_shm_manager);

  // service functions
  void Hello(::google::protobuf::RpcController* controller,
             const proto::Status* request,
             proto::Status* response,
             ::google::protobuf::Closure* done) override;

  void InitModel(::google::protobuf::RpcController* controller,
                 const proto::InitModelRequest* request,
                 proto::Status* response,
                 ::google::protobuf::Closure* done) override;

  void ProcessGroupTest(::google::protobuf::RpcController* controller,
                        const proto::Empty* request,
                        proto::Status* response,
                        ::google::protobuf::Closure* done) override;

  void ProfileDeviceMemory(::google::protobuf::RpcController* controller,
                           const proto::Empty* request,
                           proto::DeviceMemory* response,
                           ::google::protobuf::Closure* done) override;

  void AllocateKVCache(::google::protobuf::RpcController* controller,
                       const proto::AllocateKVCacheRequest* request,
                       proto::Status* response,
                       ::google::protobuf::Closure* done) override;

  void AllocateKVCacheWithTransfer(
      ::google::protobuf::RpcController* controller,
      const proto::AllocateKVCacheRequest* req,
      proto::Status* resp,
      ::google::protobuf::Closure* done) override;

  void PullKVCache(::google::protobuf::RpcController* controller,
                   const proto::PullKVCacheRequest* req,
                   proto::Status* resp,
                   ::google::protobuf::Closure* done) override;

  void TransferBlocks(::google::protobuf::RpcController* controller,
                      const proto::BlockTransferInfos* req,
                      proto::TransferStatus* resp,
                      ::google::protobuf::Closure* done) override;

  void WaitForKVBlocksTransfer(google::protobuf::RpcController* controller,
                               const proto::WaitForKVBlocksTransferRequest* req,
                               proto::Status* resp,
                               google::protobuf::Closure* done) override;

  void PrefetchFromStorage(google::protobuf::RpcController* controller,
                           const proto::PrefetchRequest* req,
                           proto::Status* resp,
                           google::protobuf::Closure* done) override;

  void GetStoreKeyLayout(::google::protobuf::RpcController* controller,
                         const proto::Empty* req,
                         proto::StoreKeyLayout* resp,
                         ::google::protobuf::Closure* done) override;
  void GetCacheInfo(::google::protobuf::RpcController* controller,
                    const proto::Empty* req,
                    proto::CacheInfo* resp,
                    ::google::protobuf::Closure* done) override;

  void LinkCluster(::google::protobuf::RpcController* controller,
                   const proto::ClusterInfo* req,
                   proto::Status* resp,
                   ::google::protobuf::Closure* done) override;

  void UnlinkCluster(::google::protobuf::RpcController* controller,
                     const proto::ClusterInfo* req,
                     proto::Status* resp,
                     ::google::protobuf::Closure* done) override;

  void LinkP2P(::google::protobuf::RpcController* controller,
               const proto::P2PLinkWorkerRequest* req,
               proto::Status* resp,
               ::google::protobuf::Closure* done) override;

  void UnlinkP2P(::google::protobuf::RpcController* controller,
                 const proto::P2PLinkWorkerRequest* req,
                 proto::Status* resp,
                 ::google::protobuf::Closure* done) override;

  void ExecuteLLMModel(::google::protobuf::RpcController* controller,
                       const proto::LLMForwardRequest* request,
                       proto::LLMForwardResponse* response,
                       ::google::protobuf::Closure* done) override;

  void ExecuteVLMModel(::google::protobuf::RpcController* controller,
                       const proto::VLMForwardRequest* request,
                       proto::VLMForwardResponse* response,
                       ::google::protobuf::Closure* done) override;

  void ExecuteDITModel(::google::protobuf::RpcController* controller,
                       const proto::DITForwardRequest* request,
                       proto::DITForwardResponse* response,
                       ::google::protobuf::Closure* done) override;

  void GetLastLLMStepResult(::google::protobuf::RpcController* controller,
                            const proto::Empty* request,
                            proto::LLMForwardResponse* response,
                            ::google::protobuf::Closure* done) override;

  void GetLastVLMStepResult(::google::protobuf::RpcController* controller,
                            const proto::Empty* request,
                            proto::VLMForwardResponse* response,
                            ::google::protobuf::Closure* done) override;

  void Sleep(::google::protobuf::RpcController* controller,
             const proto::SleepRequest* req,
             proto::Status* resp,
             ::google::protobuf::Closure* done) override;

  void Wakeup(::google::protobuf::RpcController* controller,
              const proto::WakeupRequest* req,
              proto::Status* resp,
              ::google::protobuf::Closure* done) override;

  void StartProfile(::google::protobuf::RpcController* controller,
                    const proto::Empty* req,
                    proto::Status* resp,
                    ::google::protobuf::Closure* done) override;

  void StopProfile(::google::protobuf::RpcController* controller,
                   const proto::Empty* req,
                   proto::Status* resp,
                   ::google::protobuf::Closure* done) override;

 private:
  template <typename Request, typename Response>
  void handle_model_rpc(google::protobuf::RpcController* controller,
                        const Request* request,
                        Response* response,
                        google::protobuf::Closure* done);

  template <typename Operation>
  void schedule_status(proto::Status* resp,
                       google::protobuf::Closure* done,
                       Operation operation);

  void handle_cluster_link(const proto::ClusterInfo* req,
                           proto::Status* resp,
                           google::protobuf::Closure* done,
                           bool link);

  Status prepare_kv_cache_allocation(
      const proto::AllocateKVCacheRequest& request,
      KVCacheAllocation* allocation) const;

  void allocate_kv_cache(::google::protobuf::RpcController* controller,
                         const proto::AllocateKVCacheRequest* request,
                         proto::Status* response,
                         ::google::protobuf::Closure* done,
                         bool with_transfer);

  std::vector<SpeculativeTokenStats> step_model(const ForwardInput& input,
                                                ForwardOutput& cpu_output);
  void step_dit_model(const DiTForwardInput& input, ForwardOutput& cpu_output);

  std::vector<SpeculativeTokenStats> collect_output(const ForwardOutput& output,
                                                    ForwardOutput& cpu_output);

  void poll_shm(std::unique_ptr<SharedMemoryTransport> output_shm_manager);
  void poll_dit_shm(std::unique_ptr<SharedMemoryTransport> output_shm_manager);

  DISALLOW_COPY_AND_ASSIGN(WorkerService);

 private:
  // runtime options
  runtime::Options options_;

  std::atomic<bool> initialized_{false};

  Device device_;

  std::unique_ptr<Stream> stream_;

  std::unique_ptr<Worker> worker_;

  std::unique_ptr<SharedMemoryTransport> input_shm_manager_;
  std::thread polling_thread_;

  std::unique_ptr<ThreadPool> threadpool_;

  ThreadPool copy_threadpool_{/*num_threads=*/5,
                              /*cpu_binding=*/false,
                              /*pool_name=*/"WorkerService.copy"};

  // A Put waits for the backend and the data transfer. Run independent
  // snapshots concurrently without taking threads from foreground Gets.
  static constexpr size_t kStoreThreadsPerDirection = 5;
  ThreadPool writeback_threadpool_{kStoreThreadsPerDirection,
                                   /*cpu_binding=*/false,
                                   /*pool_name=*/"WorkerService.writeback"};
  ThreadPool store_threadpool_{kStoreThreadsPerDirection,
                               /*cpu_binding=*/false,
                               /*pool_name=*/"WorkerService.store"};
};

}  // namespace xllm
