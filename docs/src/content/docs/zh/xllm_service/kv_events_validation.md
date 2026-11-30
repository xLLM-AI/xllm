---
title: "KV 路由验证与协议对照"
---
<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

## 两个 Prefill 与两个 Decode 实例的验证

2026-10-21 在 ARM64 Ascend A3 环境使用 GLM-5.3 W8A8 六层视图完成 native RPC 2P2D 联测。
四个实例各使用一张 Ascend 卡，TP=1、DP=1；先启动独立 etcd，再启动 service 和引擎。
六层视图裁剪配置、量化描述和权重索引，12 个权重分片均为原模型的软链接，未复制权重。
服务通过 etcd 发现实例，按发现规则自动订阅两个 P 的 ZMQ 端点。

共完成 20 次真实请求，结果包括：

- A/B 前缀分别预热到 P0/P1；四轮交替重复共 8 次请求全部保持对应 P，
  每次引擎命中计数增加 384，客户端 `prompt_tokens_details.cached_tokens=384`。
- 9 次不同前缀请求制造 Device 淘汰。A 的索引变为 Device 命中 0、Host-only 命中 384；
  再次请求 A 仍选择 P0，实际命中 384，随后索引变为 Device 命中 384、Host-only 命中 0。
- 两个 D 的生成计数均有增加，覆盖两条 Decode 路径。

该次验证设置 `max_cache_size=16777216`、`host_blocks_factor=4`、
`max_seqs_per_batch=1`、`max_tokens_per_batch=512`、`num_speculative_tokens=0`，
启用 Python 模型和 ACL Graph。就绪时四张卡分别占用 37051–37381 MiB HBM，
包含原有约 3 GiB 基线占用；该数字为就绪快照，不是显存峰值。
本轮验证六层模型的事件、分层复用和路由正确性，不评价减层模型的生成质量。
引擎退出仍需超时强制清理，本轮未改动该行为。

## 与 Motor / llm-d 的源码对照

核对版本：Motor 上游 master `8de05c7`，llm-d-router main `ee50ad2`。
以下比较针对事件消费与索引，不表示本版已经具有两者的完整调度、发现和运维能力。

| 方面 | Motor KVConductor | llm-d | 本版 xllm-service |
| --- | --- | --- | --- |
| 配置入口 | Coordinator 的 `scheduler_config.kv_conductor_config` | EPP 插件的 `kvEventsConfig` | `kv_events_config_file` 指向发现规则或静态流清单 |
| 端点管理 | 实例加入/退出时，由 Coordinator 注册/注销 Conductor 订阅 | 根据端点生命周期增删订阅，事件端口按基础端口加 DP rank 推导 | 后台对照已有实例快照增删订阅；端口按业务端口、offset 和 DP rank 推导 |
| 进程组织 | Python Coordinator 调用 Rust KVConductor 的 HTTP 接口 | Go 事件池和索引可嵌入 EPP 插件 | C++ 模块嵌入 service，独立后台接收线程 |
| 分层索引 | HBM 前缀树和 CPU/Disk 连续后缀索引 | 引擎键到请求键映射，维护持有端点及 DeviceTier | 引擎键到内部内容键映射，Device/Host 独立驻留，按实例/DP 查询连续前缀 |
| 路由接入 | Coordinator 查询目录后结合负载和各介质代价选点 | prefix cache producer/scorer 接入 EPP 调度 | CAR 直接查询进程内目录，结合分层命中与负载选实例 |

两者都将“事件传输/解码”“缓存元数据索引”“路由评分”分开。当前保留
`kv_event_decoder`、`KVIndex`、`KVDirectory` 的职责边界；
实例发现复用现有 service 实例目录，CAR 在调度策略层消费命中结果。
端点自动推导仍需要统一端口规则；若部署允许任意端口，可再增加显式端点元数据。

恢复协议需要单独适配：Motor 当前 replay 客户端读取
`[空分隔帧, seq, payload]` 并以 UINT64_MAX 结束，与当前 xLLM 的封装可对接；
但该版本实时接收循环直接消费 payload，并没有与本版相同的持续序号断档检查。
llm-d 当前区分历史 replay 与独立 snapshot 端点：snapshot 使用 REQ 发送
`snapshot`，接收水位、publisher identity 和事件批次；历史 replay 解析带 topic 的事件帧。
因此不能仅凭实时事件采用 vLLM 风格，就认为当前 xLLM 的恢复端点也能直接接入
任意版本 llm-d。本版明确消费当前 xLLM 的全量快照恢复协议。

参考源码：

- [Motor 配置](https://github.com/Ascend/MindIE-Motor/blob/8de05c73b983e2fb0e4c191324fc0c6ced65cc7e/motor/config/coordinator.py)、[实例注册](https://github.com/Ascend/MindIE-Motor/blob/8de05c73b983e2fb0e4c191324fc0c6ced65cc7e/motor/coordinator/api_client/conductor_api_client.py)、[订阅与 replay](https://github.com/Ascend/MindIE-Motor/blob/8de05c73b983e2fb0e4c191324fc0c6ced65cc7e/motor/kv_conductor/src/zmq_subscriber.rs)、[分层索引](https://github.com/Ascend/MindIE-Motor/blob/8de05c73b983e2fb0e4c191324fc0c6ced65cc7e/motor/kv_conductor/src/indexer/mod.rs)。
- [llm-d 配置](https://github.com/llm-d/llm-d-router/blob/ee50ad27dab73be9d66029e920dd1578437fe388/pkg/kvevents/pool.go)、[端点订阅管理](https://github.com/llm-d/llm-d-router/blob/ee50ad27dab73be9d66029e920dd1578437fe388/pkg/epp/framework/plugins/requestcontrol/dataproducer/preciseprefixcache/extractor.go)、[恢复协议](https://github.com/llm-d/llm-d-router/blob/ee50ad27dab73be9d66029e920dd1578437fe388/pkg/kvevents/zmq_subscriber.go)、[索引接口](https://github.com/llm-d/llm-d-router/blob/ee50ad27dab73be9d66029e920dd1578437fe388/pkg/kvcache/kvblock/index.go)。
