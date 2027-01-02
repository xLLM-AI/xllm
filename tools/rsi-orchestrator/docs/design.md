# RSI 编排框架设计文档

## 1. 目标与边界

本框架面向 Ascend 大模型的生产级自治研发与优化：接收自然语言或结构化任务，形成可审查的执行契约；在隔离的多 Agent 上下文中调用 xLLM、vLLM/OpenAI-compatible 等后端；持久化运行状态与原始证据；通过独立验证器决定是否继续阶段；把可复用根因和修复策略沉淀为经验。

框架核心不绑定具体模型、硬件数量或拓扑名称。`scenarios/qwen4-35b-a3b-a3.json` 只是生产验收场景配置；`simulated_xllm` 只用于无 NPU 演练，任何模拟证据都会被标记为 `production_ready=false`。

### 1.1 不可妥协的约束

1. 缺失必填项、冲突约束和模糊验收标准必须阻断，由框架列出问题，不得静默补全。
2. 运行状态必须能跨进程查询与恢复；强杀后不重跑已成功前置阶段。
3. Agent 不共享可变上下文；只能交接结构化产物和可校验证据。
4. 验证器从原始文件重新计算，不信任 Agent 的口头摘要或预填结果。
5. 模拟、声明和实测证据严格区分；生产模式只接受 `measured` 且通过原始数据门禁的证据。
6. 无硬件运行只能形成演练记录，不得替代真实 NPU、真实权重和真实服务证据。

## 2. 用户侧交互契约

### 2.1 输入

入口支持两类输入：

- `TaskRequest` JSON：推荐用于自动化和验收；字段包括 `goal`、`target_model`、`target_hardware`、`backend`、`workload`、`slo`、`required_features`、`constraints`、`success_criteria`、`source_refs`、`options`。
- 自然语言：`PromptParser` 只解析用户明确写出的键值事实（目标、模型、硬件、负载、特性等）。验收标准若缺少比较符或阈值会返回澄清问题。

必填项为 `goal`、`target_model`、`target_hardware`、`workload`、`success_criteria`。缺少任一项时，`IntentPlanner` 返回 `planned=false` 和逐项问题；`prepare` 创建 `waiting_for_input` 运行并保留 `run_id`，`run` 不启动任何 Agent。用户补全后通过 `resolve` 对同一 `run_id` 重新规划。

### 2.2 输出与只读观测

运行目录固定包含：

```text
runs/<run_id>/
  manifest.json        # 代码/配置/输入哈希、主机、Python、后端、场景
  state.json           # 原子写入的权威状态
  events.jsonl         # 追加式事件流（seq、时间、类型、结构化数据）
  checkpoints/         # 任务/阶段快照与哈希
  artifacts/           # 结构化工作产物
  agents/<task_id>/    # 每个 Agent 独占的隔离目录
  evidence/            # 由 RunStore 统一复制并记录 SHA256 的证据
  evidence.jsonl       # 可选导出索引（由状态内 evidence 派生）
```

`status` 仅读取 `state.json` 和 `events.jsonl`，不写文件、不追加事件；重复调用不会改变运行结果。

## 3. 核心模块

### 3.1 规划器 `IntentPlanner`

规划器先校验必填项与 `success_criteria` 结构，再调用经验库召回，生成 `TaskSpec` 和 DAG。DAG 固定包含：

- `baseline-env` → `baseline-accuracy`
- 每个必需特性一个 `feature-<index>-<slug>`，统一依赖 `baseline-accuracy`
- `measure-precision`、`measure-performance` 并行，依赖全部特性任务
- `measure-e2e` 依赖精度与性能
- `verify-cleanup` 依赖 E2E
- `verify` 依赖全部基线、测量与清理任务
- `deliver` 依赖独立验证

任务图只有声明过的阶段：`baseline`、`implementation`、`measurement`、`verification`、`delivery`。DAG 约束使阶段跳转在契约层不可表达；运行时 `_validate_contract` 仍会再次检查非法阶段、缺失依赖、反向依赖和未完成的早期阶段任务。

### 3.2 运行状态与事件 `RunStore`

- `state.json` 用临时文件 + `fsync` + `os.replace` 原子替换。
- `events.jsonl` 在文件锁保护下追加，每条事件包含 `seq`、时间、运行 ID、类型和结构化数据。
- 每次任务结果都会写入 `state.json` 并生成检查点；每阶段完成后再生成一个阶段检查点。
- `resume` 先校验已登记证据是否存在且 SHA256 一致，再把 `running` 任务恢复为 `pending`；已成功任务保持完成，不重复执行。
- 证据入库统一复制到 `evidence/`，记录 `id`、`kind`、路径、SHA256、`authenticity`、`production_ready` 与来源任务。

### 3.3 多 Agent 调度与隔离

`Orchestrator` 用线程池调度 DAG；每个可运行任务获得唯一 `agents/<task_id>/`。Agent 输入只包含自己的 `AgentTask`、只读 `TaskSpec`、召回的经验和适配器；只有 verifier/integrator 获得深拷贝的只读状态快照。Agent 通过 `AgentResult` 返回：

- `success` / `blocked`
- 结构化 `artifacts`（路径、kind、authenticity、摘要、metadata）
- metrics、defect、失败签名、可选澄清问题

`ResourceManager` 对 `backend:exclusive`、`host:preflight`、`host:cleanup` 和 `*:exclusive` 资源提供容量 1 的信号量；`workspace:isolated` 和只读资源允许并发。资源按名称排序获取，避免死锁。

### 3.4 失败、缺陷与重试

当任务失败（非显式 blocked）时：

1. `DefectLedger.open_or_update` 按失败签名去重并累计尝试次数。
2. 失败任务的签名、摘要和证据进入缺陷记录；下一次尝试前从经验库召回可能的修复方案。
3. 未超过 `max_attempts` 时任务回到 `pending` 重新调度；成功后将缺陷标为 `fixed`，但不会直接关闭。
4. 只有独立验证通过后，`fixed` 缺陷才由验证器返回的 `verified_defect_ids` 标记为 `verified`，并写入经验库。

遇到 `blocked=true`（如顶层硬件不足、权重缺失或无真实实现命令）时立即停止启动新任务，等待已运行任务收尾，并把运行状态置为 `blocked`；不会用空产物伪造成功。

### 3.5 独立验证 `Verifier`

验证器不调用产生证据的 Agent，也不使用 Agent 总结；它从 `state.evidence` 找到原始文件，检查：

1. 文件存在性和 SHA256 与登记值一致；
2. 必需证据 kind 是否存在：`preflight`、`environment`、`baseline`、`accuracy`、`benchmark`、`e2e`、`cleanup`；
3. 真实性是否符合模式：生产模式必须全部为 `measured`，且关键 payload 的 `production_ready=true`；
4. 每个必需特性是否有逐项 passed 证据；
5. 每个实现任务是否留下了 `implementation` 证据，而非只有口头完成；
6. `success_criteria` 的每个显式 `evaluator` 是否通过，缺指标、缺证据或未知 evaluator 一律失败；
7. 清理证据是否 `clean=true` 且无残留进程；
8. 阻塞缺陷是否已开放，修复缺陷是否带有效证据引用。

`passed` 和 `production_ready` 分开：离线演练可以在 `allow_simulated=true` 时得到 `passed=true`，但始终 `production_ready=false`；生产场景必须有真实 8 die/P4D4 和实测数据才能得到 `production_ready=true`。

### 3.6 经验库 `ExperienceStore`

经验文件为 JSONL，每条记录包含 `signature`、模型、硬件、后端、症状、根因、修复、验证证据、标签、置信度和使用次数。相同签名会合并使用次数并补证据；召回按文本 token、模型/硬件/后端及标签加权。规划阶段把召回结果写入 `TaskSpec.metadata.experience_hints`，但不自动修改用户契约，避免经验覆盖明确需求。

## 4. 后端适配层

### 4.1 `BackendAdapter` 契约

每个后端实现统一方法：`preflight`、`collect_environment`、`run_baseline`、`run_accuracy`、`run_benchmark`、`run_e2e`、`run_shell`、`verify_cleanup`、`describe`。框架不依赖具体后端 CLI 名称。

### 4.2 `XLLMAdapter`

配置字段包括 `executor`（local/ssh）、主机、工作目录、所需设备数/通用拓扑参数、模型路径、xLLM 可执行文件或健康地址，以及 baseline/accuracy/benchmark/e2e/cleanup 命令模板。命令通过占位符获取模型、上下文、并发、时长、拓扑和目标输出目录；结果可从 JSON 文件或 stdout 的 `RSI_RESULT_JSON:` 解析。任何未配置的命令均返回 `blocked`，不生成伪成功。

preflight 实测设备列表、模型目录/config、xLLM 可执行文件和健康接口；所需设备不足、模型缺失、上下文不足或健康检查失败均产生 blocking issue。拓扑检查只比较配置给出的数值关系，不对特定拓扑名称或设备数量做硬编码。

### 4.3 `VLLMAdapter`

继承同一后端契约，优先使用配置命令；在纯 HTTP 模式下使用 `base_url`/`model` 进行健康检查，并通过 OpenAI-compatible `/v1/completions` 做可配置采样，记录原始延迟和 token 统计。这样 xLLM 与 vLLM 可通过配置切换，框架任务图保持不变。

### 4.4 模拟后端

`SimulatedAdapter` 用于无 NPU 验收演练，冻结 `authenticity=simulated` 与 `production_ready=false`。它可注入一次性精度失败来验证重试和缺陷闭环，但生产场景禁止将 simulated 计入通过。

## 5. 生产场景配置

`scenarios/qwen4-35b-a3b-a3.json` 将任务书中的模型、负载、必选特性、并行/缓存/调度要求和验收标准作为配置输入：

- 19 类必选特性：TP、EP/AllToAll、DP、PD、SP、PCP、DCP、异步调度、ACL Graph、Pre-launch、投机解码、PD layerwise、Prefix/Radix、Host cache、Cache offload、Prefill KV offload、Rolling weight、共享缓存后端、交叉组合回归。
- 验收：拓扑、真实性、精度、GSM8K C=1/C=16、额外数据集偏差、TPOT、1M 长上下文、长稳无失败、24 小时预算、清理。
- 运行前必须配置真实的 8 die A3、模型权重路径、xLLM 工作目录和证据命令；缺一则在 preflight 或实现阶段阻断并写明原因。

## 6. 代码与测试追溯

`tests/test_f1_*` 至 `tests/test_f7_*` 与 `test_e1_*` 对应任务书 F1–F7/E1；`tests/test_f6_resume.py` 使用真实子进程强杀验证断点恢复；`pytest -q` 当前通过 17 项。离线演示入口见 `python3 -m rsi_orchestrator demo`，只读观测入口见 `status`，独立核验入口见 `verify`。

## 7. 已知边界与后续

- 本仓库完成的是通用编排框架与 Qwen4 生产场景配置；真实模型的算子/并行/缓存/调度实现、24 小时实机验收还需在具备 8 die A3 与 Qwen4-35B-A3B 权重的环境执行。
- 当前环境仅提供小规模 A3 切片；preflight 会如实报告设备数不足、模型缺失等阻塞，不能用模拟结果替代生产验收。
- 真实模型特性实现应按任务图逐项产出代码、测试和原始测量证据，再通过 `verify` 和最终 xLLM PR 提交；框架不会把无证据的“完成”写入经验库。

## 8. 当前阶段状态与评审焦点

截至 2026-12-23：

- 框架的 F1–F7/E1 基础能力已经实现，`pytest -q` 通过 17 项；离线 E2E 演练会产生 `completed`、`verification_passed=true`、`authenticity=simulated`、`production_ready=false` 的诚实结果。
- 现有 A3 切片（2 个 davinci 设备）上的真实 preflight 已运行并记录在 `reports/preflight-a3-slice.json`：目标需要 8 个设备、模型目录不存在、xLLM 可执行文件不存在，因此被阻断。
- 生产场景 `scenarios/qwen4-35b-a3b-a3.json` 已把 19 类必选特性、1M 长上下文、模型级精度、TPOT、长稳和 24 小时预算编码为结构化契约。

本次设计评审请重点确认：

1. 执行契约字段与任务书验收项是否完整对应；
2. 多 Agent 隔离、独立验证和经验库的边界是否符合验收预期；
3. 真实 8 die A3 + Qwen4-35B-A3B 环境中的命令模板、真实实现 Agent handler 和证据格式是否需要在正式实现前调整。
