# DeepSeek 开源资料调研与可迁移改进

> 调研日期：2026-12-28。只采用公开资料中的可迁移思想，不复制任何外部仓库代码或数据。

## 1. 调研范围

| 资料 | 主要内容 | 与本任务关系 |
| --- | --- | --- |
| `deepseek-ai/DeepSeek-V3` 及 Technical Report (arXiv:2412.19437) | FP8 混合精度训练、DualPipe 流水并行、MoE 负载均衡、MTP | 面向自回归 LLM 训练，大部分不适用 |
| `deepseek-ai/DeepSeek-V4` / V4.1 Flash 技术报告 | CSA 压缩稀疏注意力、KV cache 压缩、百万上下文 | 需要改模型结构与权重，任务不允许 |
| `deepseek-ai/DeepInfer`（2026-10 开源） | 生产级推理框架、DSpark 投机解码 + 置信度调度验证、KV cache 命中统计、缓存生命周期管理 | **推理侧思想可迁移** |
| `DeepGEMM` / `FlashMLA` / `DeepEP` | GPU/NPU 算子与专家并行通信库 | 面向 GPU/特定架构，本任务不替换内核 |
| `3FS` / `Smallpond` 等 | 存储/数据流水线 | 与本任务无关 |

## 2. 哪些不能直接用

- **FP8 / 混合精度**：任务要求保持模型权重、输出规格与音视频精度，不能靠降精度换速度。
- **DualPipe、DeepEP、MoE 路由**：MiniMax-H3 FL2VA 是稠密单流 DiT，不存在 MoE 专家并行/流水线调度。
- **CSA 稀疏注意力**：属于模型架构改动，需要重训/改权重，违反“保持模型权重不变”。
- **FlashMLA/DeepGEMM**：CUDA 生态算子库，目标机是 Ascend 910C + CANN，且替换算子不属于去噪循环策略层。

## 3. 可迁移的思想与落地

### 3.1 投机验证反馈 → 残差反馈刷新预算（Error-Budget Guard）

DeepInfer 的 DSpark 用“草稿 → 验证 → 按置信度调整后续验证节奏”控制误差与加速的平衡。扩散去噪里：

- **草稿** = SGVE 速度外推后的复用步；
- **验证** = 周期性的完整 DiT 前向刷新；
- **验证残差** = 刷新点处外推速度 `v̂_s` 与真实速度 `v_s^true` 的相对偏差
  `r = ||v̂_s - v_s^true||_2 / (||v_s^true||_2 + ε)`；
- **节奏控制** = 维护 `r` 的指数滑动平均 `r̄`，当预测的累计漂移
  `r̄ · (连续复用步数 + 1) >= error_budget` 时提前强制完整刷新。

实现位置：

- C++：`DiffusionAccelOptions::error_budget`、`DiffusionAccelStrategy::compute_residual`、`before_step` 中的 `AccelReason::ERROR_BUDGET` 分支；
- Python 参考：`Options.error_budget`、`_compute_residual`、`before_step`；
- 配置开关：`--dit_h3_da_error_budget`，**默认 0.0 = 关闭**，不改变默认行为，需在目标机上按精度/速度权衡调参。

### 3.2 缓存命中与生命周期可观测性

DeepInfer 对 prefix cache 命中、缓存占用、生命周期做显式统计。本策略对应实现：

- `AccelStepLog` 记录每步 branch/reason/校正标记/阶段耗时/缓存字节；
- `AccelSummary` 记录 full/reuse/corrections/peer_refresh/peak/active cache；
- `reset()` 幂等释放全部张量，关闭路径零缓存分配。

### 3.3 失败闭环（fail-closed）

DeepInfer 生产服务对无效缓存/请求采用明确失败或回退路径。本策略对缓存未就绪、时间间隔异常、状态非有限、估计无效、并行对端异常统一回退完整 DiT，避免无效状态传播。

## 4. 诚实声明

- 以上改进只经过本地 NumPy 参考实现单测验证（`task_submission/tests`），**未在 Ascend 910C / MiniMax-H3 权重上做精度与加速比实测**。
- `error_budget` 默认关闭；是否启用、取值多少必须由目标机全量 VBench-50 评测决定。
- 没有使用 DeepSeek 的模型权重、训练数据或私有代码。
