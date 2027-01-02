# Diffusion Acceleration 算法设计文档

> 任务：`【xLLM】【2026年12月社区任务】Diffusion Acceleration 算法开发`
> 目标：xLLM v0.12.0 / MiniMax-H3 FL2VA 联合去噪循环，可独立启停的推理加速策略

## 1. 背景与目标

MiniMax-H3 FL2VA 生成 960×544、124 帧、24 FPS 视频及配套音频。联合去噪阶段使用
50 个 sigma 点、50 步原生 DiT/Scheduler 调用（每步音视频共享一次联合 DiT 前向）。
每个采样区间都调用完整 DiT 代价高昂；当相邻采样时刻状态变化较小时，可以复用已有
速度估计并让原生 scheduler 继续推进采样，在画面运动加快或场景变化时恢复完整前向，
并在恢复时校正复用期间累计的积分误差。

验收目标：

- 性能：联合去噪阶段加速比 > 2.1×（关闭总耗时 ÷ 开启总耗时，含门控探针、前向、缓存读写、
  速度估计、校正、通信与调度）；
- 精度（50 条 VBench 提示词，对照关闭加速原生输出，在视频压缩前逐帧配对）：
  PSNR > 25.4 dB、LPIPS < 0.12、SSIM > 0.84（按视频均值再对 50 条等权平均）；
- 音频另行检查时长、采样率、完整性与音质；
- 不修改模型权重、采样时间表、输出规格与外部调用方式；门控仅依据运行时状态，
  不按提示词/样本编号预设分支。

## 2. 总体架构

- 新增模块：`xllm/models/dit/utils/diffusion_acceleration_strategy.h`（header-only 策略类）。
- 策略实例**按请求**在 `MiniMaxH3PipelineImpl::forward()` 内构造，RAII guard 在函数返回
  （正常、取消、异常）时调用 `reset()` 释放缓存；不同请求不共享任何状态。
- 配置开关（`DiTConfig` / global flags）：
  - `dit_diffusion_acceleration_enabled`（默认 `false`）：关闭时走原生去噪循环，不创建策略、
    不分配算法缓存，输出与原生路径一致；
  - `dit_diffusion_acceleration_threshold`（默认 `0.3`）：频谱门控阈值；
  - `dit_diffusion_acceleration_power`（默认 `3.0`）：频谱门控幂指数。
- 接入位置：`pipeline_minimax_h3.h` 联合去噪 for 循环；每步固定顺序
  `before_step → after_step → scheduler_step → apply_correction → verify_step`。
- 一个请求的完整流程：`initialize`（建立时间网格/探针基/并行组）→ 每步五接口 →
  RAII `reset()` 输出请求汇总并释放缓存。

## 3. 状态与数据结构（请求隔离）

| 字段 | 含义 |
|---|---|
| `t_video[] / t_audio[]` | 两路实际 solver 时间网格（长度 `num_steps+1`，H3 为 `t=1-σ`，由 `MiniMaxH3Scheduler::sigmas()` 构造，保留各自 shift 与步长） |
| `condition_video_rows / condition_audio_rows` | 条件行数量；门控/估计/校正只处理待生成 suffix 行，不修改条件行 |
| `spatial_grid (t,h,w)` | 视频 patch 网格 `(latent_frames, latent_height/patch_h, latent_width/patch_w)`，仅含待生成区域，不混入文本或条件行 |
| `history_`（最多 4 条刷新记录） | 每条 `{step, t_video, t_audio, v_video, v_audio, x_video, x_audio, v_probe_video}`：仅保存完整前向的真实速度/状态及速度谱探针；估计值与校正值永不写入 |
| `ref_spectrum_` | 最近一次完整前向步开始时生成视频 latent 的频谱探针 |
| `cur_spectrum_ / prev_probe_` | 当前步及上一步的生成视频 latent 频谱探针（用于计算谱漂移与单步谱变化） |
| `reuse_steps_ / reuse_dt_* / reuse_integral_* / reuse_start_velocity_*` | 当前复用区间的步数、时间跨度 `Σdt`、速度估计积分 `Σdt·v_est`、区间起始估计速度（音视频分开） |
| `pending_correction_video/audio_` | 刷新步计算出的 RAIC 校正值，等待 `apply_correction` 应用并清除 |
| `basis_h_ / basis_w_ / spectral_weights_` | 预计算 8×8 平均池化+DCT-II 基矩阵与频域权重 `1+u+v`（仅 enabled 时分配） |
| `logs_`（`step_log`） | 每步 `{step, refresh, reason, gate_score, spectral_change, correction_applied, video_t, audio_t, gate_ms, forward_ms, step_ms}`；`reset()` 输出请求级汇总与缓存峰值 |
| `error_` | 异常/无效数值标记（不传播到后续更新） |

`enabled=false` 时不构造策略、不分配 `history_`、探针与任何缓存张量。

## 4. 公式与更新顺序

### 4.1 频谱探针

1. 生成视频 suffix 行 `[1, F·h_p·w_p, D]` → `[F, h_p, w_p, D]` → 对通道维取均值 → `X ∈ R^{F×h_p×w_p}`。
2. 预计算（CPU FP64，常驻设备 FP32）：平均池化矩阵 `P_h ∈ R^{8×h_p}`、`P_w ∈ R^{8×w_p}`，
   正交 DCT-II 矩阵 `D ∈ R^{8×8}`，`A_h = D·P_h`、`A_w = D·P_w`。
3. 探针 `S_t = A_h · X · A_w^T ∈ R^{F×8×8}`（逐帧带符号 DCT 系数，纯 matmul，不依赖 NPU FFT）。
4. 两个谱探针 `A, B` 的加权相对 L2 谱变化定义为
   `sc(A, B) = sqrt( Σ_{f,u,v} w_uv (A - B)^2 / (Σ_{f,u,v} w_uv B^2 + 1e-8) )`，
   其中 `w_uv = 1 + u + v`。

### 4.2 频谱门控（before_step）

在第 `k` 步（`P_k` 为当前生成视频 latent 谱探针，`P_ref` 为上次刷新步 latent 谱探针）：

- 累计谱漂移：`R_k = sc(P_k, P_ref)`；
- 单步谱变化：`S_k = sc(P_k, P_{k-1})`；
- 归一化谱漂移（以当前局部谱位移为尺度的复用步数）：`r_k = R_k / max(S_k, 1e-8)`；
- 速度谱曲率：取 `history_` 最近两条刷新记录的速度谱探针 `V_a, V_b`，
  `C_k = sc(V_b, V_a) / max(1, step_b - step_a)`（平均每步速度谱相对变化）；
- 综合门控分数：
  `score = max( C_k / 0.205, r_k · exp(-0.03·k) / 1.6, S_k / 0.17 )`；
- 归一化谱变化指标：`spectral_change = 0.66943295 · score`；
- 门控值：`gate = spectral_change ** power`。

当且仅当 `spectral_change` 与 `gate` 有限且 `gate <= threshold` 时选择 `reuse`，否则 `refresh`。
上述常数均为固定校准量：`0.66943295 = 0.3^(1/3)` 使默认 `threshold=0.3, power=3.0` 时
reuse 条件等价于 `score <= 1`；三个分项分别约束：

1. 速度谱曲率（`C_k` 上限 0.205）——早期或速度突变时强制逐步刷新；
2. 归一化谱漂移（`r_k·e^{-0.03k}` 上限 1.6）——限制复用区间长度，指数衰减体现后期扰动
   对最终结果影响递减，允许后期更长复用；
3. 单步谱变化（`S_k` 上限 0.17）——保护后期大 `dt` 区间，防止单步跨度过大。

刷新时在 `after_step` 中更新 `P_ref ← P_k`；若 `P_k` 无效则 `P_ref` 置空，下一步必刷新。
并行同步：本地决策后对 `sp_group/cfg_group/tp_group`（`world_size>1`）标量 allreduce
（任一 rank 需要刷新则取最大值 flag=1），所有 rank 统一 `refresh`，被其他 rank 拉回时
`reason=rank_sync`。

### 4.3 速度估计 SGVE（after_step，reuse 分支）

- 采用**零阶保持**：`v_est = v_b`（最近一次有效完整前向的真实预测速度），视频与音频
  分别取 `history_.back().v_video / v_audio`。诊断表明 H3 的速度场随 timestep 高频抖动，
  ZOH 的因果预测误差小于线性/二次/三次外推和阻尼外推，且无外推放大风险。
- 前置条件（`before_step` 中预检，不满足则回退完整前向 `history_not_ready`）：
  刷新历史 ≥ 3 条；最近两条刷新点的视频与音频时间差均 `>1e-8`；`t_k >= t_b`；
  最近两条速度及速度谱探针全部有限。
- 估计得到的 `v_est` 仅作为当前步模型速度输入 scheduler，不写入 `history_`。

### 4.4 误差校正 RAIC（after_step + apply_correction）

MiniMax-H3 scheduler 的更新等价于 Euler 积分：
`x_{k+1} = x_k + (t_{k+1} - t_k) v_k`（`t = 1 - σ` 从 0 增到 1）。

- 复用步（音视频分别使用各自 `dt_k`）：
  `reuse_dt += dt_k`，`reuse_integral += dt_k · v_est_k`；
  区间首步记录 `reuse_start_velocity = v_est`。
- 下一次刷新步（`reuse_steps > 0`）计算梯形积分残差校正：
  `corr = 0.5 · ( 0.5 · (v_true(end) + v_start) · reuse_dt - reuse_integral )`；
  音视频分别计算；若 `corr` 非有限则丢弃并置 `error_`，不传播；
- `scheduler_step` 用刷新步真实速度推进后，`apply_correction` 将 `corr` 加到生成 suffix 行
  （condition 行不改），随后清空 `pending_correction` 与区间累计；
- 连续刷新（`reuse_steps == 0`）不产生校正，避免重复校正；`reset()` 清空所有 pending。

### 4.5 scheduler_step 与 verify_step

- `scheduler_step` 调用原生 `MiniMaxH3Scheduler::step`（音视频各一次），仅推进生成 suffix 行；
  `reuse` 分支同样推进采样，禁止跳过区间。
- `verify_step` 比较 `scheduler.step_index()` 与 `step+1`（音视频都检查），不一致记录 ERROR 并返回 false。

## 5. 接口定义

| 接口 | 输入 | 行为 | 返回 |
|---|---|---|---|
| `initialize` | request_id、配置、`t_video/t_audio`（长度 num_steps+1）、condition 行数、`target_spatial_grid`、并行组、tensor options | 建立请求状态与探针基矩阵；关闭时不分配缓存 | 请求上下文 |
| `before_step` | step、当前生成视频 suffix 行、`t_video_k/t_audio_k` | 探针→谱指标→频谱门控+历史就绪校验+跨 rank 分支同步；仅 refresh 时由调用方执行原生 DiT | `{refresh, reason, gate_score, spectral_change}` |
| `after_step` | step、refresh 标志、真实预测速度（refresh 时）、当前音/视频潜变量、当前时刻 | refresh：计算 RAIC 校正（存在复用区间时）、写入仅含真实速度的历史、更新参考谱、清空区间累计；reuse：SGVE 零阶保持并累计积分 | `{video_velocity, audio_velocity, correction_ready}` |
| `scheduler_step` | step、音/视频 rows、速度、timestep、condition 行数、原生 scheduler | 调用原生 scheduler 推进生成 suffix 行，保留 condition 行 | 更新后的 rows |
| `apply_correction` | step、音/视频 rows | 应用 pending correction 到生成 suffix 行并清空 | void |
| `verify_step` | step、音/视频 scheduler 步号 | 校验两路步号一致 | bool |
| `reset` | — | 输出请求汇总，清空缓存与临时张量（幂等，不影响其他请求） | void |

## 6. 异常与回退策略

| 条件 | 处理 |
|---|---|
| 缓存未就绪（首次步或参考谱为空） | refresh，`reason=cache_not_ready` |
| 探针无效（尺寸不匹配/非有限） | refresh，`reason=invalid_probe` |
| 历史不足（<3 条刷新） / Δt 异常 / 时间倒退 / 速度或速度谱非有限 | refresh，`reason=history_not_ready` |
| 门控值、谱变化、曲率指标非有限 | refresh，`reason=invalid_gate` |
| SGVE 估计在就绪预检通过后仍失败（不变量破坏，不可恢复） | fail-fast：`CHECK` 终止进程（不再回退为零速度继续服务） |
| RAIC 校正非有限 | 丢弃该校正并置 `error_`，不传播 |
| 任一 rank 缓存失效 / 请求刷新 | 全 rank 统一 refresh，`reason=rank_sync` |
| 请求完成/取消/异常 | RAII guard 调 `reset()` 释放缓存与临时张量 |

## 7. 并行、请求隔离与资源

- 每请求独立实例；`history_`、探针、积分与校正均不跨请求共享；连续请求结束后
  `reset()` 清空所有张量引用，下一次请求从零历史开始。
- 跨 rank 分支同步发生在 DiT 前向之前，保证 sp/cfg/tp 集合通信顺序完全一致；
  多 rank 下门控分数/时间网格由相同配置和请求输入决定，若个别 rank 失效则全体刷新。
- 门控只依赖运行时探针、时间网格与缓存，不读取提示词内容、样本编号或维度标签。
- 显存/缓存观测：`[DA-MEM]` 记录每 rank 分配器 allocated/reserved/active（当前与峰值）
  与 HBM 余量；`[DA] request` 记录 `cache_bytes_peak`；`reset()` 释放策略缓存。

## 8. 性能与精度口径

- 数据集：`vbench50_seed42.json` 50 条；`seed = 42 + id`；960×544、124 帧、24 FPS、50 sigma 点；
  关闭/开启使用相同文本特征（Qwen3-VL 第 50 层 hidden_states，BF16，`prompt_token_tags=1`）
  与初始噪声，在视频压缩前逐帧配对 RGB uint8。
- 指标：RGB 归一化 [0,1]、FP32 PSNR；LPIPS（AlexNet v0.1，输入 [-1,1]，全分辨率帧）；
  SSIM 11×11 高斯窗口 σ=1.5；先对每条视频 124 帧取均值，再对 50 条视频等权平均。
- 性能：预热后从进入联合去噪循环前计时到最后一个采样区间完成且设备同步结束；对同一请求
  取各 rank 耗时最大值，再按相同请求集合求和求比值，排除解码/编码/写文件/网络传输。
- 音频：时长应为 124/24 s、采样率 32000 Hz、双声道、有限值/无削波，并做逐样本
  波形相关/SNR/对数谱余弦相似度检查。

## 9. 50 条全量自验结果（2027-01-01）

同一套默认配置（`enabled=true, threshold=0.3, power=3.0`）在 `vbench50_seed42.json`
全部 50 条上完成关闭/开启配对生成与指标统计（详见
`task_submission/03_data_logs/自验结果与复核.md`）：

| 指标 | 要求 | 实测 |
|---|---:|---:|
| PSNR（逐视频均值再等权平均） | > 25.4 dB | **30.4247 dB** |
| LPIPS（AlexNet v0.1） | < 0.12 | **0.05665** |
| SSIM（11×11 高斯，σ=1.5） | > 0.84 | **0.92837** |
| 联合去噪加速比 | > 2.1× | **2.15278×** |
| 音频（时长/采样率/完整性） | 另行检查 | 全部 5.166656 s / 32 kHz / 双声道 / 有限值 |

- 去噪总耗时（各请求 8 rank 最大值求和）：基线 4,507,856.7 ms，加速 2,093,972.8 ms。
- 加速路径：50 条中 44 条 refresh=23/reuse=27、5 条 24/26、1 条 25/25；
  总完整 DiT 前向 1157 次（基线 2500 次），复用 1343 步，error=0；
  8 rank 分支序列完全一致；复用区间结束后 RAIC 校正共 298 次。
- 显存（全 rank 峰值）：forward_end alloc_peak 23.38 GB（基线与加速一致），
  reserved_peak 24.22 GB；策略 `cache_bytes_peak` 恒为 73,057,024 B（约 69.7 MiB），
  请求结束后无活跃显存累积。
- 阶段耗时（50 条合计）：forward 2,077,068.8 ms、gate 4,298.4 ms、
  step 2,093,122.5 ms。
