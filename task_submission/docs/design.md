# MiniMax-H3 FL2VA Diffusion Acceleration 算法设计（独立实现）

> 状态：**独立实现，未在 Ascend 910C / MiniMax-H3 FL2VA 权重上实测**。本文档只描述算法、接口与本地离线验证；不包含任何 910C 指标或他人数据。

## 1. 目标与约束

在 xLLM v0.12.0 的 `MiniMaxH3PipelineImpl` 音视频联合去噪循环中提供可独立启停的推理加速策略：

- 保持模型权重、原生 `MiniMaxH3Scheduler` 采样时间表、输出规格、外部调用接口不变；
- 通过 `DiTConfig` 开关选择加速路径或原生路径；关闭时走原生循环且不分配算法缓存张量；
- 策略按请求创建/释放，不引入全局可变状态；
- 音视频共享刷新决策，但各自按自己的 solver 时间网格与 `dt` 推进；
- 参与分布式联合推理的所有 rank 在调用 DiT 前同步刷新决策，任一 rank 缓存失效则全体回退完整前向；
- 门控、估计、校正只作用于生成 suffix（`rows[:, condition_rows:, :]`），不修改条件行。

## 2. 符号与采样时间网格

- 采样共 `N = num_steps` 次联合 DiT 调用，solver 时间网格 `t = 1 - σ`，长度 `N+1`：
  - 视频 `t_v[0..N]`（`shift=12.0`，H3 管线实际值）；
  - 音频 `t_a[0..N]`（`shift=3.0`，H3 管线实际值）。
- 第 `k` 步的生成 suffix 潜变量记为 `x_k`，`Δt_k = t[k+1] - t[k] > 0`。
- 原生 scheduler 在生成 suffix 上推进：`x_{k+1} = step(v_k, t_k, x_k)`；reuse 分支同样调用原生 scheduler，不跳过任何区间。
- 真实前向历史只保存完整 DiT 前向得到的 `(x_r, v_r, t_r)`；估计速度 `v̂` 与校正值只存在临时状态中，绝不写入真实历史。

## 3. 算法

### 3.1 频谱门控（Spectral Gate）

仅使用视频生成 suffix `x_k`（形状 `[1, T·H·W, D]` 重排为 `[T,H,W,D]`，FP32），`target_spatial_grid = (T,H,W)` 为视频 patch 网格（来自 `latent_frames, latent_height/patch_h, latent_width/patch_w`）。

1. 频率坐标：`f_t = fftfreq(T)`、`f_h = fftfreq(H)`、`f_w = rfftfreq(W)`，归一化使空间 Nyquist 频率映射到 1：`u = 2f`。
2. 径向频率：`ρ = sqrt(u_t² + u_h² + u_w²)`。
3. 低通权重（幂律）：`w_p(ρ) = 1 / (1 + ρ^p)`，并按均值归一化 `w = w_p / (mean(w_p) + ε)`，`p = dit_h3_da_power`（默认 3.0）。
4. 第 `k` 步频谱变化分数（与上一步 suffix `x_{k-1}` 比较）：
   `s_k = || IFFT(w ⊙ FFT(x_k - x_{k-1})) ||_1 / ( || IFFT(w ⊙ FFT(x_{k-1})) ||_1 + ε )`
   其中 FFT 为 `(T,H,W)` 三维 `rfftn/irfftn`。
5. 累积分数 `S_k = S_{k-1} + s_k`（刷新后清零）；当 `S_k >= threshold`（默认 0.3）时 `want_refresh = 1`。

强制刷新原因（优先于门控）：`invalid_options`、`warmup`（前 `warmup_steps` 步）、`tail`（最后 `tail_steps` 步，`0` 关闭）、`invalid_timestep`、`invalid_state`（suffix 非有限）、`cache_not_ready`（不足两个真实刷新锚点）。可选 `max_reuse` 限制连续复用步数。

门控失败/状态异常时强制完整前向，不继续复用。

### 3.2 速度估计（State-Guided Velocity Extrapolation, SGVE）

每个模态独立维护最近两个真实刷新锚点 `a = (x_a, v_a, t_a)`、`b = (x_b, v_b, t_b)`（`b` 为最近刷新）。在复用步 `k`（当前 `x_k, t_k`）：

1. `δx = x_b - x_a`，`Δx = x_k - x_b`；
2. 割线投影系数 `α = <Δx, δx> / ||δx||²`；
3. 有效性检查：`t_b - t_a > ε`、`t_k - t_b >= 0`、形状一致、`||δx||² > 1e-12`、`α` 有限且 `|α| <= 4 · max(1, |(t_k-t_b)/(t_b-t_a)|)`；任一不满足 → 回退完整前向（`invalid_timestep` / `invalid_state` / `invalid_estimate` / `cache_not_ready`）；
4. 速度外推：`v̂_k = v_b + β·α·(v_b - v_a)`，`β = dit_h3_da_velocity_gain`（默认 0.5）；
5. 将 `v̂_k` 转为潜变量 dtype/device 后再次检查有限性；失败 → 回退完整前向（`invalid_estimate`）。

`before_step` 在做出复用决定前先执行上述可行性检查（仅验证，不写真历史）；`after_step` 在复用分支重新计算并输出 `v̂_k` 给原生 scheduler。历史不足（少于两个真实刷新点）一律刷新。

### 3.3 误差校正（Refresh-Anchored Integral Correction, RAIC）

复用区间内累积加权时间系数（每个模态独立）：

`W ← W + Δt_j · (t_j - t_b)`（`j` 为复用步，`b` 为该段起点刷新锚点，`Δt_j = t_{j+1} - t_j`）。

当复用后首次刷新到 `t_s` 时（`reuse_in_segment > 0` 且 `t_s - t_b > ε`）：

1. 用**刷新前的旧锚点** `a,b` 与当前状态 `x_s` 计算 `α_s` 与 `v̂_s = v_b + β α_s (v_b - v_a)`；
2. 计算积分权重 `ω = W / (t_s - t_b)`；
3. 校正量：`Δx_corr = -γ · ω · (v̂_s - v_s^true)`，`γ = dit_h3_da_raic_gain`（默认 1.0），`v_s^true` 为当前刷新步完整 DiT 返回的真实速度；
4. 在**原生 scheduler 完成刷新步更新之后**，把 `Δx_corr` 加到生成 suffix，然后立即清空 `pending_delta`、`W`、`reuse_in_segment`；
5. 连续刷新时 `reuse_in_segment == 0`，跳过校正，避免重复校正；
6. 估计无效/校正量非有限时跳过本次校正并清空临时状态；无效状态不会写入真实历史。

### 3.4 残差反馈刷新预算（Error-Budget Guard，DeepSeek 思路迁移）

参考 DeepSeek 开源推理框架 DeepInfer/DSpark 的“投机 → 验证 → 按反馈调节验证节奏”思想：刷新步等价验证点，刷新点处外推速度与真实速度的相对残差

`r_m = ||v̂_s - v_s^true||_2 / (||v_s^true||_2 + ε)`（对发生复用区间的模态计算并取均值）

EMA 更新：`r̄ ← r`（首次）否则 `r̄ ← 0.5 r̄ + 0.5 r`。在复用决策前，若 `error_budget > 0`、连续复用步数 `c >= 1` 且 `r̄ · (c + 1) >= error_budget`，则强制刷新（原因 `error_budget`）。`error_budget` 默认 `0.0`（关闭），不改变默认行为。

### 3.5 并行一致性

`before_step` 在调用 DiT 前收集 `sp_group`、`cfg_group`、`tp_group`（去重、`world_size > 1`），依次对 `int32[2] = {local_force, local_want}` 做 allreduce（SUM），取 `>0` 得到全局 `any_force/any_want`：

- 任一 rank 需要强制刷新或请求刷新 → 所有 rank 执行完整前向；
- 本地原本想复用但被对端强制刷新 → 原因记为 `peer_refresh` 并计数；
- 所有 rank 调用 DiT 与后续集合通信的顺序一致。

### 3.6 数值稳定性与回退

| 情况 | 行为 | 原因 |
| --- | --- | --- |
| 选项/时间表/网格非法 | 每步完整前向 | `invalid_options` |
| `dt <= ε` 或非有限 | 完整前向 | `invalid_timestep` |
| suffix 非有限 | 完整前向；`after_step` 不提交锚点并清空两路缓存 | `invalid_state` |
| 真实锚点不足两个 | 完整前向 | `cache_not_ready` |
| 割线范数过小 / `α` 越界 / 估计非有限 | 完整前向 | `invalid_estimate` |
| 连续复用超过上限 | 完整前向 | `max_reuse` |
| 残差预算超限 | 完整前向 | `error_budget` |
| 对端 rank 要求刷新 | 完整前向 | `peer_refresh` |

## 4. 接口与固定执行顺序

```text
initialize
  for step in 0..N-1:
    before_step → after_step → scheduler_step → apply_correction → verify_step
reset（正常/取消/异常退出；幂等）
```

- `initialize`：请求 ID、选项、两路时间网格、音视频条件行数、视频 patch 网格、并行通信组；建立隔离状态。`enabled=false` 时不分配任何缓存张量。
- `before_step`：频谱门控 + 并行共识；仅 REFRESH 调用完整 DiT，返回分支/原因/真实速度；REUSE 留空由 `after_step` 估计。
- `after_step`：REUSE 输出两路 SGVE 速度并累积复用段权重；REFRESH 只把真实前向结果提交为锚点，并在复用后刷新时准备 RAIC 校正；同时更新残差 EMA。
- `scheduler_step`：仅在生成 suffix 上调用原生视频/音频 scheduler，并写回 rows；REUSE 也推进。
- `apply_correction`：把 pending 校正加到生成 suffix 并清空；返回两路是否应用。
- `verify_step`：校验两路 scheduler 步号与轨迹计数均等于 `step+1`，记录 step log；阶段回到 IDLE。
- `reset`：清空全部缓存张量与计数；重复调用安全。

阶段由 `Stage` 状态机强制（`IDLE → BEFORE_DONE → AFTER_DONE → SCHEDULER_DONE → CORRECTION_DONE → IDLE`），乱序立即 CHECK 失败。

## 5. 内存生命周期

- 缓存内容：视频门控参考 suffix、低通频率权重、两路真实锚点 `prev_x/prev_v/latest_x/latest_v`、pending 校正张量；全部 FP32。
- `active_cache_bytes()` 统计当前存活张量字节数；`peak_cache_bytes()` 记录峰值；`reset()` 后为 0。
- 关闭加速：`DiffusionAccelStrategy` 不进入加速分支，零缓存张量分配；策略对象不创建。
- 正常/取消/异常：策略为 `forward` 内局部对象，析构调用 `reset()`（RAII），显式 `reset()` 亦幂等。

## 6. 配置开关

- 关闭（默认，零算法缓存）：`--dit_h3_da_enabled=false`
- 示例开启（**默认值，非经过 910C 验证的验收配置**）：
  `--dit_h3_da_enabled=true --dit_h3_da_threshold=0.3 --dit_h3_da_power=3.0 --dit_h3_da_raic_gain=1.0 --dit_h3_da_velocity_gain=0.5 --dit_h3_da_error_budget=0.0 --dit_h3_da_warmup_steps=1 --dit_h3_da_tail_steps=1 --dit_h3_da_max_reuse_steps=0 --dit_h3_da_log_steps=true`

所有开关在 `DiTConfig::option_category()` 注册，并同步更新中英文 CLI 文档。

## 7. 本地离线验证

- `python/diffusion_accel_ref.py`：与 C++ 策略逐公式对应的 NumPy 参考实现；
- `tests/test_diffusion_accel_ref.py`：9 项本地单测（关闭路径零缓存且与原生一致、刷新-复用-单次校正、阶段顺序、并行对端刷新与请求隔离、非有限状态/非法选项回退、频谱门控高低频区分、最大复用上限、合成自检脚本、RAIC 误差与残差预算触发）；
- `eval/run_reference_selfcheck.py`：49 步合成参考自检，输出 `eval/selfcheck_report.json`（仅算法参考数据，不是模型或验收指标）；
- C++ 单测：`tests/core/framework/diffusion_accel/diffusion_accel_strategy_test.cpp`（需在带 LibTorch 的环境编译运行）。

**未验证项**：Ascend 910C 上的编译、C++ 单测、MiniMax-H3 FL2VA 50 条 VBench 精度/加速比/显存/音频指标。本地开发机无 NPU、无 LibTorch、无模型权重，不能声称达到任务书验收门槛。
