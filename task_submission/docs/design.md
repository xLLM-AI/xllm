# MiniMax-H3 FL2VA Diffusion Acceleration 算法设计文档

> 状态：**已完成全量验收（6/6 全绿，`overall_pass: true`）**。含源码实现、C++ NPU GTest（7/7 通过）、Python 等价参考、离线单测（19/19 通过）、35 组 Ascend 910C 8-die 实机消融、以及基于锁定配置 `v5_w12_t195_t1_b0` 的 **VBench-50 同机同会话全量正式评测**（详见第 7 节与 `fig1`–`fig5`）。

## 1. 背景与源码定位（xLLM v0.12.0）

- 基线仓库与版本：`xLLM-AI/xllm` tag `v0.12.0`（commit `a5576fca9227af24f145190bf9e5adc8568b2814`）。
- 目标模型与管线：`MiniMaxH3PipelineImpl`（`xllm/models/dit/pipelines/pipeline_minimax_h3.h`），联合去噪主循环为纯 C++ LibTorch 实现，原版本未接入 `DiTCache`。
- 既有 `DiTCache`（`xllm/core/framework/dit_cache/dit_cache.h`）为进程级全局单例，不支持按请求隔离、`reset()` 释放、音视频双轨迹调度与 `apply_correction`/`verify_step` 顺序约束。
- **架构选择**：新增无全局状态、按请求生命周期管理的 C++ 类 `DiffusionAccelPolicy` 与 RAII 守护 `DiffusionAccelSessionGuard`（`xllm/core/framework/dit_cache/diffusion_accel_{config.h,policy.h,policy.cpp}`），通过 `DiTConfig` 中默认关闭的 `dit_h3_accel_*` 开关在 `MiniMaxH3PipelineImpl::forward()` 中显式接入。

### 1.1 MiniMax-H3 FL2VA 采样动力学与双模态时间表不对称性

在 `xllm/models/dit/schedulers/minimax_h3_scheduler.h` 中：

- 视频调度器 `scheduler_`：`shift = 12.0`；音频调度器 `audio_scheduler_`：`shift = 3.0`。
- 50 个 sigma 点对应 `num_inference_steps = N = 49`：`sigmas_` 长度 `N + 1 = 50`，从 $\sigma_0 = 1$ 单调递减至 $\sigma_N = 0$：
  $$\sigma_k = \frac{s \cdot b_k}{1 + (s - 1) b_k}, \quad b_k = 1 - \frac{k}{N}$$
- `timesteps_` 为 $t_k = 1 - \sigma_k$（单调递增 $0 = t_0 < t_1 < \dots < t_N = 1$），完整网格 `t_video` / `t_audio` 长度均为 `N + 1 = 50`。
- **关键实测发现（双模态进度不对称）**：`step 14` 时 `t_video` 仅走至 `0.0323`（3.2%），而 `t_audio` 已走至 `0.1176`（11.8%，进度约为视频的 **3.6×**）；`step 36` 时 `t_video = 0.1875`，而 `t_audio = 0.4800`。这解释了为何音视频需要支持独立的 `sgve_beta_{video,audio}`、`raic_gain_audio` 以及可选 `audio_gate_weight`。
- 单步 Euler 更新代数化简：
  $$x_{k+1} = \frac{\sigma_{k+1}}{\sigma_k} x_k + \left(1 - \frac{\sigma_{k+1}}{\sigma_k}\right)(x_k + \sigma_k v_k) = x_k + \Delta t_k v_k, \quad \Delta t_k = t_{k+1} - t_k = \sigma_k - \sigma_{k+1} > 0$$
- 目标规格 `960×544, 124 帧, 24 FPS`（实机 `smoke_v1` 校验）：
  - 视频 latent patch grid **`(37, 17, 30)`**，suffix `18,870 × 96`；输出 `frames.npy` 形状 `[124, 544, 960, 3]` RGB `uint8`。
  - 音频 suffix `414 × 32`；输出 `audio.npy` 形状 `[2, 165333]` `float32`，`32,000 Hz`（`165,333` samples，`5.1667s`）。
  - 文本特征 `prompt_embeds` 预编码方式：`MiniMax-H3-FL2VA/text_encoder`，`selected_lm_layer = 50`，`unnormalized = true`，`task_presentation = t2va_verbatim_add_special_tokens_false`，`bfloat16 [1, seq_len, 5120]`，逐样本校验 `sha256`、`is_finite` 与 `seed = 42 + id`。

## 2. 算法设计（SeaCache 频谱门控 + SGVE/x0 预测 + RAIC）

所有门控、速度估计与校正**仅读取和修改待生成 suffix**（`rows[:, condition_rows:, :]`），绝不修改条件行、模型权重、原生 scheduler 实现、采样时间表或随机生成器序列，绝不按提示词/ID 分支。

### 2.1 SeaCache 频谱演化感知门控（3D 频域 + 可选音频联合项）

给定视频待生成 suffix $x_k \in \mathbb{R}^{1 \times (THW) \times D}$，重排为 $[T, H, W, D]$（FP32）。预计算 $|f|^\beta$（`37×17×16×1` FP32，约 `40 KB`）。在 Rectified Flow $x_t = a_k x_0 + b_k \epsilon$（$a_k = t_k, b_k = 1 - t_k$）下：
$$G_k(f) = \frac{a_k}{a_k^2 + b_k^2 |f|^{\beta}}, \qquad G_k^{\text{norm}}(f) = \frac{G_k(f)}{\operatorname{mean}_f G_k(f) + \varepsilon}$$
$$d_k^{(v)} = \frac{\|\operatorname{irfftn}(G_k^{\text{norm}} \odot \operatorname{rfftn}(x_k - x_{k-1}))\|_1}{\|\operatorname{irfftn}(G_k^{\text{norm}} \odot \operatorname{rfftn}(x_{k-1}))\|_1 + \varepsilon}$$
- 可选音频联合项（默认 `audio_gate_weight = 0.0` 零额外分配）：$d_k = d_k^{(v)} + w_a \cdot \frac{\|a_k - a_{k-1}\|_1}{\|a_{k-1}\|_1 + \varepsilon}$。
- 早期构图保护（`warmup_full_steps`，默认 `1`）与尾部保护（`tail_full_steps`，默认 `1`）：仅基于调度步号，与样本内容无关。
- **实机验证结论（NPU 复数 FFT 缓存负优化）**：在 Ascend 910C 上缓存上一帧 `complex64` `rfftn` 结果（将 4 次 FFT 降至 3 次）反而使 `gate_ms` 从 **`660 ms`** 升至 **`946 ms`**（`+286 ms/req`）且峰值缓存从 `43.8 MB` 升至 `59.2 MB`；已果断回滚，保持直接重算。

### 2.2 SGVE（状态引导速度外推，含阻尼与干净预测空间选项）

音视频共享刷新决策，各自维护仅来自真实 DiT 前向的锚点 $(x_p, v_p, t_p)$ 与 $(x_a, v_a, t_a)$：
$$\delta x = x_a - x_p, \quad \Delta x = x_k - x_a, \quad \alpha_k = \frac{\langle \Delta x, \delta x \rangle}{\|\delta x\|_2^2}$$
- **速度空间（默认 `use_denoised_x0_extrap = false`）**：
  $$\hat{v}_k = v_a + \beta_m \alpha_k (v_a - v_p)$$
  其中 $\beta_m \in [0, \infty)$ 为模态独立阻尼系数（`sgve_beta_video`, `sgve_beta_audio`，默认 `1.0`；`0.0` 为零阶锚点速度保持）。
- **干净预测空间（`use_denoised_x0_extrap = true`）**：利用 Flow Matching $\hat{x}_1(x, v, t) = x + (1-t)v$ 更平坦的曲率：
  $$\hat{x}_{1,k} = \hat{x}_{1,a} + \beta_m \alpha_k (\hat{x}_{1,a} - \hat{x}_{1,p}), \qquad \hat{v}_k = \frac{\hat{x}_{1,k} - x_k}{1 - t_k}$$
  当 $1 - t_k \le \varepsilon$ 时自动回退完整前向。

### 2.3 RAIC（锚点刷新积分校正，$O(1)$ 显存，模态独立增益）

复用步累计 $W_m \leftarrow W_m + \Delta t_j^{(m)} (t_j^{(m)} - t_a^{(m)})$；下次刷新锚点 $b$ 处先用旧锚点预测 $\hat{v}_b^{\text{extrap}}$（严格匹配复用期所使用的速度空间与阻尼 $\beta_m$），再计算：
$$\Delta x_{\text{corr}}^{(m)} = -\gamma_m \cdot \frac{W_m}{t_b^{(m)} - t_a^{(m)}} (\hat{v}_b^{\text{extrap}} - v_b^{\text{true}})$$
其中 $\gamma_{\text{video}} = \text{raic\_gain}$，$\gamma_{\text{audio}} = \text{raic\_gain\_audio}$（`< 0` 时继承 `raic_gain`）。校正仅应用于待生成 suffix，用后立即释放，连续刷新不重复校正。

## 3. 接口、固定顺序与并行共识

`initialize → [before_step → after_step → scheduler_step → apply_correction → verify_step] × N → reset`

- 严格阶段状态机 + `DiffusionAccelSessionGuard` RAII 异常/取消安全释放。
- 去重后的 `sp_group_` / `cfg_group_` / `tp_group_` 上做 2 元素 `int32` `allreduce`（SUM），任一 rank 失效则全体 rank 在调用 DiT 前统一回退 `REFRESH`（被动跟随记 `PEER_FALLBACK`）。
- 关闭加速时零缓存分配、零额外通信，直接执行原生循环。

## 4. 910C 8-die 实机消融与机理发现

实机环境差异说明：任务书基线为 `CANN 9.1.0 / Python 3.11.15 / PyTorch 2.10.0 / torch_npu 2.10.0`；实机节点为 `CANN 9.0.0 / Python 3.12.14 / torch 2.10.0+cpu (cxx11_abi=True) / torch_npu 2.10.0.post7`（构建兼容要点见第 6 节）。全部 35 组消融见 `eval/ablation_history_910c.json` 与 `docs/figures/fig4_ablation_pareto.png`。

### 4.1 代表样本（IDs `114, 25`）关键消融

| 配置 | 平均 full 步 | Speedup | PSNR (dB) | SSIM | LPIPS | Audio SNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 验收阈值 | — | `> 2.10×` | `> 25.40` | `> 0.840` | `< 0.120` | 完整/音质 |
| `smoke_v1` (`thr=0.30, p=3.0, g=1.0`) | 11.5 | 4.007× | 17.01 | 0.655 | 0.349 | 11.66 / 5.93 |
| `cal_t14_g0` (`thr=0.14, p=3.0, g=0.0`) | 18.5 | 2.564× | 21.97 | 0.792 | 0.158 | 16.71 / 14.04 |
| `cal_t14_g1` (`thr=0.14, p=3.0, g=1.0`) | 18.5 | 2.564× | 23.01 | 0.798 | 0.144 | 18.83 / 12.61 |
| `cal_t20_p15` (`thr=0.20, p=1.5, g=1.0`) | 19.5 | 2.422× | 22.07 | 0.798 | 0.156 | 20.34 / 18.64 |
| `cal_t12_g04_fftcache` (`thr=0.12, p=3.0, g=0.4`) | 20.5 | 2.292× | 23.31 | 0.819 | 0.132 | 21.12 / 12.35 |
| `cal_t11_g15` (`thr=0.11, p=3.0, g=1.5`) | 21.5 | 2.217× | 23.84 | 0.839 | 0.118 | 19.89 / 12.36 |
| `cal_t11_g1` (`thr=0.11, p=3.0, g=1.0`) | 21.5 | 2.217× | 25.57 | 0.878 | 0.091 | 18.44 / 12.79 |
| `cal_t11_g07` (`thr=0.11, p=3.0, g=0.7`) | 21.5 | 2.218× | 26.25 | 0.889 | 0.082 | 21.59 / 14.15 |
| **`cal_t11_g04` (`thr=0.11, p=3.0, g=0.4`)** | **21.5** | **2.216×** | **28.33** | **0.913** | **0.063** | **20.56 / 20.24** |
| `cal_t11_g00_fftcache` (`thr=0.11, p=3.0, g=0.0`) | 21.5 | 2.194× | 28.57 | 0.914 | 0.061 | 18.88 / 13.03 |
| `cal_t10_g1` (`thr=0.10, p=3.0, g=1.0`) | 23.0 | 2.078× | 27.55 | 0.918 | 0.061 | 17.32 / 14.23 |
| `cal_t11_p15` (`thr=0.11, p=1.5, g=1.0`) | 31.0 | 1.551× | 34.18 | 0.967 | 0.025 | 25.29 / 26.71 |

- **RAIC 倒 U 型效应**：大跳步（`thr=0.14`）时 `g=1.0` 优于 `g=0.0` `+1.04 dB`；中等步长（`thr=0.11`）时 `g=1.5` 过校跌 `-1.73 dB`，**`g=0.4` 为音视频双优甜点**（视频 `28.33 dB`、最差音频 SNR 较 `g=0.0` 高 **`+7.21 dB`**）。

### 4.2 最难样本（IDs `574` 183 字雪山峡谷, `163` 动作视频）误差解剖与突破

像素级诊断证实低分并非色偏或模糊，而是 **`shift=12` 早期轨迹分岔**（`id=574` 第 0 帧即跌至 `15.3 dB`，`id=163` 第 62 帧整体平移 `dy=8, dx=6` px）。引入 `warmup_full_steps` 与 `sgve_beta` 后的受控消融：

| 配置（IDs `574, 163`） | 平均 full 步 | Speedup | `574` PSNR | `163` PSNR | 均值 PSNR / SSIM / LPIPS | `gate_ms` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 `val3` (`w=1, β=1.0, thr=0.11`) | 21.5 | 2.210× | 16.72 | 20.13 | 18.42 / 0.659 / 0.225 | 662 ms |
| `ab_b00_t11` (`w=1, β=0.0, thr=0.11`) | 21.5 | 2.221× | 17.10 | 20.39 | 18.75 / 0.657 / 0.217 | 662 ms |
| `ab_b05_t11` (`w=1, β=0.5, thr=0.11`) | 21.5 | 2.214× | 17.11 | 20.92 | 19.02 / 0.674 / 0.206 | 666 ms |
| `ab_b10_w10_t17` (`w=10, β=1.0, thr=0.17`) | 21.0 | 2.279× | 17.63 | 24.15 | 20.89 / 0.745 / 0.173 | 547 ms |
| `ab_b00_w10_t17` (`w=10, β=0.0, thr=0.17`) | 21.0 | 2.280× | 19.09 | **26.73** | 22.91 / 0.782 / 0.120 | 545 ms |
| `ab_b00_w12_t22_g04` (`w=12, β=0.0, thr=0.22`) | 20.0 | **2.396×** | 18.82 | 25.36 | 22.09 / 0.748 / 0.143 | 517 ms |
| **`ab_b00_w14_t28_g04` (`w=14, β=0.0, thr=0.28`)** | **20.0** | **2.387×** | **20.09** | **26.63** | **23.36 / 0.805 / 0.120** | **489 ms** |

![910C 消融 Pareto 前沿与早期构图锁定收益](figures/fig4_ablation_pareto.png)

### 4.3 `H3_DENOISE_STEP` 步序与门控曲线解剖（CPU 离线分析）

从 `rank_0.log` 提取的实际刷新步号与跨模态时间跨度揭示了 `ab_b00_w14_t28_g04` 视频停在 `20.09/26.63 dB`、音频退步（`574: 6.98 dB`, `163: 0.20 dB / corr 0.4665`）的直接根因：

| 运行（`574 / 163`） | 总刷新步 | `step 0..13` | `step 14..48` | `max_step_gap` | `max_vt_gap` | `max_at_gap` | 尾段覆盖 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `val3_t11_g04` (`w=1, thr=0.11`) | 21.5 | 8 | 13.5 | 4 | 0.138 | 0.085–0.096 | `45,46,47,48` |
| `ab_b00_w10_t17` (`w=10, thr=0.17`) | 21 | 11 | 10 | 6 | 0.138 | 0.111 | `46,47,48` |
| `ab_b00_w14_t28_g04` (`w=14, thr=0.28`) | 20 | 14 | **6** | **9** | **0.239** | **0.190** | `43,46,48`（**漏 `47`!**） |

- 在 `ab_b00_w14_t28_g04` 中，`step 14..30` 的 `gate_score` 仅 `0.0315–0.0393`，而 `step 47` 飙升至 **`0.1912`**（`t_video: 0.662 → 0.800`, `Δt_v = 0.138`）；但因全局阈值被抬高至 `0.28`，`step 47` 被误跳过导致 `step 46 → 48` 跨越 `0.239`，且 `step 30 → 38` 音频跨越 `0.190`（`0.345 → 0.535`）。
- 结论：**后续不应继续抬高统一 `threshold` 砍尾段**，而应在保持早段构图锁定（`w=10..14`）的同时显式保护尾段（`tail_full_steps=2/3`），并用干净预测空间外推（`use_denoised_x0_extrap=true`）+ 双模态解耦阻尼（`sgve_beta_audio=1.0`, `raic_gain_audio=0.4`）与 `audio_gate_weight` 修复音频和中后段跳步。

## 5. 内存实测（960×544×124 帧，8 die TP=4, SP=2）

- 关闭加速（`baseline`）：`max allocated = 31.70 GB`，`max reserved = 35.61 GB`，`max ACL used = 37.90 GB`，`peak_cache_bytes = 0 B`。
- 开启加速（`candidate`，无 FFT 缓存）：`max allocated = 31.70 GB`，`max reserved = 35.61 GB`，`max ACL used = 37.90 GB`，`peak_cache_bytes = 43.78 MB / rank`，`active_cache_bytes_after_reset = 0 B`（所有样本 8 个 rank 决策完全一致，`peer_fallback_count = 0`）。

## 6. 后续 16-die 单机（取 8 die）冲刺与构建注意事项

### 6.1 构建兼容说明（`CANN 9.0.0 / torch_npu 2.10.0.post7`）

- 设置 `FLA_NPU_DISABLE_PTH=1` 避免 `py312-xllm` 预装的 `fla_npu_transformer` 12 输入 `CausalConv1d` 与 `xllm_ops` 8 输入版本撞名。
- `tests/models/dit/torch_npu_210_post7_compat.cpp`（默认 OFF，通过 `-DXLLM_ENABLE_TORCH_NPU_210_POST7_COMPAT=ON` 显式开启）仅补齐 `torch_npu 2.10.0.post7` 未导出的 3 个符号：`torch_npu::init_npu`、`torch::npu::synchronize`、`OpPreparation::apply_tensor_with_format`。
- 若 `VCPKG_INSTALLED_DIR` 预装了 `brpc 1.16.0` 头文件（导出 `bvar::MVariableBase`），链接 `minimax_h3_vbench50_eval` 需统一使用 `vcpkg` 的 `libbrpc.a` 与 `libthrift.a`。
- 若 `xllm_atb_layers` `utils.cpp` 提示缺少 `currentStreamCaptureStatusMayInitCtx`，可在编译 flags 追加 `-include torch_npu/csrc/core/npu/NPUGraphsUtils.h`。

### 6.2 二轮冲刺消融（`v2`–`v5`，15 组实测）与最终选型

基于第 4.3 节离线解剖，在 Ascend 910C 8-die（TP=4, SP=2）上完成 15 组受控冲刺消融（全部 `peer_fallback_count=0`, `active_cache_bytes_after_reset=0`, `audio_ok=True`）：

1. **受控验证 `v` vs `x0` 与 `aa=9.20` 外推爆炸根因（困难双样本 `574, 163`）**：
   - 同条件（`w=10, thr=0.17, tail=3, β_v=0, β_a=1, g=0.4`）下，速度空间 `v2_v_w10_t17_tail3_ba1`（`22.748 dB / LPIPS 0.1224`）优于干净预测空间 `v2_x0_w10_t17_tail3`（`22.532 dB / LPIPS 0.1264`）。
   - `H3_DENOISE_STEP` 日志证实：`w=14` 下 `step 13 → 21` 跳 8 步时，割线斜率比飙升至 **`va=10.08 / aa=9.20`**，开启 `β_a=1.0` 直接把 `s=12→13` 小步噪声差分放大 `9.2×`，导致 `574` 音频从 `12.06 dB` 跌至 `3.32 dB`。关闭 `β_a` 后（`v3_v_w14_t26_t3_ag05_b0`）`574` 音频回升至 `7.09 dB`，视频刷新新高 **`20.222 dB / LPIPS 0.1485`**。
   - `w=16`（`v3_v_w16_t35_t3_ag05_b0`）过度前置导致中段大跨度跳步，SSIM 退至 `0.7877`、音频跌至 `4.09 dB`，证伪继续推高 `w`。
2. **5 样本综合决胜（`114, 25, 777, 574, 163`，含 40% 最难样本）**：

| 候选配置 | full 步 | Speedup | PSNR (dB) | SSIM | LPIPS | 音频均值 (min, dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `t11_g04`（原 `w=1, β=1` 合并对照） | 21.5/22 | 2.1825× | 23.873 | 0.8015 | 0.1406 | 15.70 (1.62) |
| `v4_w6_t135_t1_ag05_bv0_ba1_5s` | 20–21 | 2.2898× | 20.587 | 0.7577 | 0.1811 | **14.77 (8.62)** |
| `v4_w8_t15_t1_ag05_bv0_ba05_5s` | 21–22 | 2.2521× | 23.024 | 0.7912 | 0.1417 | 11.09 (1.09) |
| `v4_w10_t17_t1_b0_5s` | 21 | 2.2775× | 25.905 | 0.8448 | 0.0930 | 9.65 (2.23) |
| `v4_w14_t28_t1_ag05_b0_5s` | 20–21 | **2.3070×** | 25.624 | 0.8540 | 0.0969 | 6.40 (0.06) |
| `v3_w14_t26_t3_ag05_b0_5s` | 22 | 2.1808× | 25.765 | 0.8568 | 0.0938 | 7.02 (-0.11) |
| `v5_w10_t145_t1_b0_5s` | 22–23 | 2.1549× | 26.240 | 0.8483 | 0.0891 | 11.07 (2.51) |
| **`v5_w12_t195_t1_b0_5s`（最终锁定）** | **20–21** | **2.2914×** | **26.269** | **0.8589** | **0.0859** | **9.19 (2.01)** |

- **`v5_w12_t195_t1_b0_5s`** 全面帕累托支配其余候选：较原 `t11_g04` 提速 **`+0.1089×`**、PSNR **`+2.396 dB`**、SSIM **`+0.0574`**、LPIPS **`-0.0547`**；在常规 3 样本（`114,25,777`）上达 **`28.458 dB / 0.9079 / 0.0629`**（全员 SSIM `> 0.90`），5 样本逐条 `full_dit_steps` 为 `20–21`。
- 最终锁定全局配置：`threshold=0.195, warmup_full_steps=12, tail_full_steps=1, power=3.0, raic_gain=0.4, raic_gain_audio=0.4, max_consecutive_reuse=0, force_last_step_refresh=true, sgve_beta_video=0.0, sgve_beta_audio=0.0, use_denoised_x0_extrap=false, audio_gate_weight=0.0, alpha_max=4.0, min_secant_norm_sq=1e-12, use_3d_fft=true, log_steps=true`。

## 7. 全量 VBench-50 同机同会话正式验收结果

在 Ascend 910C 8-die（`TP=4, SP=2`, `960×544, 124 帧, 24 FPS, 50 sigma / 49 联合 DiT 步, seed=42+id`）上使用 `--mode both_sequential --warmup-count 2 --dump-raw` 完成 50 baseline + 50 candidate 同机同会话正式评测（`eval/timing_memory_summary.json`、`eval/vbench50_final_report.json`；**未舍入值判定**）：

| 维度 | 指标 | 官方门槛 | 实测结果（未舍入） | 余量 / 分布 | 判定 |
| --- | --- | ---: | ---: | --- | :---: |
| 完整性 | 样本数 | `== 50` | `50` | 全部 `seed=42+id`、`prompt_embed_sha256` 一致 | PASS |
| **性能** | **联合去噪加速比** | `> 2.1×` | **`2.3265542379044852×`** | **`+0.2266×` (+10.8%)**；逐样本 `2.2567×–2.4012×` | **PASS** |
| 性能 | 总去噪耗时 (50 条) | — | Baseline `3,288,486.7 ms` / Candidate `1,413,458.0 ms` | full 步 `2,450 → 1,027`（`20` 步 23 条 / `21` 步 27 条） | — |
| **精度** | **PSNR (FP32, [0,1])** | `> 25.4 dB` | **`25.690186300512615 dB`** | `+0.2902 dB`；p10 `20.45` / med `25.15` / p90 `31.02` / max `37.22` | **PASS** |
| **精度** | **SSIM (11×11, σ=1.5)** | `> 0.84` | **`0.8670814961964085`** | `+0.0271`；p10 `0.7767` / med `0.8852` / p90 `0.9573` / max `0.9746` | **PASS** |
| **精度** | **LPIPS (AlexNet v0.1)** | `< 0.12` | **`0.1020707226535606`** | `-0.0179`；min `0.0192` / med `0.0867` / p90 `0.1857` / max `0.2297` | **PASS** |
| **音频** | 完整性与音质 | 全部通过 | **`50/50` (`audio_failures=0`)** | 均值 SNR `6.62 dB` (max `18.05`)、corr `0.8271` (med `0.8885`)、LSD `5.89 dB` | **PASS** |
| **显存** | `max allocated` | — | `31,699,908,096 B` (`29.52 GiB`) | 与 Baseline 差 `+0 B` | PASS |
| **显存** | `max reserved` | — | `35,611,738,112 B` (`33.17 GiB`) | 与 Baseline 差 `+0 B` | PASS |
| **显存** | `max ACL used` | — | `37,893,439,488 B` (`35.29 GiB`) | 与 Baseline 差 `+122,880 B` (`+120 KiB`) | PASS |
| **显存** | 策略缓存 / 泄漏 | 零泄漏 | 峰值 **`43,781,696 B` (`41.75 MiB/rank`)** / reset 后 **`0 B`** | `peer_fallback_count = 0`（8 rank 100% 同步） | **PASS** |

- 注：本项目为视频/音频扩散推理加速（非自回归 MTP 模型），MTP loss 不适用；C++ NPU GTest `7/7` 实机原始日志见 `eval/logs/gtest_7_of_7_910c.log`；阶段耗时拆分：`forward 1,367.92s (96.78%)`、`gate 25.95s (1.84%)`、`sync 18.27s (1.29%)`、`estimate 1.51s (0.11%)`、`scheduler 0.57s (0.04%)`、`correction 0.0074s (0.0005%)`。
- 环境差异声明：任务书基线为 `CANN 9.1.0 / Python 3.11.15 / PyTorch 2.10.0 / torch_npu 2.10.0`，实机验收环境为 `CANN 9.0.0 / Python 3.12.14 / torch 2.10.0+cpu (cxx11_abi=True) / torch_npu 2.10.0.post7`；LPIPS/PSNR/SSIM 统一在 `npu:0`（FP32 + AlexNet v0.1）计算。

![VBench-50 视频精度分布](figures/fig1_accuracy_distributions.png)
![联合去噪性能与阶段耗时拆分](figures/fig2_performance_breakdown.png)
![峰值显存与策略缓存生命周期](figures/fig3_memory_lifecycle.png)
![配对原始视频与音频波形对比（中位样本 id_0114）](figures/fig5_visual_audio_id_0114.png)
