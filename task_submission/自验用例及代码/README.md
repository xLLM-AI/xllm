# 自验用例及代码说明

本目录提供可独立复核的自验脚本与模拟代码；核心单元测试位于仓库 `tests/models/dit/acceleration/diffusion_acceleration_test.cpp`，随 xLLM 正常测试构建。

## 1. 输入清单与生成配置

| 项目 | 值 |
| --- | --- |
| 提示词数据集 | `task_submission/测试附录/vbench50_seed42.json`（50 条，冻结版本，`source_sha256=12d720a3f5ec60d7640edadd2272876056da098632171fc30356be25674c4deb`） |
| 样本编号 | JSON 中 `samples[].id` |
| 随机种子 | `seed = 42 + id` |
| 文本特征生成方式 | 使用 xLLM 原生 MiniMax-H3 FL2VA 文本编码器与原生 prompt 处理流程，不修改 prompt；开关两组使用同一份文本特征 |
| 初始噪声 | 由同一条请求的 `seed` 经 xLLM 原生采样流程生成；开关两组种子与输入完全相同 |
| 分辨率 / 帧数 / 帧率 | 960×544 / 124 帧 / 24 FPS |
| 采样 sigma 点 | 50 个 sigma 点（原生 H3 调度器执行 49 次联合去噪区间） |
| 输出 | 124 帧 RGB uint8 + 配套音频 + 执行记录 |

## 2. 配置文件与开关

`xllm/core/framework/config/dit_config.h` 中新增以下配置（CLI flag / JSON 配置名一致）：

```json
{
  "dit_acceleration_enabled": true,
  "dit_acceleration_spectral_threshold": 0.3,
  "dit_acceleration_spectral_power": 3.0,
  "dit_acceleration_max_reuse_steps": 4,
  "dit_acceleration_step_log_path": "./accel_step_log.jsonl"
}
```

对应命令行参数：

```bash
--dit_acceleration_enabled=true \
--dit_acceleration_spectral_threshold=0.3 \
--dit_acceleration_spectral_power=3.0 \
--dit_acceleration_max_reuse_steps=4 \
--dit_acceleration_step_log_path=./accel_step_log.jsonl
```

- 关闭加速（对照基线）：`--dit_acceleration_enabled=false`（默认值，不分配任何算法缓存，走原生循环）。
- 开启加速（候选）：`--dit_acceleration_enabled=true`，其余参数开关两组必须使用同一套值。
- 回退方法：将 `dit_acceleration_enabled` 置为 `false` 即可完全回到原生路径；无需重编译或清理缓存。
- 目标环境：昇腾 910C（评测 8 die）、CANN 9.1.0、Python 3.11.15、PyTorch 2.10.0、torch_npu 2.10.0、xLLM v0.12.0 + 完整 MiniMax-H3 FL2VA 权重。

## 3. 启动命令

### 3.1 构建与单元测试

```bash
# 在 xLLM 源码根目录，按仓库官方方式编译（测试目标包含 diffusion_acceleration_test）
python setup.py install
# 或 CMake 构建后运行
ctest --test-dir build -R diffusion_acceleration_test --output-on-failure
```

本机（212 服务器，torch 2.10 CPU，g++ 10.3）上的独立编译与运行命令见 `自验数据与日志/unit_test_run.log` 对应记录：

```bash
g++ -std=c++17 -O2 -c -I. -I./xllm -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
  -I$GLOG_INCLUDE xllm/models/dit/acceleration/diffusion_acceleration.cpp
g++ -std=c++17 -O2 -c -I. -I./xllm -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
  -I$GLOG_INCLUDE -I$GTEST_INCLUDE tests/models/dit/acceleration/diffusion_acceleration_test.cpp
g++ diffusion_acceleration.o diffusion_acceleration_test.o libgtest.a libgtest_main.a \
  -L$TORCH/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$TORCH/lib -lpthread -ldl \
  -o diffusion_acceleration_test
./diffusion_acceleration_test
```

### 3.2 服务启动（对照 / 候选各一次）

```bash
# 对照基线：关闭加速
xllm serve --model=$MODEL_PATH --backend=dit --port=8010 \
  --nnodes=8 --master_node_addr=127.0.0.1:9748 \
  --dit_acceleration_enabled=false

# 候选：开启加速（其余部署参数与基线完全一致）
xllm serve --model=$MODEL_PATH --backend=dit --port=8011 \
  --nnodes=8 --master_node_addr=127.0.0.1:9748 \
  --dit_acceleration_enabled=true \
  --dit_acceleration_spectral_threshold=0.3 \
  --dit_acceleration_spectral_power=3.0 \
  --dit_acceleration_max_reuse_steps=4 \
  --dit_acceleration_step_log_path=./candidate_step_log.jsonl
```

部署参数（`tp_size/sp_size/cfg_size/vae_size` 等）与 H3 FL2VA 原生评测启动方式保持一致，两组必须相同。请求按 `vbench50_seed42.json` 逐条发送：每条 prompt 使用 `id`、`seed=42+id`、`width=960`、`height=544`、`frames=124`、`fps=24`、`50` 个 sigma 点，并按样本编号保存 124 帧 RGB uint8 与配套音频：

```text
reference/<id>/frames.npy   # [124, 544, 960, 3] uint8（或 frames/000.png ...）
candidate/<id>/frames.npy
reference/<id>/audio.wav    # 配套音频
candidate/<id>/audio.wav
```

### 3.3 计时

按任务书 §3.3：预热后从进入联合去噪循环前开始计时，直到最后一个采样区间完成并设备同步结束；每组记录各 rank 耗时并取最大值，再按相同请求集合分别求和；联合去噪加速比 = 基线总耗时 / 候选总耗时。计时包含门控、DiT 前向、缓存读写、速度估计、校正、通信和 scheduler，不含文本编码、音视频解码、文件写入和网络传输。加速策略的 `step_log` 同时给出每步分阶段耗时（`before_step/gate/sync/dit/after_step/scheduler/correction/verify`），用于核对耗时构成。

## 4. 配对统计与日志解析

```bash
# 逐样本 PSNR / LPIPS(AlexNet v0.1, [-1,1]) / SSIM(11x11 Gaussian, sigma=1.5) 与 50 条均值
python compute_metrics.py --reference reference --candidate candidate \
  --device npu --output metrics.json
# 默认验证阈值来自任务书：PSNR>25.4, LPIPS<0.12, SSIM>0.84（脚本同时输出逐样本与缺少样本清单）

# 汇总加速 step_log：刷新/复用次数、触发原因、校正次数、各阶段耗时、rank 分支一致性
python parse_step_log.py candidate_step_log.jsonl --output step_summary.json
```

## 5. 已执行的本地自验

| 自验项 | 执行环境 | 结果 | 日志 |
| --- | --- | --- | --- |
| C++ GTest 单元测试（30 用例 / 9 套件） | 212 服务器，torch 2.10.0 CPU，g++ 10.3（clang-format 20.1.6 格式化后重新编译） | 30/30 通过（64 ms） | `自验数据与日志/unit_test_run.log` |
| `pipeline_minimax_h3.h` 整 TU C++20 编译 | 212 服务器，g++-12.2.0 `-std=c++20 -O0 -c -DUSE_NPU`，torch 2.10.0/torch_npu 2.10.0/CANN 9.1.0/ATB 9.1.0 头文件 | 编译成功（exit=0，产物 17 MB，仅第三方头文件 8 条告警） | `自验数据与日志/pipeline_cpp20_compile.log`、`pipeline_cpp20_compile_summary.log` |
| 合成轨迹精度/复用模拟（`sim_proto*.py`，6 种速度场 × 4 种 max_reuse） | Python 3.11 + numpy | 相对误差表与名义加速比表 | `自验数据与日志/synthetic_accuracy_sim.log`、`synthetic_speedup_sim.log` |
| 配对指标脚本与 step_log 解析脚本 | 本地 Python 3.14 + torch 2.12.1 CPU，合成帧数据 | 通过（合成帧 PSNR/SSIM 与期望一致；step_log 汇总输出正确；LPIPS 需评测环境的 `lpips` 包权重） | `自验数据与日志/script_smoke.log` |

### 5.1 单元测试覆盖矩阵

| 测试套件 | 用例 | 覆盖需求 |
| --- | --- | --- |
| Config | `DefaultsAndValidation`、`RequestValidationRejectsBadInputs`、`DisabledRequestAcceptsEmptyTimes` | 默认值 0.3/3.0、非法配置/时间网格/网格/条件行拒绝、关闭加速不要求时间网格 |
| Behavior | `DisabledPathRunsNativeLoopOnly`、`TriggerSequenceWithMaxReuse`、`ZeroVelocityReusesWithZeroGate`、`SpectralChangeTriggersRefresh` | 关闭路径纯原生；触发优先级与最大复用；零速度门控为 0 可复用；频谱突变触发 refresh + RAIC |
| Estimator | `DampedSecantUsesPerDirectionTimes`、`SgveExactOnLinearVelocityWhenTauTwo`、`BeforeStepLeavesReuseVelocityEmptyAndAfterStepEstimates` | 音视频独立时间网格下 SGVE 公式与阻尼系数；reuse 时 `before_step` 不返回估计速度、`after_step` 计算并返回 SGVE |
| Raic | `CorrectsGeneratedRowsOnly`、`NoCorrectionWithoutPrecedingReuse`、`HalfPrecisionCorrectionOverflowIsSkipped`、`TrueHistoryStoresUncorrectedRefreshState` | RAIC 公式、只改生成 suffix、条件行不变、连续刷新不重复校正；FP16 校正和溢出时跳过不写出 Inf；真实历史只存校正前实际 DiT 状态 |
| Robustness | `InvalidVelocityIsSanitized`、`InvalidStateIsSanitizedAndRecovers`、`ZeroTimeDeltaFallsBackToRefresh`、`ExcessiveExtrapolationRatioFallsBackToRefresh`、`SgveDifferenceOverflowTriggersRefresh`、`HalfPrecisionEstimateOverflowFallsBack`、`OverflowingEstimateTriggersRefresh`、`ExtremeStateForcesRefreshFallback` | NaN/Inf 速度与状态清理、无效值不传播、dt=0、τ>8、估计溢出（含差值中间溢出与 FP16 转换溢出）、极端状态回退 |
| Gating | `ConditionRowsNeverAffectGateOrState` | 条件行不参与门控与状态更新 |
| Parallel | `AnyRefreshForcesGlobalFallback` | 任一 rank refresh 时全体回退，所有 rank 每步同步 |
| Lifecycle | `RequestsAreIsolatedAndResetReleases`、`StageOrderingRejectsOutOfOrderCalls`、`VerifyDetectsUnappliedCorrection`、`StepLogJsonAndFileOutput`、`RejectsMalformedLatentShapes` | 请求隔离、reset 释放与可重复、阶段顺序、pending 校正校验、日志字段与 JSONL、形状异常拒绝 |
| EndToEnd | `MatchesNativeWithinTolerance` | 16 步合成任务上复用比例 ≥70%、相对原生轨迹误差 <5%、结果有限 |

## 6. 评测环境待执行项（本地环境限制）

本地 212 服务器仅有 910B2 8 卡（允许使用 6/7 卡）、CANN 9.0.0、无 MiniMax-H3 FL2VA 权重，且无 910C/CANN 9.1.0 环境，因此以下任务书 §3.2/3.3/3.4 全量验收需在评测环境执行：

1. 在 910C（8 die）+ CANN 9.1.0 + 完整 H3 权重环境编译 xLLM 并运行 `diffusion_acceleration_test`；
2. 按 3.2 节分别关闭/开启加速生成 50 条 vbench 样本，保存 124 帧 RGB 与音频；
3. 用 `compute_metrics.py` 与计时脚本计算 PSNR / LPIPS / SSIM / 联合去噪加速比，并用 `parse_step_log.py` 汇总加速分支与阶段耗时；
4. 记录开关两种状态各 rank 峰值显存、缓存占用与请求结束后活跃张量占用，确认正常完成/取消/异常退出均释放缓存。
