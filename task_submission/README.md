# MiniMax-H3 FL2VA Diffusion Acceleration (`task_submission/`)

针对昇腾社区任务 **Diffusion Acceleration 算法开发**（xLLM `v0.12.0` / `MiniMax-H3 FL2VA` / Ascend 910C 8 die）。

## 交付仓库与 PR

- **基线版本**：`xLLM-AI/xllm` tag `v0.12.0`（commit `a5576fca9227af24f145190bf9e5adc8568b2814`）
- **开发分支**：`feat/diffusion-accel-minimax-h3`（单一压缩提交，`Signed-off-by`）
- **验收私有仓库（GitCode）**：`https://gitcode.com/adrian07110/xllm-diffusion-accel-acceptance`（已邀 `2301_79484615` 为开发者）
- **上游代码 PR（GitHub）**：`https://github.com/xLLM-AI/xllm/pull/3260`（目标分支 `release/v0.12.0`，零冲突 `MERGEABLE`）
- **社区任务 / 设计 PR（GitCode）**：`https://gitcode.com/Ascend/EcoDevHub/pull/543`、`https://gitcode.com/cann/cann-ops-competitions/pull/4888`

## 目录说明

- `docs/design.md`：算法设计文档（含 35 组 910C 实机消融、机理分析、兼容说明与 VBench-50 正式全量验收表）
- `docs/figures/fig1_accuracy_distributions.png`、`fig2_performance_breakdown.png`、`fig3_memory_lifecycle.png`、`fig4_ablation_pareto.png`、`fig5_visual_audio_id_0114.png`：全量真实实测报告图
- `configs/default_h3_accel.json`：最终锁定单一全局配置 `v5_w12_t195_t1_b0` 与验收阈值
- `python/diffusion_accel_ref.py`：与 C++ `DiffusionAccelPolicy` 逐公式等价的 Python/NumPy 参考实现
- `eval/metrics.py`：官方口径指标脚本（PSNR FP32、SSIM 11×11 σ=1.5、LPIPS AlexNet v0.1、音频完整性/SNR/SI-SDR/LSD、paired bootstrap CI）
- `eval/evaluate_vbench50.py`：VBench-50 完整配对验收脚本（严格按未舍入均值判定）
- `eval/launch_h3_vbench50_eval.py`：8-die 原生 C++ 评测启动与汇总器
- `eval/run_vbench50_template.py`：同机同会话成对评测清单生成器
- `eval/generate_report_figures.py`：自动渲染精度/性能/显存/消融/音视频对比 PNG 报告图
- `eval/package_submission.py`：一键收集源码补丁、`inputs/` & `golden/` 真实二进制与图表并按 5 红线校验打 ZIP
- `eval/ablation_history_910c.json`：910C 8-die 35 组真实消融记录
- `eval/timing_memory_summary.json`、`eval/vbench50_final_report.json`：VBench-50 同机同会话全量原始汇总（**`2.3266× / 25.6902 dB / 0.8671 / 0.1021 / 50-50 audio OK / reset=0 B`**）
- `eval/logs/gtest_7_of_7_910c.log`：Ascend 910C 实机 C++ GTest `7/7`（零缓存、条件行/RAIC、跨 rank 回退、NaN 回退、早/尾步、Clean `x0`、音频门控）与 16 个评测 flag 核验日志
- `tests/test_diffusion_accel.py`、`tests/test_metrics.py`：离线单元测试（19/19 通过）
- `scripts/check_submission_package.py`：5 条官方防驳回红线自检脚本

## 源码改动位置（xLLM 仓库）

- 新增策略模块：`xllm/core/framework/dit_cache/diffusion_accel_config.h`、`diffusion_accel_policy.{h,cpp}`
- CMake 注册：`xllm/core/framework/dit_cache/CMakeLists.txt`、`tests/core/framework/CMakeLists.txt`、`tests/core/framework/dit_cache/{CMakeLists.txt,diffusion_accel_policy_test.cpp}`
- 8-die 无损评测 harness：`tests/models/dit/{CMakeLists.txt,minimax_h3_vbench50_eval.cpp,torch_npu_210_post7_compat.cpp}`（兼容 shim 默认 OFF）
- 只读访问器：`xllm/models/dit/schedulers/minimax_h3_scheduler.h`
- 配置开关：`xllm/core/common/global_flags.h`、`xllm/core/framework/config/dit_config.{h,cpp}`、`docs/src/content/docs/{en,zh}/cli_reference.md`
- 管线接入：`xllm/models/dit/pipelines/pipeline_minimax_h3.h`

## 启用与关闭开关

- **关闭（默认，零额外缓存分配）**：`--dit_h3_accel_enabled=false`
- **开启加速（最终锁定配置 `v5_w12_t195_t1_b0`）**：
  ```bash
  --dit_h3_task_type=fl2va \
  --dit_h3_accel_enabled=true \
  --dit_h3_accel_threshold=0.195 \
  --dit_h3_accel_power=3.0 \
  --dit_h3_accel_raic_gain=0.4 \
  --dit_h3_accel_raic_gain_audio=0.4 \
  --dit_h3_accel_max_consecutive_reuse=0 \
  --dit_h3_accel_warmup_full_steps=12 \
  --dit_h3_accel_tail_full_steps=1 \
  --dit_h3_accel_sgve_beta_video=0.0 \
  --dit_h3_accel_sgve_beta_audio=0.0 \
  --dit_h3_accel_use_denoised_x0_extrap=false \
  --dit_h3_accel_audio_gate_weight=0.0 \
  --dit_h3_accel_force_last_step_refresh=true \
  --dit_h3_accel_use_3d_fft=true \
  --dit_h3_accel_log_steps=true
  ```

## 文本特征（`prompt_embeds`）生成方式与输入规格

- 原始提示词集：`vbench50_seed42.json`（SHA-256 `c37c88539c665cfcd12737cf072121f7d84f4bb9af5ea1e2d697573b45b2b499`，50 条冻结提示词，随机种子固定为 `42 + id`）。
- 文本特征提取：使用 `MiniMax-H3-FL2VA/text_encoder`，取 `selected_lm_layer = 50`、`unnormalized = true`、`task_presentation = t2va_verbatim_add_special_tokens_false`，保存为 `bfloat16` 原始二进制 `id_XXXX.bf16.bin`（形状 `[1, seq_len, 5120]`），并记录逐文件 `sha256`、`l2_norm`、`std`、`is_finite` 到 `manifest.json`（交付包内 `inputs/manifest_subset.json` 含 3 条代表样本的真实二进制）。
- 输出规格：视频 `[124, 544, 960, 3]` RGB `uint8`（`24 FPS`）；音频 `[2, 165333]` `float32`（`32,000 Hz`，`165,333` 采样点，时长 `5.1667s`）。

## 安装与构建步骤（xLLM `v0.12.0` + Ascend 910C）

1. 在完整的 `xLLM-AI/xllm@v0.12.0`（含 submodules）工作树中，应用 `src_patch/*`（或直接检出 `feat/diffusion-accel-minimax-h3`）。
2. 若环境含 `fla_npu_opp_env.pth`，构建与运行前设置 `export FLA_NPU_DISABLE_PTH=1`；若目标 `torch_npu` 为 `2.10.0.post7`，在 CMake 配置时追加 `-DXLLM_ENABLE_TORCH_NPU_210_POST7_COMPAT=ON`（默认 `OFF`）。
3. 构建单测与 8-die 评测器（示例）：
   ```bash
   source /usr/local/Ascend/cann/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
   cmake --build <build_dir> --target diffusion_accel_policy_test minimax_h3_vbench50_eval -j8
   ```
4. 完整构建兼容细节（`vcpkg brpc/libthrift`、`atb_customize`、`NPUGraphsUtils.h`）见 `docs/design.md` 第 6.1 节。

## 离线与实机自验

```bash
# Python 参考实现与打包红线单测（19/19 通过）
pytest -v task_submission/tests
python task_submission/scripts/check_submission_package.py --check-sensitive task_submission

# Ascend 910C C++ GTest（7/7 通过，原始日志见 eval/logs/gtest_7_of_7_910c.log）
ASCEND_RT_VISIBLE_DEVICES=0 <build_dir>/diffusion_accel_policy_test
```

## 实机 910C 全量验收与打包复现

1. 运行 `eval/launch_h3_vbench50_eval.py --mode both_sequential --warmup-count 2 --dump-raw`（配合 `configs/default_h3_accel.json` 锁定配置）完成全量 VBench-50 同机同会话评测。
2. 运行 `eval/evaluate_vbench50.py`、`eval/generate_report_figures.py` 与 `eval/package_submission.py`，校验全部未舍入阈值及全部防驳回红线后交付。
