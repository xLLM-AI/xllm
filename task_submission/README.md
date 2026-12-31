# MiniMax-H3 FL2VA Diffusion Acceleration（独立实现，未实机验收）

针对昇腾社区任务「【xLLM】【2026年12月社区任务】Diffusion Acceleration 算法开发」的**独立实现**。基线：`xLLM-AI/xllm` tag `v0.12.0`（`a5576fc`）。

> **重要状态声明**
> - 本仓库代码与文档为独立编写，未复制其他参与者的实现、测试数据或 910C 评测报告。
> - 开发机为 Windows + GTX 1650，**没有 Ascend 910C、CANN、torch_npu 与 MiniMax-H3 权重**。
> - 目前**没有**在 910C 上编译/运行，也**没有**任何 VBench-50 的 PSNR/LPIPS/SSIM/加速比/显存实测结果；**不能把本包当作“已通过验收”的材料提交**。
> - 本地验证覆盖 NumPy 参考实现的 9 项离线单测与一个 49 步合成自检报告；另在 HiDevLab A3 云环境（CANN 9.2.0 / Python 3.12 / torch_npu 2.14，1 卡 2 die，非任务书 8 die 基线）用真实 LibTorch 2.14 头文件完成核心策略编译并通过 4/4 C++ 单测（glog/gtest/ProcessGroup 使用最小 stub），并实测频谱门控 `torch.fft` 在 NPU 可运行；详见 `docs/cloud_validation_2026-12-31.md`。

## 目录说明

- `docs/design.md`：算法、公式、接口顺序、并行一致性、回退、内存生命周期
- `docs/deepseek_inspiration.md`：DeepSeek 开源资料调研与可迁移改进（残差反馈刷新预算）
- `docs/cloud_validation_2026-12-31.md`：HiDevLab A3 云环境补充验证记录（C++ 编译/4 项单测、NPU 频谱门控实测、权重与版本限制）
- `docs/pr_notes.md`：上游 PR 描述草稿
- `python/diffusion_accel_ref.py`：与 C++ 策略对应的 NumPy 参考实现
- `tests/test_diffusion_accel_ref.py`：本地离线单测（7 项）
- `configs/example_options.json`：默认参数示例（非验收配置）
- `测试附录/vbench50_seed42.json`：任务书原始 50 条冻结提示词（SHA-256 `c37c8853...b2b499`）
- `eval/run_reference_selfcheck.py`、`eval/selfcheck_report.json`：49 步合成参考自检脚本与报告（**仅为算法参考数据，不是模型/验收指标**）
- `eval/README.md`：正式验收所需评测说明（当前未执行）

## 源码改动位置（xLLM 仓库）

- 新增算法模块：`xllm/core/framework/diffusion_accel/`
  - `diffusion_accel_options.h`：选项、枚举、结果与日志结构
  - `diffusion_accel_strategy.h` / `diffusion_accel_strategy.cpp`：五阶段策略实现
  - `CMakeLists.txt`
- 管线接入：`xllm/models/dit/pipelines/pipeline_minimax_h3.h`（关闭时原样执行原生循环；开启时按五阶段顺序调用策略）
- Scheduler 只读访问器：`xllm/models/dit/schedulers/minimax_h3_scheduler.h`（新增 `step_index()`，不改变调度逻辑）
- 配置开关：`xllm/core/common/global_flags.h`、`xllm/core/framework/config/dit_config.{h,cpp}`、`docs/src/content/docs/{en,zh}/cli_reference.md`
- CMake：`xllm/core/framework/CMakeLists.txt`、`xllm/core/framework/diffusion_accel/CMakeLists.txt`、`xllm/models/CMakeLists.txt`
- C++ 单测：`tests/core/framework/diffusion_accel/{CMakeLists.txt,diffusion_accel_strategy_test.cpp}`

## 启用与关闭

- **关闭（默认，原生路径、零算法缓存）**：`--dit_h3_da_enabled=false`
- **开启示例（默认值，非实测锁定配置）**：
  ```bash
  --dit_h3_task_type=fl2va \
  --dit_h3_da_enabled=true \
  --dit_h3_da_threshold=0.3 \
  --dit_h3_da_power=3.0 \
  --dit_h3_da_raic_gain=1.0 \
  --dit_h3_da_velocity_gain=0.5 \
  --dit_h3_da_error_budget=0.0 \
  --dit_h3_da_warmup_steps=1 \
  --dit_h3_da_tail_steps=1 \
  --dit_h3_da_max_reuse_steps=0 \
  --dit_h3_da_log_steps=true
  ```
- 回退：`--dit_h3_da_enabled=false`（或不传任何 `dit_h3_da_*` 参数）即回到原生联合去噪循环。

## 本地离线自验

```bash
python -m pytest -v task_submission/tests
python task_submission/eval/run_reference_selfcheck.py
```

本机运行结果：`9 passed`；合成自检报告 `eval/selfcheck_report.json` 的 6 项检查全为 true（49 步 baseline 全刷新/零缓存、加速路径存在复用与校正、误差预算触发、条件行未改动）。覆盖：

- 关闭加速：零缓存分配，与原生循环逐元素一致；
- 刷新-复用-刷新：复用段仅校正一次，连续刷新不重复校正，条件行不被修改；
- 五阶段顺序与步号校验；
- 对端 rank 强制刷新、请求隔离与 `reset` 幂等；
- 非有限状态、非法选项、退化割线回退；
- 频谱门控对低频结构变化更敏感；
- 最大连续复用限制周期性刷新；
- RAIC 相对零阶保持降低误差；`error_budget` 触发额外刷新。

## 910C 验证步骤（尚未执行）

1. 在 `xLLM v0.12.0` 完整依赖环境（含 submodules/vcpkg）应用本分支改动；
2. 按任务书准备 CANN 9.1.0 / Python 3.11.15 / PyTorch 2.10.0 / torch_npu 2.10.0 与 MiniMax-H3 FL2VA 权重（仓库 `MiniMaxAI/MiniMax-H3` 的 `FL2VA/`）；
3. 编译 `diffusion_accel_strategy_test` 并运行 C++ 单测；
4. 使用 xLLM 原生 MiniMax-H3 推理入口或自建评测 harness 跑 50 条 `vbench50_seed42.json`（960×544、124 帧、24 FPS、50 sigma、seed=42+id），同机同会话对比 `--dit_h3_da_enabled=false/true`；
5. 按任务书口径计算 PSNR/LPIPS/SSIM/联合去噪加速比/音频与显存指标；在得到实测结果前不得宣称达标。

## 诚实声明

- 本分支与 `task_submission/` 不含任何从其他参与者 PR 获取的代码、测试、报告或图表。
- 没有 910C 实测数据、没有锁定验收参数、没有通过官方验收；仅供独立实现参考/后续上机验证使用。
