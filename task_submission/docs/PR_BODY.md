# [WIP/Draft] feat(dit): add training-free diffusion acceleration for MiniMax-H3 FL2VA

> Draft：本分支尚未在昇腾 910C 上编译、运行或计时，未用真实 MiniMax-H3 权重验证；下文 CPU 代理数字只证明策略在合成模型上可运行，不代表任务书达标。

## 概述

为 xLLM v0.12.0 的 MiniMax-H3 FL2VA 音视频联合去噪加入一个默认关闭、免训练的加速分支：运行时频谱门控决定是否调用联合 DiT 前向，复用步用 SGVE（相邻两个真实速度锚点的线性外推）给出速度，刷新时用 RAIC（按刷新点真实速度对复用段积分误差做近似估计与校正）修正生成 suffix。接口与任务书规定的 `initialize → [before_step → after_step → scheduler_step → apply_correction → verify_step]* → reset` 一致。

- 基线：xLLM v0.12.0，`a5576fca9227af24f145190bf9e5adc8568b2814`
- 分支：`feat/diffusion-accel-h3`
- 提交：算法实现 `d238a2f0abc7b1f17b60062cae97e8d3e4e677ab`，共识多轮传播修复 `9f0581b0375d5cf08e672f9b62868f08c7eb75fe`，scheduler 步号真实校验与 `local_reason` 修复 `cb565d4`，RAIC 丢弃原因、DCT 基缓存与 fp32 共识标量修复 `70f76e8`，末步强制刷新、跨 rank 配置指纹校验与缓存重复计数修复 `3458d2b`，自验材料 docs 提交为紧接其后的 `HEAD`（PR 分支最终 HEAD）
- 算法目录：`xllm/core/framework/diffusion_accel/diffusion_accel.h`（header-only，新增）
- 自验材料：本 PR 分支的 docs 提交把材料包放在仓库 `task_submission/` 目录（随分支 HEAD 可访问），路径为 `task_submission/`；该提交不改代码，五个代码提交哈希保持不变

## 改动

| 文件 | 改动 |
| --- | --- |
| `xllm/core/framework/diffusion_accel/diffusion_accel.h` | 新增策略头：配置校验、三部件、阶段状态机、共识同步、逐步日志、策略可达张量字节统计、reset |
| `xllm/models/dit/pipelines/pipeline_minimax_h3.h` | `dit_diffusion_accel_enabled=false` 走原生循环零改动；true 时走 `run_diffusion_accel_loop`，异常路径 reset |
| `xllm/core/framework/config/dit_config.h/.cpp` | 新增 5 个配置项：`dit_diffusion_accel_enabled/threshold/power/raic_gain/log_steps`，支持 flag 与 JSON |
| `xllm/core/common/global_flags.h` | 声明对应 gflags |

## 目标硬件与适用模型

- 目标硬件：昇腾 910C（16 die 机型，评测 8 die），CANN 9.1.0，Python 3.11.15，PyTorch 2.10.0，torch_npu 2.10.0
- 适用模型：MiniMax-H3 FL2VA（xLLM v0.12.0 原生 H3 pipeline）
- 代码版本：xLLM v0.12.0（commit `a5576fca9227af24f145190bf9e5adc8568b2814`）

## 配置开关与回退

| 配置键 | 默认 | 说明 |
| --- | --- | --- |
| `dit_diffusion_accel_enabled` | `false` | 总开关，关闭时走原生循环，不分配算法缓存 |
| `dit_diffusion_accel_threshold` | `0.3` | 频谱门控阈值 |
| `dit_diffusion_accel_power` | `3.0` | 距离幂指数 |
| `dit_diffusion_accel_raic_gain` | `1.0` | RAIC 增益，0 等价关闭校正 |
| `dit_diffusion_accel_log_steps` | `false` | 逐步 `[diffusion_accel]` JSON 日志与 `[diffusion_accel_summary]`；验收运行必须显式传 `--dit_diffusion_accel_log_steps=true` |

回退：置 `dit_diffusion_accel_enabled=false`（默认值）即恢复原生去噪循环，无额外状态文件，不需改代码。阈值、power、raic_gain 在请求期间保持不变，各 rank 必须相同。

## 验证情况（务必按证据等级阅读）

### 已做

- Python 参考实现与正式评测入口：57 条 pytest 全绿（含 5 条 `formal_eval` 清单/日志解析/配对评分/CLI 测试）（配置与频谱探针、策略阶段状态机与三部件、2/3/4 rank 模拟通信组刷新传播（含反序反例）、指标与 runner；新增真实 H3 非线性 shift=12/3 的半精度 49 步全流程，以及 DiT 抛异常后 reset 重入与含引号反斜杠换行的 request_id 日志转义回读）。
- C++ 策略头：libtorch 独立编译运行通过；enabled 路径 49 步 `dit_calls=7 refresh=7 reuse=42 raic=5 cache_bytes=41984`，disabled 与手写原生循环逐位一致，reset 后 `cache_bytes=0`。
- 50 条 `vbench50_seed42.json` **CPU 代理实验**（macOS arm64，代理 DiT，非真实 H3，非 910C）：50/50 完成、0 异常；默认配置每条 49 步调用 8 次 DiT（5 个已闭合复用段共 2050 步 reuse，末步由 `final_refresh` 强制真实前向，无未闭合尾段），CPU 时间加速比 4.17×（总和比），视频/音频 latent PSNR 68.20 / 62.64 dB，最大绝对误差 0.01172 / 0.01237；`raic_gain=0` 消融 4.48× / 63.20 / 56.90 dB；阈值 1e-12 时 50 条合计 2450 步全部 refresh（每条首步 `cache_not_ready`，其余 2400 步 `spectral_change`），与代理 native 50/50 逐位一致。
- OpenDev `gpt-6.3-astra` 六路评审与独立子智能体盲审，记录见自验材料 `docs/05_盲审记录.md`。评审最终结论为「算法原型与 xLLM 接入代码开发完成、CPU 代理自验完成，可作为 Draft PR；工程集成与正式验收未完成，不主张满足正式性能、精度及资源验收标准」。

### 未验证（不能当作验收通过）

- **未在昇腾 910C 上编译、运行或计时**；未使用真实 MiniMax-H3 FL2VA 权重。
- **真实模型的 PSNR / SSIM / LPIPS、联合去噪加速比、显存、音频时长/采样率/完整性/音质均未验证。** 代理实验的 4.17× 是 CPU 时间加速比，不是任务书第 3.3 节 910C 联合去噪加速比；解码 PSNR/SSIM/LPIPS 受代理解码器口径影响虚高，不能与任务书阈值比较。
- **xLLM 完整工程未整编**：本机缺 vcpkg 依赖，pipeline 接入只做了单头文件编译与代码审查。
- **正式评测入口已实现但未在 910C 上实际跑过**：`scripts/formal_eval.py` 的 `plan`/`run`/`score` 与 `diffusion_accel/formal_eval.py` 能生成 50 条 × 2 组清单、驱动外部 xLLM 生成命令、校验 124 帧与音频、解析各 rank `[diffusion_accel]` 日志并按任务书口径计算配对指标与加速比；`results/formal_eval_plan_20270102/plan.json` 已生成 100 个 run 的清单。真机运行、真实权重、8 die 并行与 msprof 计时仍缺。
- **8 die 并行、多请求并发、NPU 峰值显存统计未实测**；Python 侧只做了 2、3、4 rank 模拟共识测试，正式接入优先改为覆盖全部联合推理 rank 的单一全局共识组。
- **SGVE 与任务书 §2.1 的符合性待任务方确认**：当前 SGVE 只用两个刷新锚点的时间与速度做线性外推，锚点状态仅保存并校验，未显式进入速度估计公式；若要求状态参与，需改算法并重跑 50 条。
- 真机验证计划、编译前最可能出问题的 8 处接口核对点、正式评测入口用法与 50 条评测流程见 `task_submission/docs/04_昇腾910C实测手册.md`。

## 自验材料路径（task_submission/）

- `task_submission/docs/01_算法设计文档.md`
- `task_submission/docs/02_自验方案与用例清单.md`
- `task_submission/docs/03_自验数据与分析报告.md`
- `task_submission/docs/04_昇腾910C实测手册.md`
- `task_submission/docs/05_盲审记录.md`
- `task_submission/results/surrogate_50/`（aggregate.json、per_sample_scores.csv、per_step_log.jsonl、timings.jsonl、memory.jsonl、exceptions.jsonl、manifest.json）
- `task_submission/diffusion_accel/`、`task_submission/tests/`、`task_submission/scripts/`、`task_submission/configs/`
- `task_submission/appendix/vbench50_seed42.json`（SHA-256 `c37c88539c665cfcd12737cf072121f7d84f4bb9af5ea1e2d697573b45b2b499`）
- `task_submission/xllm_diffusion_accel.patch`

## 测试计划（已执行/待在 910C 执行）

- [x] `pytest tests -q`（57 passed，含 `tests/test_formal_eval.py` 5 条）
- [x] `scripts/formal_eval.py plan --root results/formal_eval_plan_20270102`（生成 50 条 × 2 组共 100 个 run 清单）
- [x] C++ 独立编译与行为检查 `CPP_SYNTAX_AND_BEHAVIOR_OK`
- [x] 50 条代理实验（仅作为代理证据）
- [ ] 910C 完整编译 xLLM v0.12.0 + 本 PR
- [ ] 关闭开关输出与原生一致
- [ ] 50 条正式评测：同配置四项指标全量达标、音频检查通过
- [ ] 8 rank 计时与显存记录、连续请求与取消释放验证
- [ ] 补齐 50 条正式批跑、评分与采集脚本（`docs/04` 第 6 节）
