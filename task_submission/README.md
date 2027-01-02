# Diffusion Acceleration 算法开发（MiniMax-H3 FL2VA，xLLM v0.12.0）

昇腾任务广场「Diffusion Acceleration 算法开发」参赛工程：为 xLLM v0.12.0 的 MiniMax-H3 FL2VA 音视频联合去噪实现免训练加速，包含频谱门控、SGVE 速度外推、RAIC 积分误差校正三部件，以及 Python 参考实现、xLLM C++ 接入、自验用例和 CPU 代理实验数据。

## 当前状态（先看这段）

**已完成**：Python 参考实现与正式评测入口（57 条 pytest 全绿，含 5 条评测入口测试）、C++ header-only 策略（独立 libtorch 编译运行通过，`CPP_SYNTAX_AND_BEHAVIOR_OK`）与 xLLM pipeline/配置接入代码（已编写，未整编）、50 条 vbench50 CPU 代理实验（50/50 完成，0 异常）、OpenDev `gpt-6.3-astra` 六路评审与子智能体盲审、交付文档与提交材料包。

**未完成、不能宣称**：本机是 macOS arm64，没有昇腾 910C、CANN/torch_npu、MiniMax-H3 FL2VA 权重，xLLM 缺 vcpkg 依赖未整编。**910C 上的编译、真实模型精度（PSNR/SSIM/LPIPS）、联合去噪加速比、显存、音频完整性全部未验证。** 本工程的 CPU 代理数据（默认配置 CPU 时间加速 4.17×、每条 49 步调用 8 次 DiT、latent 视频 PSNR 68.2 dB 等）只证明策略逻辑和离线流程可运行，**不是任务书第 3.2、3.3、3.4 节的验收结果**。正式评测入口已补齐（`scripts/formal_eval.py` 的 `plan`/`run`/`score` 与 `diffusion_accel/formal_eval.py`），可生成 50 条 × 2 组的运行清单、调用外部 xLLM 生成命令、校验 124 帧与音频、解析各 rank 的 `[diffusion_accel]` 日志并按任务书口径计算配对指标和加速比；入口未在 910C 上实际跑过，真机验证仍按 `docs/04_昇腾910C实测手册.md` 执行。

## 目录结构

```
diffusion_accel/
  diffusion_accel/                 Python 参考实现包（策略、频谱探针、调度器、并行模拟、指标、代理模型、runner）
  tests/                           57 条 pytest 单元测试
  requirements.txt                 本机复现所需 Python 依赖版本
  configs/surrogate_configs.json   代理实验三组配置与代理尺寸
  scripts/
    run_surrogate_vbench50.py      50 条 vbench50 CPU 代理实验脚本
    formal_eval.py                 正式评测入口：plan/run/score（外部命令驱动 + 配对评分）
    opendev_review.py              OpenDev gpt-6.3-astra 并行评审脚本（6 个 lane）
    cpp_check/                     C++ 策略模块独立编译检查（含 stub、检查程序与 build_and_run.sh）
  results/surrogate_50/            代理实验原始数据：逐样本评分、逐步日志、计时、内存、汇总、manifest
  xllm/                            xLLM 仓库副本，分支 feat/diffusion-accel-h3，算法提交 d238a2f + 修复 9f0581b + 修复 cb565d4 + 修复 70f76e8 + 收尾修复 3458d2b + 材料 docs 提交
  docs/
    01_算法设计文档.md
    02_自验方案与用例清单.md
    03_自验数据与分析报告.md        （CPU 代理实验，含限制声明）
    04_昇腾910C实测手册.md          （验证计划与正式评测入口用法，尚未在真机执行）
    05_盲审记录.md                  （汇总 astra 六路评审与子智能体盲审）
    PR_BODY.md                      PR 说明草稿
  reviews/                         astra 原始评审与盲审记录
  task_submission/                 按任务书第 5 节打包的自验材料副本与清单
```

## 快速开始（本机已跑通的复现）

```bash
cd "/Users/zyfz/Desktop/比赛/25_昇腾任务广场/diffusion_accel"

# 一次性建档环境（本机原 .venv 为 Python 3.14.7 + torch 2.10.0，版本见 requirements.txt）
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Python 单测，预期 57 passed
.venv/bin/python -m pytest tests -q

# C++ 策略模块独立编译检查（自动探测本地 venv 的 torch 路径）
bash scripts/cpp_check/build_and_run.sh
# 预期末尾输出 dit_calls=7 refresh=7 reuse=42 raic=5 cache_bytes=41984 / CPP_SYNTAX_AND_BEHAVIOR_OK

# 50 条 CPU 代理实验，输出到 results/surrogate_50/（本机约 4 分钟）
.venv/bin/python scripts/run_surrogate_vbench50.py --workers 3 --threads 2
```

## 待验收代码（xLLM 侧）

- 仓库：xLLM，基线 v0.12.0，commit `a5576fca9227af24f145190bf9e5adc8568b2814`
- 分支：`feat/diffusion-accel-h3`；算法实现提交：`d238a2f0abc7b1f17b60062cae97e8d3e4e677ab`；共识多轮传播修复：`9f0581b0375d5cf08e672f9b62868f08c7eb75fe`；scheduler 步号真实校验与 `local_reason` 修复：`cb565d4`；RAIC 丢弃原因、DCT 基缓存、fp32 共识标量与共识组校验修复：`70f76e8`；末步强制刷新、跨 rank 配置指纹校验与 pending 缓存重复计数修复：`3458d2b`；其后一个 docs 提交把 `task_submission/` 材料入仓，最终 HEAD 以 `git rev-parse HEAD` 为准
- 算法目录：`xllm/core/framework/diffusion_accel/diffusion_accel.h`
- 接入改动：`xllm/models/dit/pipelines/pipeline_minimax_h3.h`、`xllm/core/framework/config/dit_config.h/.cpp`、`xllm/core/common/global_flags.h`
- 公开 Fork 分支：https://github.com/zyf2492313716-cloud/xllm/tree/feat/diffusion-accel-h3
- 上游 Draft PR：https://github.com/xLLM-AI/xllm/pull/3323
- 完整 patch：`task_submission/xllm_diffusion_accel.patch`
- 说明：五个代码提交共含 6 个 xLLM 文件；自验材料先同步到工程根外的 `task_submission/`，再由 docs 提交复制到仓库 `task_submission/` 并注明路径，PR_BODY 和 docs/04 均同时列出算法提交与材料提交

配置开关（默认关闭，关闭时走原生循环、不分配算法缓存）：

| 开关 | 默认 | 说明 |
| --- | --- | --- |
| `dit_diffusion_accel_enabled` | `false` | 总开关 |
| `dit_diffusion_accel_threshold` | `0.3` | 频谱门控阈值 |
| `dit_diffusion_accel_power` | `3.0` | 距离的 p |
| `dit_diffusion_accel_raic_gain` | `1.0` | RAIC 校正增益，0 等价关闭校正 |
| `dit_diffusion_accel_log_steps` | `false` | 逐步 JSON 日志与 `[diffusion_accel_summary]`；验收运行必须显式传 `--dit_diffusion_accel_log_steps=true` |

启用示例（真机以 `--help` 确认前缀）：`--dit_h3_task_type=fl2va --dit_diffusion_accel_enabled=true --dit_diffusion_accel_log_steps=true`。关闭和回退即置 `dit_diffusion_accel_enabled=false`。910C 安装、编译前检查、正式评测入口用法、验证计划与调参流程见 `docs/04_昇腾910C实测手册.md`（尚未在真机执行）。

## 自验数据摘要（CPU 代理，非 910C）

三组配置与原生对照，50 条 `vbench50_seed42.json` 全部完成，0 异常：

| 指标 | native | accel | accel_no_raic | accel_all_refresh |
| --- | ---: | ---: | ---: | ---: |
| 每条平均 DiT 调用（49 步） | 49 | 8 | 8 | 49 |
| CPU 时间加速比 | 1.00 | 4.17× | 4.48× | 0.99× |
| 视频 latent PSNR（dB） | 参考 | 68.20 | 63.20 | 100.0 |
| 音频 latent PSNR（dB） | 参考 | 62.64 | 56.90 | 100.0 |
| 与 native 逐位相同 | - | 0/50 | 0/50 | 50/50 |

解读与限制（尤其解码 PSNR/SSIM/LPIPS 为何不能当画质证据、bootstrap 字段口径）见 `docs/03_自验数据与分析报告.md`。

## 文档与评审索引

- `docs/01_算法设计文档.md`：三部件公式、状态机、阶段顺序、并行同步、xLLM 接入、配置与回退。
- `docs/02_自验方案与用例清单.md`：57 条 pytest 映射、C++ 独立检查、代理实验口径、910C 对应表。
- `docs/03_自验数据与分析报告.md`：50 条代理实验完整数据、消融、分支原因、不能支持的结论。
- `docs/04_昇腾910C实测手册.md`：真机编译前检查、启停、正式评测入口用法、50 条评测步骤、汇总表模板、调参流程。
- `docs/05_盲审记录.md`：astra 六路评审与子智能体盲审的发现、已修项、未修项与证据边界。
- `docs/06_免费昇腾910C算力渠道调研.md`：CANNLab 免费 100 卡时、A3 910C 1/8 卡规格、HiDevLab 和积分补时路径。
- `reviews/raw/`：astra 原始评审全文；`reviews/subagent_*.md`：子智能体盲审报告。
