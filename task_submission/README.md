# task_submission — MiniMax-H3 FL2VA Diffusion Acceleration 自验材料

## 仓库、分支与提交

| 项目 | 值 |
| --- | --- |
| 目标仓库 | https://github.com/xLLM-AI/xllm （基于 v0.12.0，`a5576fc build: prepare xllm version 0.12.0.`） |
| 提交分支 | `feat/diffusion-acceleration`（fork: `mailcode/xllm`） |
| 算法代码提交 | `cbe31baeca0517aa514b78f9abd689b335cb8a1b`（核心实现与测试）、`a1614b4`（音频无效区间回退一致性修正）、`b92bb08`（SGVE 阶段语义对齐、真实刷新历史与 dtype 溢出防护） |
| 自验材料提交 | `8341d32`（本目录 `task_submission/`）、`3b92927`（提交记录文档更新）、`b92bb08`（复审后文档与日志更新） |
| 算法目录 | `xllm/models/dit/acceleration/` |
| 接入位置 | `xllm/models/dit/pipelines/pipeline_minimax_h3.h` |
| 单元测试 | `tests/models/dit/acceleration/diffusion_acceleration_test.cpp` |
| 配置项 | `xllm/core/framework/config/dit_config.h/.cpp`、`xllm/core/common/global_flags.h` |
| 文档 | `docs/src/content/docs/{en,zh}/cli_reference.md`（DiTConfig 表新增 5 项） |

## 交付件索引

| 任务书交付件 | 路径 |
| --- | --- |
| 1 算法设计文档 | `task_submission/算法设计文档.md` |
| 2 自验用例及代码 | `task_submission/自验用例及代码/README.md`、`compute_metrics.py`、`parse_step_log.py`、`sim_proto*.py`；C++ 用例在 `tests/models/dit/acceleration/` |
| 3 自验数据与日志 | `task_submission/自验数据与日志/` |
| 4 待验收代码 | 本 README + 上述分支/提交/算法目录 |
| 5 测试附录 | `task_submission/测试附录/vbench50_seed42.json`（任务书原始数据文件，未改动） |

## 安装

按 xLLM 官方流程安装（目标环境：910C 8 die、CANN 9.1.0、Python 3.11.15、PyTorch 2.10.0、torch_npu 2.10.0、xLLM v0.12.0）：

```bash
git clone https://github.com/xLLM-AI/xllm.git
cd xllm
git fetch origin pull/<PR号>/head:feat/diffusion-acceleration
git checkout feat/diffusion-acceleration
python setup.py install
```

新增代码只依赖 torch C++ API 与现有 `ProcessGroup`/glog，无新增第三方依赖；`xllm/models/CMakeLists.txt` 已通过 `add_subdirectory(dit/acceleration)` 与 DEPS 接入 `dit_acceleration`、`dit_acceleration_parallel`。

## 启用 / 关闭 / 回退

| 模式 | 配置 |
| --- | --- |
| 关闭（默认，原生路径） | `--dit_acceleration_enabled=false`（不分配加速缓存） |
| 开启（推荐默认参数） | `--dit_acceleration_enabled=true --dit_acceleration_spectral_threshold=0.3 --dit_acceleration_spectral_power=3.0 --dit_acceleration_max_reuse_steps=4` |
| 可选步骤日志 | `--dit_acceleration_step_log_path=/path/step_log.jsonl` |
| 回退 | 将 `dit_acceleration_enabled` 设为 `false` 并重启服务即可，无需改代码或清缓存 |

配置项也支持通过 xLLM JSON 配置文件使用同名键设置（`dit_acceleration_enabled`、`dit_acceleration_spectral_threshold`、`dit_acceleration_spectral_power`、`dit_acceleration_max_reuse_steps`、`dit_acceleration_step_log_path`）。开关两组必须使用同一套加速参数与相同请求输入。

## 自验步骤

1. **单元测试**（可在 CPU 或 NPU 环境构建）：
   ```bash
   ctest --test-dir build -R diffusion_acceleration_test --output-on-failure
   ```
   本地（212 服务器，torch 2.10.0 CPU，g++ 10.3）独立编译运行结果为 30/30 通过，日志见 `自验数据与日志/unit_test_run.log`。
2. **对照生成**：以 `--dit_acceleration_enabled=false` 启动 xLLM，按 `vbench50_seed42.json` 全部 50 条生成 960×544、124 帧、24 FPS、50 sigma 点视频与音频，保存 `reference/<id>/`。种子 `42 + id`，文本特征与初始噪声由原生流程生成并保持与候选组一致。
3. **候选生成**：以开启参数启动 xLLM，用相同输入生成并保存 `candidate/<id>/`，同时保留 `candidate_step_log.jsonl` 与各 rank 计时、显存记录。
4. **配对指标**：
   ```bash
   python task_submission/自验用例及代码/compute_metrics.py \
     --reference reference --candidate candidate --device npu --output metrics.json
   ```
   判定标准：50 条全量均值 PSNR > 25.4 dB、LPIPS(AlexNet v0.1, [-1,1]) < 0.12、SSIM(11×11 Gaussian σ=1.5) > 0.84。
5. **性能**：按任务书 §3.3 计时（包含门控、前向、缓存、估计、校正、通信与 scheduler；排除文本编码、解码、写文件与网络），逐请求取各 rank 最大耗时后求和，计算 `基线总耗时 / 候选总耗时 > 2.1×`。
6. **步骤日志与资源**：`python task_submission/自验用例及代码/parse_step_log.py candidate_step_log.jsonl` 汇总 refresh/reuse、触发原因、校正与阶段耗时；检查各 rank 分支一致与请求结束后缓存释放。
7. **音频检查**：对开关两组音频检查时长、采样率、完整性与音质。

## 已知环境限制

本地开发机（212 服务器）仅有 910B2 8 卡（限制使用 6/7 卡）、CANN 9.0.0、g++ 10.3，缺少 910C、CANN 9.1.0 运行环境与 MiniMax-H3 FL2VA 权重，无法在本地完成 50 条 vbench 全量开关对照与真实加速比测量。本地已完成：核心算法 + 并行同步模块在 torch 2.10 C++ 头文件下独立编译、30 个 GTest 用例全部通过、`pipeline_minimax_h3.h` 使用镜像层 g++-12.2.0 与 torch 2.10.0/torch_npu 2.10.0/CANN 9.1.0/ATB 9.1.0 头文件完成 C++20 整 TU 编译（`-DUSE_NPU -c`，exit=0）、合成轨迹精度/复用模拟、指标与日志脚本冒烟（详细核对项与待评测环境执行清单见 `自验用例及代码/README.md` 与 `自验数据与日志/README.md`）。完整验收需在评测环境按上述步骤 1–7 执行并保留原始日志。
