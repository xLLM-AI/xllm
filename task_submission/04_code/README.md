# 待验收代码说明（Diffusion Acceleration / MiniMax-H3）

## 目标仓库与版本

- 仓库：xLLM（https://github.com/xLLM-AI/xllm）
- 自验基线版本：GitHub v0.12.0（commit `a5576fca9227af24f145190bf9e5adc8568b2814`）。
  上游 PR 分支基于 `release/v0.12.0` 分支头（`79e603f33b8efe797833648cf107e122db7ee561`，
  多一个与本任务无关的 paged-attention 提交）；两者之上补丁内容完全一致，可正常
  `git apply`。
- 算法目录：`xllm/models/dit/utils/diffusion_acceleration_strategy.h`
- 集成位置：
  - `xllm/models/dit/pipelines/pipeline_minimax_h3.h`（联合去噪循环、固定接口顺序、
    阶段计时/显存观测、RAII reset）
  - `xllm/models/dit/schedulers/minimax_h3_scheduler.h`（只读 `sigmas()` 与
    `step_index()` 访问器，未改变 schedule 语义）
  - `xllm/core/framework/config/dit_config.{h,cpp}` 与
    `xllm/core/common/global_flags.h`（3 个配置开关）
  - `xllm/core/framework/request/dit_request.cpp`（自验用 env-gated 原始帧/音频
    dump，默认关闭，不影响外部输出格式）
  - `xllm/models/dit/utils/README_diffusion_acceleration.md`
- 补丁文件：`diffusion_acceleration.patch`（基于 v0.12.0，直接 `git apply`）。

## 安装与构建

前置：Ascend 910C 环境，CANN 9.1.0，Python 3.11.15，PyTorch 2.10.0、
torch_npu 2.10.0.post4（26.1.0，CANN 9.1.0 配套），xLLM v0.12.0 依赖齐全，
MiniMax-H3 模型组件目录挂载为 `/models/MiniMax-H3`。
`env210.sh` 固定 Python/torch 路径并加载 CANN/NNAL 环境；
`build210.sh` 记录完整构建日志（本任务严格构建成功：`done rc=0`）。

```bash
# 容器/主机参考 02_selftest/code/remote_env/{env210.sh,build210.sh}
source /work/env210.sh
cd xllm
python3 setup.py build --device npu
```

## 启用/关闭

配置文件或命令行开关（默认关闭）：

- 关闭（原生基线）：
  `--dit_diffusion_acceleration_enabled=false`
  （不会创建策略对象，不分配算法缓存，原生去噪循环不变）
- 开启（默认参数，已验证可同时满足精度与加速要求）：
  `--dit_diffusion_acceleration_enabled=true \
   --dit_diffusion_acceleration_threshold=0.3 \
   --dit_diffusion_acceleration_power=3.0`
- 回退方法：将 `dit_diffusion_acceleration_enabled` 置 `false` 即可回到原生路径；
  也可通过 `threshold` 调小至接近 0（每步刷新）或直接关闭。
- 逐请求生效期间配置保持一致；并行各 rank 使用相同配置（阈值/幂指数通过 config
  广播/启动参数一致传入）。
- 调试：`--dit_debug_print=true` 打印每步 `[DA]`/`[DA-GATE]` 与请求汇总；
  `DA_RAW_DUMP_DIR=<dir>`（环境变量，默认不设置）保存压缩前 RGB/音频用于自验。
  自验观测（allocator 峰值统计重置、`[DA-MEM]` 日志、阶段计时用的设备同步）仅在
  加速开启或 `--dit_debug_print=true` 时生效；默认关闭加速且不开启调试时，原生
  路径没有任何设备级观测副作用。

## 自验步骤

完整步骤、输入清单、文本特征生成方式、随机种子、计时与配对统计脚本见
`../02_selftest/README.md`；50 条全量结果、日志与显存记录见 `../03_data_logs/`。

## 合入与提交信息

- 当前代码以工作区补丁形式保存在本目录；目标 PR 仓库为
  `https://github.com/xLLM-AI/xllm`，目标硬件昇腾 910C（评测 8 die）、
  MiniMax-H3 FL2VA、基于 v0.12.0。
- 提交哈希/分支与 PR 链接：待完成评审授权后补入（遵循任务书 §5 与工作区
  提交规范，未经授权不执行 commit/push/PR）。
