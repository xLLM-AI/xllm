# 自验数据与日志

本目录保存本地可执行自验的原始输出，均可独立复核。

| 文件 | 内容 | 说明 |
| --- | --- | --- |
| `unit_test_run.log` | `diffusion_acceleration_test` 原始输出（clang-format 20.1.6 格式化后的源码，torch 2.10.0 CPU，g++ 10.3，212 服务器；含复审后新增的接口/历史语义与 dtype 溢出用例） | 30/30 通过，9 个测试套件 |
| `unit_test_run_preformat.log` | 早期 25 用例版本格式化前输出 | 25/25 通过（历史记录） |
| `synthetic_accuracy_sim.log` | `sim_proto3.py` 输出：6 种合成速度场 × 6 种速度估计器 × 4 种 `max_reuse` 的轨迹相对误差 | 用于算法选型（e3 = 阻尼 SGVE γ=0.5 + RAIC） |
| `synthetic_speedup_sim.log` | `sim_summary.py` 输出：选定算法在 6 种速度场 × `max_reuse ∈ {2,3,4,6}` 的 refresh/reuse 步数、名义加速比与相对误差 | `max_reuse=4` 时名义加速比约 4.1× |
| `script_smoke.log` | `compute_metrics.py` 与 `parse_step_log.py` 的合成数据冒烟输出（本地 Python 3.14 + torch 2.12.1 CPU） | 验证配对指标（PSNR/SSIM）与 step_log 解析脚本可运行；LPIPS 需 `lpips` 包权重，未在本地冒烟 |
| `pipeline_cpp20_compile.log` | `pipeline_minimax_h3.h` 整 TU C++20 编译原始日志（212 服务器，g++-12.2.0 `-std=c++20 -O0 -c -DUSE_NPU`，torch 2.10.0/torch_npu 2.10.0/CANN 9.1.0/ATB 9.1.0 头文件） | 编译成功（exit=0），仅第三方 torch 头文件告警 8 条 |
| `pipeline_cpp20_compile_summary.log` | 整 TU C++20 编译验证环境、命令与结果摘要 | 源码 md5 与提交一致；`-fsyntax-only` 与 `-c` 均成功，产物 17 MB |

## 未在本地执行的环境依赖项

以下项目依赖昇腾 910C（8 die）+ CANN 9.1.0 + MiniMax-H3 FL2VA 完整权重，本地 212 服务器不具备条件，需在评测环境执行并回填原始日志：

- 50 条 `vbench50_seed42.json` 开关两组生成与逐样本 PSNR / LPIPS / SSIM 汇总；
- 联合去噪阶段真实加速比与各 rank 计时；
- 各 rank 峰值显存、缓存占用、请求结束后活跃张量占用及取消/异常退出释放验证。

本地已完成的 910B2 环境核查：`npu-smi info` 确认 6/7 号卡空闲可用；`pipeline_minimax_h3.h` 已在 212 服务器使用镜像层提取的 g++-12.2.0 与 torch 2.10.0/torch_npu 2.10.0/CANN 9.1.0/ATB 9.1.0 头文件完成 C++20 整 TU 编译（`-DUSE_NPU -c`，exit=0），但本地无 910C、H3 权重与可运行 NPU 环境，未在 NPU 上运行 pipeline 端到端推理。
