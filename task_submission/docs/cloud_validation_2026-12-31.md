# HiDevLab A3 云环境验证记录（2026-12-31）

> 用途：记录使用现成云资源对独立实现做的补充验证。**本记录不是任务书 8 die 910C / CANN 9.1.0 / Python 3.11.15 / torch_npu 2.10.0 官方验收结果**，不包含 PSNR/LPIPS/SSIM/加速比等模型指标。

## 1. 云环境实际规格

- 平台：HiDevLab 在线开发，环境 `rsi_a3probe`，镜像 `TorchNPU_2.14.0`
- 设备：`torch.npu.is_available() == True`，`torch.npu.device_count() == 2`（Ascend A3 一卡双芯，`Ascend910_9382`，每 die 65536 MB HBM）
- 软件：CANN 9.2.0、Python 3.12.15、torch 2.14.0+cpu、torch_npu 2.14.0、transformers 5.27.1、safetensors、accelerate；g++ 12.3.1、cmake、git
- 容器限制：cgroup 内存 64 GiB，CPU 32 核；`/workspace` 300 GB
- 共享资源：`/workspace/shared_assets/models/MiniMax/MiniMax-H3/FL2VA`（完整 FL2VA 权重，约 135 GB，含 transformer 13 shards、text_encoder 14 shards、video_vae、audio_vae、processor、tokenizer）

与任务书基线的差异：CANN 9.2.0 vs 9.1.0、Python 3.12.15 vs 3.11.15、torch/torch_npu 2.14.0 vs 2.10.0、2 die vs 8 die。因此本环境仅用于开发期验证。

## 2. C++ 策略模块编译与单测

- 将独立实现源码上传到 `/workspace/h3_clean`；
- 远程缺少 glog/gtest 开发包与 xLLM 分布式依赖，使用最小 stub（`glog/logging.h`、`gtest/gtest.h`、`process_group.h`）提供日志/断言/单进程 `ProcessGroup`；
- 使用远程真实 LibTorch 2.14.0 头文件与 `libtorch` / `libtorch_cpu` / `libc10` 用 g++ 12.3.1 编译：
  - `xllm/core/framework/diffusion_accel/diffusion_accel_strategy.cpp`
  - `tests/core/framework/diffusion_accel/diffusion_accel_strategy_test.cpp`
- 结果：编译成功，**4/4 C++ 单测通过**：
  - `DisabledPathAllocatesNoCache`
  - `RefreshReuseRefreshCorrectsOnce`
  - `PeerRefreshForcesRefreshBeforeForward`
  - `NonFiniteLatentRefreshesAndClearsAnchors`
- 验证中发现并修正了一个测试输入问题：阶跃变化速度场会触发 `invalid_estimate` 回退（算法行为正确），改为恒定速度场后通过；对应提交 `45919511` 已推送到 GitCode 验收私仓与 GitHub PR `#3272`。

## 3. NPU 频谱门控算子验证

### 3.1 小图正确性

在 `npu:0` 上执行与策略一致的 `torch.fft.rfftn` / `irfftn`、归一化频率权重、`abs().sum().item()` 和 `isfinite().all().item()`：

- `rfftn`、`irfftn` 正常执行，返回 FP32/Complex64 张量；
- 与 CPU 结果最大绝对误差约 `5.36e-7`；
- 说明频谱门控的算子链路在 `torch_npu 2.14` 上可运行。

### 3.2 目标网格尺寸实测

使用目标视频 patch 网格与通道数 `(T,H,W,C) = (37,17,30,96)`、随机小幅扰动的 FP32 张量：

- `spectral_score ≈ 0.009205`
- 单次门控平均耗时（10 次取平均，含设备同步）`≈ 18.49 ms`
- NPU 显存 allocated `≈ 14.0 MB`，reserved `≈ 122 MB`

## 4. Diffusers 与模型权重探测

- 远程 `pip install diffusers==0.44.0` 成功；
- `diffusers 0.44.0` 提供 `MiniMaxH3ModularPipeline` / `MiniMaxH3Transformer3DModel` / `AutoencoderKLMiniMaxH3(Audio)` 等（没有 `MiniMaxH3Pipeline` 类）；
- `FL2VA` 权重已完整存在于共享目录，无需下载；
- 受限于 1 卡 2 die（2×64 GB HBM）+ 64 GiB 容器内存 + 版本与任务书不一致，**未加载完整 135 GB FL2VA 管线做模型推理**，未产出任何官方验收指标。

## 5. 环境使用与释放

- 验证结束后已在 HiDevLab 控制台点击关机；
- 上传文件保留在 `/workspace/h3_clean`、`/workspace/*.py`，环境重新开机可直接使用。

## 6. 结论

- 已用现成云资源完成：C++ 核心策略真实编译 + 4/4 单测；NPU 频谱门控算子正确性与目标尺寸耗时/显存实测；确认 FL2VA 权重可用。
- 仍缺少：任务书指定 8 die 910C / CANN 9.1.0 / Python 3.11.15 / torch_npu 2.10.0 环境下的完整 xLLM 编译、prompt embeddings、50 条 VBench-50 全量指标与验收测试。
