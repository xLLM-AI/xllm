<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# MiniMax-H3 联合去噪自验统计

在仓库根目录运行。评分固定使用 CPU，允许将整个原始结果目录复制到 CPU 主机后离线评测。推理阶段及目标硬件配置见自验入口说明。

## 准备环境

使用独立的 Python 3.11.15 环境。提前缓存 [torchvision AlexNet ImageNet V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.alexnet.html) 主干权重，校准层由 [LPIPS](https://github.com/richzhang/PerceptualSimilarity) 包提供。下面第 2 行提前下载主干，已缓存时跳过。

```bash
python -m pip install -r task_submission/requirements-eval.txt
python -c "from torchvision.models import alexnet, AlexNet_Weights; alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)"
python -m unittest -v task_submission.test_evaluate
```

离线主机可将已有的 `alexnet-owt-7be5be79.pth` 放入 `torch.hub.get_dir()` 下的 `checkpoints/`。如果设置了 `TORCH_HOME`，准备和评分阶段保持一致。缺少主干或 LPIPS 包时，真实模型单测会跳过，正式评分会报错。脚本将评分代码、两套指标权重、原始 RGB、音频的 SHA-256 和软件版本写入结果。

## 输入与执行

将 `RUN` 设为保存 `off/` 和 `on/` 的同一运行目录。每组各有 50 个按 VBench ID 命名的子目录。预热目录 `-1/` 不参与计分。默认从脚本同级读取随任务提供的 `vbench50_seed42.json`，用 SHA-256 锁定内容，兼容 Git 工作区换行转换。

| 每个 ID 的文件 | 必须满足的条件 |
| --- | --- |
| `input.json` | 附录中的提示词和维度、种子 42 + ID、固定规格、模型和文本特征指纹，已完成预热 |
| `video.rgb` | 压缩前 RGB uint8，连续排列为 124 × 544 × 960 × 3 |
| `audio.f32` | 小端 FP32，左右声道分开顺序存放，32 kHz，每声道 165333 个有限采样点 |
| `rank_0.json` 至 `rank_7.json` | 每 rank 原始计时、缓存和分配器记录、49 个联合区间的分支、双路游标、时间网格与阶段计时 |

```bash
# 仅在首条提示词的两组均生成完毕后，诊断 ID 654
python task_submission/evaluate.py --root "$RUN" --diagnostic-id 654

# 全量完成后，先核对文件、音频、日志和配对，再评分
python task_submission/evaluate.py --root "$RUN" --check-only
python task_submission/evaluate.py --root "$RUN" --threads 4 --batch-size 2
```

单样本诊断只写 `diagnostics/<id>.json`，带有 `diagnostic_only=true`。全量评分会重新读取所有原始数据，在计分前检查两组输入、初始噪声指纹、各 rank 分支和采样进度，拒绝混合加速参数、模型指纹、采样网格或缺失对照。每条结果写入 `scores/<id>.json`，全部完成后写入 `scores/summary.json`。保留每次运行目录，避免覆盖之前的汇总。若评分中断，单条结果不能替代全量汇总。

## 统计口径

- 每帧 RGB 转 FP32 并除以 255。PSNR 为 `−10 log10(mean((X−Y)²))`，均方差覆盖当前帧全部通道和像素。完全相同帧的 PSNR 为正无穷，JSON 写为字符串 `"+inf"`，并另记 `exact_frames`。
- LPIPS 使用 AlexNet v0.1、预训练主干和校准层，按原始分辨率输入 `2X−1` 和 `2Y−1`。SSIM 对 RGB 各通道使用 11 × 11 高斯有效窗口，σ 为 1.5，使用总体方差与协方差，常数为 0.01² 和 0.03²，最后平均空间和通道。
- 每条视频先平均 124 个逐帧分数，再对 50 条视频等权平均。按未舍入值同时判定 PSNR > 25.4 dB、LPIPS < 0.12、SSIM > 0.84、联合去噪加速比 > 2.1。
- 开、关两组分别取每请求 8 个 rank 的 `denoise_ms` 最大值后求和，加速比为关组总和除以开组总和。完整前向、复用和校正按每个联合区间计一次。阶段汇总采用各请求最慢 rank 的分项之和，各 rank 明细保留在逐样本文件。整体计时以同步后的墙钟为准。
- `per_rank_max_bytes` 依 rank 0 至 7 给出各字段在 50 条请求中的最大值。逐请求对比 `allocated_before_bytes` 和 `allocated_after_bytes` 了解张量分配量，还可分别对比 `active_*` 的活跃块和 `reserved_*` 的分配器预留。关闭加速时缓存峰值和两组结束时缓存占用均须为零。
- 音频检查采样率、样本数、时长、有限性，记录每声道峰值、均方根和绝对幅值达到 1 的比例。独立试听配对的原始音频，记录失真、断续、异常静音或音画不同步。任务书未指定音质分数门槛，`audio_quality` 保持 `pending_separate_review`，`four_metrics_pass` 仅表示四项量化指标的结果。
