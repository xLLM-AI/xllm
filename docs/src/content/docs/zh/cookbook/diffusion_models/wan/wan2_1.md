---
title: "Wan2.1"
description: "Wan2.1-I2V-14B 的 Python 和 libtorch 组图"
---

## 模型和依赖

使用 `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` 或
`Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` 权重。
模型根目录需要 `model_index.json`，以及 `transformer`、`text_encoder`、
`tokenizer`、`image_encoder`、`image_processor`、`vae`、`scheduler` 目录。
原始 Wan 仓库的 `.pth` 权重不能直接用于此路径。

运行环境需要 PyTorch、torch_npu、Diffusers 0.43.0、Transformers、
`ftfy` 和 `sentencepiece`。文本编码使用 UMT5 SentencePiece tokenizer，
图像编码使用 CLIP，去噪调度使用 checkpoint 的 UniPC flow-matching 配置。

启动服务前，按 [Ascend NPU 环境指南](/zh/hardware/ascend_npu/) 安装 xLLM wheel。

## 启动配置

以下是四卡 TP2/SP2 的启动配置，需在模型下载完成后使用：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/path/to/Wan2.1-I2V-14B-720P-Diffusers
export OMP_NUM_THREADS=8
export HCCL_BUFFSIZE=256

xllm serve \
  --nnodes=4 --backend=dit --model="$MODEL_PATH" --model_id=wan21-i2v \
  --model_impl=python --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=1 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false \
  --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

设置 `--model_impl=libtorch` 可使用 libtorch 组图。Python 组图使用 dense eager
执行。TP 切分注意力和 FFN 权重，SP 切分
视频 token；`TP * SP` 必须整除 40 个注意力头，TP 必须整除 FFN 宽度。
CFG、DP 和文本编码器 TP 均设为 1。

### VAE 空间并行编解码

Python 组图默认使用 `--vae_size=1`，各卡分别编码完整的输入图像，由主卡解码视频。
将上方四卡示例中的参数改为 `--vae_size=4`，即可沿高度方向分片，在四张卡上
并行执行 FP32 编码和解码。请按[请求约定](#请求约定)在 `input.media_sources`
中传入一张完整图像，服务端会完成预处理和分片。

VAE 组大小必须整除总卡数，且不能超过潜空间高度（`height / 8`）。各卡分到的
行数可以不同。启用空间并行时，`vae/config.json` 中的 `attn_scales` 必须为
空列表 `[]`，且不能同时启用 Diffusers 的 VAE tiling。

在 Ascend 上生成 720P 视频时，可使用 `--tp_size=1 --sp_size=4 --cfg_size=1 --vae_size=4`。
为减少 HCCL 缓冲区占用和多次请求产生的显存碎片，可在启动服务前将上例中的
`export HCCL_BUFFSIZE=256` 替换为以下两行。实际显存需求还取决于视频帧数、
注意力后端和 Cache-DiT 配置。

```bash
export HCCL_BUFFSIZE=64
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

## Laser Attention

Python 组图设置 `--dit_laser_attention_enabled=true` 可启用 Laser Attention。
Worker 从同一版本的 xllm-kernel 加载后端；安装 MindIE-SD 时默认选择
MindIE-SD Laser。本仓库 A2/A3 Docker 镜像包含 MindIE-SD 3.3.1。
如需显式指定，可设置 `XLLM_KERNEL_OVERRIDE_LASER_ATTENTION=mindiesd`；
未安装 SDK 时，默认选择内置 Ascend-C 后端。

Laser 用于有效长度至少为 2,048 的视频 self-attention，MindIE-SD 会进一步按
输入形状选择其支持的算子。文本和 CLIP 图像 cross-attention、短序列继续使用
`npu_fusion_attention`。SP padding 在 attention 前移除，计算后恢复；后端负责
算子内部的维度对齐及数值范围处理，无需手动 padding 或缩放。

该选项仍使用 dense、非因果注意力，可与下文的 Cache-DiT 组合使用。
保持 `--dit_sparse_attention_enabled=false`、`--enable_graph=false` 和
`--enable_rolling_load=false`。使用标准 Python launcher 或离线 API 启动时，
SDK 会在 NPU 初始化前导入；自行初始化 NPU 的应用需要先 `import mindiesd`。

## 请求约定

`POST /v1/video/generation` 使用现有视频生成协议：

- `input.prompt`、可选的 `input.negative_prompt`：在服务内编码文本。
- `input.media_sources`：恰好一个 `name="image"`、`modality="image"` 的
  Base64 或 binary 图像来源。
- 可选的 `input.prompt_embed` 和 `input.negative_prompt_embed`：UMT5
  浮点 `[512, 4096]` 特征，包含补零后的 512 个 token；服务端添加 batch 维度。
- 推荐设置 `num_frames=81`、`fps=16`、`num_inference_steps=50`、
  `guidance_scale=5.0`、`max_sequence_length=512`、`num_videos_per_prompt=1`、
  `seed=42`。720P 使用 `size="1280*720"`、`flow_shift=5.0`，480P 使用
  `size="832*480"`、`flow_shift=3.0`。

宽高必须为正的 16 的倍数，帧数按 `floor(num_frames / 4) * 4 + 1`
对齐。`flow_shift` 使用请求值，未指定时遵循 xLLM 的默认值 1.0。
输出沿用原有 MP4 编码和 Base64/binary 返回协议；此模型不生成音频。


## Cache-DiT

Python Wan2.1 I2V 的 480P、720P 均支持 Cache-DiT。源码安装需要额外安装
`cache-dit==1.5.1`，NPU Docker 依赖已包含该版本。
`python setup.py install` 不会安装依赖。Cache-DiT 默认关闭，要求权重常驻、
eager 执行。

使用 `--enable_cache_dit=true` 开启。
`--cache_dit_config=/path/to/cache.json` 可以设置服务默认参数，例如：

```json
{
  "Fn_compute_blocks": 1,
  "Bn_compute_blocks": 0,
  "max_warmup_steps": 8,
  "residual_diff_threshold": 0.12,
  "max_continuous_cached_steps": 2,
  "enable_taylorseer": true,
  "taylorseer_order": 1
}
```

请求可以通过 `parameters.enable_cache_dit` 和
`parameters.cache_dit_params` 按字段覆盖默认值，显式的 `false` 和零值均会保留。
`Fn_compute_blocks` 至少为 1，Fn 与 Bn 的和不能超过 40 层。
`max_continuous_cached_steps=0` 强制全计算，`-1` 表示不限制连续命中次数。

适配器采用 Cache-DiT 的 Pattern_2 接口。正、负 CFG 分支共享权重和首层
自注意力计算，分别维护残差及 TaylorSeer 历史。每个请求都会重置历史，
缓存决策使用 TP/SP 全局统计。各 rank 的 `Cache-DiT end` 日志包含分支名、
命中步数和实际 block 调用次数。

缓存会近似去噪器输出，选择残差阈值及 TaylorSeer 参数时需要比较代表性输入的
生成质量。验证适配逻辑时，可以开启缓存并设置
`max_continuous_cached_steps=0`，使用相同请求和 seed 与 Cache-Off 对比。
