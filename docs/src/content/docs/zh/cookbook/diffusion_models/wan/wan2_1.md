---
title: "Wan2.1"
description: "Wan2.1-I2V-14B 的 Python 组图"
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
  --nnodes=4 --model="$MODEL_PATH" --model_id=wan21-i2v \
  --model_impl=python --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=1 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false \
  --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

Wan2.1 I2V 需设置 `--model_impl=python` 并使用 eager 执行模式。
TP 切分注意力和 FFN 权重，SP 切分视频 token。`TP * SP` 必须整除
40 个注意力头，TP 必须整除 FFN 宽度。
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

设置 `--dit_laser_attention_enabled=true` 可启用 MindIE-SD Laser Attention。
本仓库 A2/A3 Docker 镜像包含 MindIE-SD 3.3.1。未安装 SDK 时，请保持
`--dit_laser_attention_enabled=false`。

Laser 用于有效长度至少为 2,048 的视频 self-attention，MindIE-SD 会进一步按
输入形状选择其支持的算子。文本和 CLIP 图像 cross-attention、短序列继续使用
`npu_fusion_attention`。SP padding 在 attention 前移除，计算后恢复；后端负责
算子内部的维度对齐及数值范围处理，无需手动 padding 或缩放。

Laser 可与下文的 Cache-DiT 组合使用。保持 `--enable_graph=false` 和
`--enable_rolling_load=false`。xLLM 会在 NPU 初始化前配置 MindIE-SD
算子路径。自行初始化 NPU 的应用需要先执行 `import mindiesd`。

### Ascend 910B2 上的融合预处理

请使用未量化的 BF16 权重、MindIE-SD 3.3.4 和 `triton-ascend`。将
`ASCEND_RT_VISIBLE_DEVICES` 设为所选设备的编号，并按下表替换[启动命令](#启动配置)中的对应参数。

| 卡数 | 启动参数 |
|---|---|
| 4 | `--nnodes=4 --tp_size=1 --sp_size=4 --dit_laser_attention_enabled=true` |
| 8 | `--nnodes=8 --tp_size=1 --sp_size=8 --dit_laser_attention_enabled=true` |

在上述配置下，如果 MindIE-SD 插件未注册 `torch.ops.mindiesd.la`，服务会启动失败。
该算子可用时，使用 MindIE-SD 3.3.1 或未安装 `triton-ascend` 的环境会采用常规预处理。

启动日志中的 `wan_packing=True` 表示融合预处理可用。首次使用时 Triton 会编译内核。
融合预处理适用于单条视频，有效长度为 4,096 至 219,600 个 token，每个 rank 有 5 或
10 个注意力头，每头 128 维。服务端会检查 Q、K、V 是否形状一致且按 BSND 顺序连续存储为 BF16。
未满足这些输入条件的 Laser 调用使用常规预处理。按[请求约定](#请求约定)提交提示词和一张完整图像即可。

## MindIE-SD RainFusion

在 Ascend 910B2 上使用 Python Wan2.1 I2V 时，请安装提供
`mindiesd.sparse_attention` 且支持 `rf_v3` 的 MindIE-SD 版本。
将上方 `xllm serve` 命令中包含两个注意力开关的那一行替换为以下三行，
保留最后一行末尾的 `\`，以便接续 `--master_node_addr`。

```bash
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=true \
  --dit_sparse_attention_version=sparse_attention \
  --dit_sparse_attention_sparse_start_step=12 --dit_sparse_attention_sparsity=0.8 \
```

此配置在前 12 个去噪步骤使用 Laser，从第 13 步起对符合条件的 BF16 视频
自注意力使用 RainFusion v3。起始步索引从 0 开始，Cache-DiT 命中的步骤也计入。
`sparse_attention` 对应 `rf_v3`，默认值 `rain_fusion` 对应 `rf_v2`。
保持 `--dit_sparse_attention_pool_size=128` 和
`--dit_sparse_attention_mask_refresh_steps=1`。

目标稀疏率的取值范围为 `[0, 1)`。当稀疏率为 0、有效视频 token 少于 4,096 个，
或空间 patch 网格的高度或宽度小于 8 时，视频自注意力使用稠密注意力。
文本和图像交叉注意力始终使用稠密注意力。请求格式见下文，服务端负责图像预处理和
视频 token 排序。

## 请求约定

`POST /v1/video/generation` 使用现有视频生成协议。

- 将 `model` 设为服务端的 `--model_id`（上例为 `wan21-i2v`）。服务端编码
  `input.prompt` 和可选的 `input.negative_prompt`。
- `input.media_sources` 必须包含且仅包含一个 Base64 或 binary 图像来源，
  设置 `name="image"` 和 `modality="image"`。
- 可选的 `input.prompt_embed` 和 `input.negative_prompt_embed` 接受形状为
  `[512, 4096]` 的 UMT5 浮点特征，文本 token 补零至 512 个。服务端添加 batch 维度。
- 设置 `parameters.max_sequence_length=512` 和 `parameters.num_videos_per_prompt=1`。
  `num_frames`、`num_inference_steps` 和 `flow_shift` 必须为正数，`guidance_scale`
  必须为有限值。建议使用 `num_frames=81`、`fps=16`、`num_inference_steps=50`、
  `guidance_scale=5.0` 和 `seed=42`。720P 使用 `size="1280*720"`、`flow_shift=5.0`，
  480P 使用 `size="832*480"`、`flow_shift=3.0`。

宽高必须为正的 16 的倍数，帧数按 `floor(num_frames / 4) * 4 + 1`
对齐。`flow_shift` 使用请求值，未指定时遵循 xLLM 的默认值 1.0。
输出沿用原有 MP4 编码和 Base64/binary 返回协议；此模型不生成音频。


## ComfyUI Server Mode

按上文启动服务，在 ComfyUI 所在机器上[安装 xLLM 节点](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui#install)。
将 **Load Image** 和 **xLLM Server**（`http://127.0.0.1:8000`，`wan21-i2v`）
接入 **xLLM Wan2.1 Image to Video**，填写提示词，将 `VIDEO` 接到 **Save Video**。
服务端完成文本、首帧编码和视频生成，客户端无需加载权重。

使用 [720P API 工作流](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/apps/comfyui/workflows/wan21_i2v_api.json)
时，将首帧保存为 `ComfyUI/input/input.jpg`。480P 权重请将宽高改为 832×480，`flow_shift` 改为 3.0。

## 静态交叉注意力 KV 复用

Wan2.1 I2V 默认在同一请求的去噪步骤间复用文本和图像 KV（`XLLM_WAN21_REUSE_CONDITION_KV` 未设置或为 `1`）。
CFG 正负分支共享图像 KV，分别保存文本 KV。保留各层 KV 可能提高去噪阶段的显存峰值。
如需回退到每步重新投影，请在启动或重启服务前设置 `XLLM_WAN21_REUSE_CONDITION_KV=0`。
启用 Cache-DiT 的请求默认不复用 KV。如需在 Cache-DiT 实际执行的层上复用 KV，
请在启动服务前设置 `XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV=1`，
同时保持 `XLLM_WAN21_REUSE_CONDITION_KV` 未设置或为 `1`。
此开关不会启用 Cache-DiT，也不会改变跳步策略。KV 仅在单次去噪阶段内复用，
不会跨请求保留。双专家管线仍不使用此优化。TP > 1 时，所有 TP/SP 秩在启动时
必须对启用和禁用 Cache-DiT 两种情况下的实际 KV 复用策略达成一致。

## FFN 下投影融合

实验性融合路径**不保证逐位等价**。此前 TP2/SP2 的 512×320、9 帧对照在加偏置前就出现
BF16 差异，并改变了解码后的画面。请按实际场景验片。启动检查只确认全组就绪，
不保证数值等价。要使用原路径，请保持 `XLLM_WAN21_FFN_MMAR` 默认未设置，若已开启则取消设置并重启所有进程。

评估时，启动前在所有进程设置 `XLLM_WAN21_FFN_MMAR=1`，可请求在原生 NPU
张量并行组（TP > 1）内融合 Wan FFN 下投影矩阵乘和 SUM。
算子使用实际的本地 token 数和类型一致的 ND FP16 或 BF16 操作数，原有模型、并行和后端约束仍然适用。
启用 Cache-DiT、双专家或其他注意力实现时，只有实际执行的块参与融合。在线 W8A8
保留 BF16 下投影，序列化的量化投影沿用原实现。

即使关闭融合，TP > 1 的 NPU 进程在构造流水线和加载每个 Transformer 时仍各按 TP、SP
顺序汇集一次配置，不逐层投票。开关不一致、缺少通信组名或算子不可用时全组使用普通路径。
各秩模型或注意力配置不一致时拒绝启动，算子执行失败时不在单秩重试。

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
