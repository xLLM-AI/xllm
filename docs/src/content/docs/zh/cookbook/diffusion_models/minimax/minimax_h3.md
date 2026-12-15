---
title: "MiniMax-H3 部署与使用"
sidebar:
  order: 1
---

本文介绍如何在 Ascend NPU 上使用 xLLM 部署 MiniMax-H3，并通过
`/v1/video/generation` 接口生成带音频的视频。当前已验证 BF16 推理、
四卡 TP2/SP2 和八卡 TP2/SP4；使用 `fl2va` 管线，不传图像条件时执行
文生音视频（T2VA）。

## 环境准备

按照 xLLM [Ascend NPU 环境指南](/zh/hardware/ascend_npu/)
准备开发环境，并在 xLLM 仓库根目录构建和安装：

```bash
git submodule update --init --recursive
python setup.py install --device npu
```

运行服务前加载 Ascend 环境及依赖库路径，并安装 FFmpeg，确保
`ffmpeg` 和 `ffprobe` 在 `PATH` 中。启用 etcd 时，还需准备
`third_party/Mooncake/mooncake-common/etcd/go.mod` 要求的 Go 工具链。

## 权重准备

使用 `MiniMaxAI/MiniMax-H3` 根目录的 Diffusers 组件格式。
`model_index.json` 的 `_class_name` 应为 `MiniMaxH3ModularPipeline`，
其中声明的组件目录均需保留。准备好 Hugging Face 的 `hf` CLI 后，
将组件下载到自己的权重目录：

```bash
export MODEL_PATH=/path/to/MiniMax-H3

hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --local-dir "$MODEL_PATH" \
  --include model_index.json --include 'transformer/*' \
  --include 'transformer_ref/*' --include 'vae/*' --include 'audio_vae/*' \
  --include 'scheduler/*' --include 'audio_scheduler/*' --include 'processor/*' \
  --include 'text_encoder/*' --include 'tokenizer/*'
```

## 文本条件

原始提示词可通过 `xllm video` 启动 Python 视频网关。它默认在 CPU 上加载配套的
Qwen3-VL 编码器，也可用 `--encoder-device` 指定独立设备。在 H3 环境安装
`aiohttp` 和 `pydantic>=2`。

```bash
xllm video --model "$MODEL_PATH" --port 8001
```

```bash
curl http://127.0.0.1:8001/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt":"Three cats walk along a beach"}'
```

`POST /v1/videos` 创建任务。`GET /v1/videos` 列出任务，
`GET /v1/videos/{id}` 查询生命周期和进度，
`GET /v1/videos/{id}/content?index=0&wait=true` 等待并下载结果。
`DELETE /v1/videos/{id}` 取消活动任务或删除已完成记录。结果在内存保留一小时，
默认最多 64 个任务。可重复指定 `--fl2va-url`、`--ref2va-url` 配置各分区。

网关默认每帧最多 1,032,192 像素（`--max-image-area`），已保存和接收中的 MP4
共用 1024 MiB（`--result-cache-mib`）。优先淘汰最早提交的已结束任务，活动任务超出预算时生成失败。

逐步进度与步间取消要求驱动和同机网关或控制服务共享可写的 `XLLM_VIDEO_JOB_DIR`，每步增加一次跨卡同步。
跨主机时在各后端运行 `xllm video-control --host 0.0.0.0 --cert-file "$CERT" --key-file "$KEY"`，
网关指定 `--control-port 8002`，双方配置相同的 `XLLM_VIDEO_CONTROL_TOKEN`（至少 32 字符）。
WSS 校验后端主机名和证书链，私有 CA 可在网关启动前设置 `SSL_CERT_FILE`。

可用 `--encoder-device npu:0` 指定独立昇腾卡。相同条件复用 BF16 特征，默认预算
256 MiB，`--conditioning-cache-mib 0` 可关闭。多副本并行生成候选，按编号下载。
`quality` 可选 `full`（关闭 Cache-DiT）、`dynamic`（减层动态）或 `balanced`（仅 50 步）。
与显式缓存参数互斥，省略时沿用后端配置。

`GET /v1/videos/capabilities` 返回任务、副本、资源限制和请求结构。

设置 `task=fl2va` 或 `ref2va`，并按序传入包含模态和 Base64 数据的 `media_sources`。
FL2VA 接受一张或两张图像。单尾帧设置 `name=last_image`。Ref2VA 要求视觉输入，
最多接受九张图、三个视频和三段独立音频，总数不超过十二项。视频参考可设置
`use_audio=true` 复用同一文件的音轨。Ref2VA 也接受 multipart 文件上传，按序传入
`media_sources` JSON 描述及对应的 `media=@file` 字段。

直接调用同步接口 `/v1/video/generation` 时仍须提供预编码条件。
先取得配套 H3 编码器生成的特征和 token 标签，再将包含以下字段的 PyTorch
字典保存为 `conditioning.pt`。提示词、特征和标签必须来自同一次编码：

| 字段 | 类型与形状 | 说明 |
| --- | --- | --- |
| `prompt` | 字符串 | 生成该文本条件时使用的提示词 |
| `prompt_embed` | BF16 Tensor，`[1, L, 5120]` | H3 文本特征 |
| `prompt_token_tags` | INT64 Tensor，`[L]` | 编码器输出的 token 标签，取值为 `0` 或 `1` |

HTTP 请求中的 embedding 形状为 `[L, 5120]`，服务端添加 batch 维度。
token 标签放在该张量的 `parameters.prompt_token_tags.int64_tensor_param` 中。
不能用随机张量、其他模型的 embedding 或不匹配的标签代替。

## 启动服务

使用已安装的 xLLM，在四张可用 NPU 上启动服务：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/path/to/MiniMax-H3
export OMP_NUM_THREADS=8
export HCCL_BUFFSIZE=256

xllm serve \
  --nnodes=4 --backend=dit --model="$MODEL_PATH" --model_id=minimax-h3 \
  --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=4 \
  --text_encoder_tp_size=1 --dit_h3_task_type=fl2va \
  --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

八卡时，设置 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，并修改以下参数：

| 配置 | `--nnodes` | `--tp_size` | `--sp_size` | `--vae_size` |
| --- | --- | --- | --- | --- |
| 四卡 | `4` | `2` | `2` | `4` |
| 八卡 | `8` | `2` | `4` | `8` |

`--vae_size` 设置独立于 TP/SP 的 VAE 进程组大小，不计入
`TP * SP * CFG * DP` 的乘积；其值必须为正数，且能整除 `--nnodes`。
上述配置将视频空间切片分配到所有 NPU 上解码，再聚合、拼接输出；
该参数不会并行音频 VAE 解码。
VAE 保持 FP32，每张参与的 NPU 都会加载完整的视频 VAE 权重，并保存聚合后的切片；
启用前需为这些权重和解码中间张量留出显存。

设置 `--vae_size=1` 可使用本地 VAE 解码，无需更改 TP/SP 配置。
未触发空间切片或切片数小于 VAE 组大小时，各参与 rank 使用本地解码路径，
不会因增加 `--vae_size` 获得切片并行收益。

`--max_body_size` 为生成结果的内部传输预留空间，不能按压缩后 MP4 的大小设置。
标准权重有 56 个注意力头、96 个视频 patch 通道和 32 个音频通道；并行配置需满足
`heads % (TP * SP) == 0`、`video_patch_dim % TP == 0` 和
`audio_in_channels % TP == 0`。

在昇腾 910B2 上运行 Python Ref2VA 时，使用上面的四卡命令，设置
`--model_impl=python --dit_h3_task_type=ref2va`，保留 TP2/SP2/VAE4，
并关闭 Laser、稀疏注意力和 VAE 解码器分区。使用稠密注意力时保持 RainFusion 关闭，
如需启用，请参阅[英文版 Ref2VA RainFusion 指南](/en/cookbook/diffusion_models/minimax/minimax_h3/#ref2va-rainfusion)。

## 离线 W8A8 权重

昇腾上的 Python MiniMax-H3 可以加载 INT8 DiT 权重和逐输出通道的 FP32 scale。
在仓库根目录使用 CPU PyTorch 和 safetensors 导出 Diffusers checkpoint：

```bash
python tools/quantize_minimax_h3.py \
  --input-dir /path/to/MiniMax-H3 \
  --output-dir /path/to/MiniMax-H3-W8A8 \
  --component transformer
```

Ref2VA 使用 `--component transformer_ref`。同时传入两个组件选项可一次导出
两套 transformer。导出目录通过符号链接复用原模型的其他组件目录，部署时
需要保留原模型目录。

沿用上面的服务命令和并行配置，指定 `--model_impl=python`、
`--model=/path/to/MiniMax-H3-W8A8` 以及对应的任务。加载器根据所选
transformer 的 `quant_model_description.json` 启用离线 W8A8。使用离线
checkpoint 时设置 `--dit_online_quantization=none`。推理时逐 token 动态
量化激活，W8A8 投影输出为 BF16。

## Laser Attention

在 Ascend NPU 上启用 Laser 时，将上述服务启动参数改为
`--dit_laser_attention_enabled=true`，默认值为 `false`。继续使用本文说明的
checkpoint、文本条件、请求字段及并行配置；启用 Laser 不会运行文本编码器。

Python 路径设置 `--model_impl=python --dit_laser_attention_enabled=true`。
FL2VA 在四卡或八卡上接受满足 `TP * SP = --nnodes` 的 TP/SP 分解，要求
CFG1、DP1 和 `--vae_size=--nnodes`，checkpoint 维度仍须满足上文的整除条件。
Worker 从同一版本的 xllm-kernel 加载 Laser Attention。

| 卡数 | `--tp_size` | `--sp_size` | `--vae_size` |
| --- | --- | --- | --- |
| 四卡 | `2` | `2` | `4` |
| 四卡 | `4` | `1` | `4` |
| 八卡 | `2` | `4` | `8` |
| 八卡 | `4` | `2` | `8` |
| 八卡 | `8` | `1` | `8` |

TP1 在每张 NPU 上保留完整 Transformer；标准 BF16 权重本身约占 61.7 GiB，
还需为 VAE 和激活预留 HBM。

H3 对有效长度至少为 2,048、head dimension 不超过 128 的 self-attention
选择 Laser，短序列使用现有 dense attention 算子。H3 会排除 SP padding，
Laser 自行处理序列长度与 head dimension 的对齐；用户无需额外补齐输入或
缩放输入数值范围。

该选项提供 dense、非因果注意力，不增加外部 attention mask、dropout 或
GQA 支持。下述模型和请求限制仍然适用。

### MindIE-SD 后端

使用本仓库 A2/A3 Dockerfile 构建的镜像已包含 MindIE-SD 3.3.1。
Python 路径启用 Laser 后默认使用 MindIE-SD，无需通过环境变量指定后端。

Python launcher 和离线 API 会在 NPU 初始化前导入 SDK，确保 CANN 注册其自定义算子。
如果应用自行初始化 NPU，请先导入 `mindiesd`，再调用 `torch.npu.set_device`
或 `torch.npu.init`。

该后端在内部处理 SDK 的 FP16 工作区范围保护，用户保持原始模型输入和 attention scale。

保持 `--model_impl=python --dit_laser_attention_enabled=true`。该设置通过 SDK
的 manual 模式选择 BNSD 布局的 Laser，不受 `MINDIE_SD_FA_TYPE` 影响；
短序列和硬件平台的分派由 SDK 处理。原 Ascend-C 后端仍可选，
在启动 xLLM 或导入其 native extension 前设置
`XLLM_KERNEL_OVERRIDE_LASER_ATTENTION=ascendc` 即可选择；执行错误直接向上传递。

MindIE-SD 3.3.1 在 910B 上的 Laser 路径将 V 转为 FP16，attention 输出保持
query 的 dtype，中间精度与原 Ascend-C 后端不同。输出头和视频 VAE 的精度独立设置；
需要 FP32 视频 VAE 解码时保持 `--dit_minimax_h3_video_vae_fp16=false`。

## 生成音视频

在包含 `conditioning.pt` 的目录执行下面的请求。客户端需要安装 PyTorch，
用于读取文本条件；HTTP 和 Base64 处理使用 Python 标准库。

```bash
python - <<'PY'
import base64
import json
import urllib.request
from pathlib import Path

import torch

conditioning = torch.load("conditioning.pt", map_location="cpu", weights_only=True)
embedding = conditioning["prompt_embed"].squeeze(0).float().contiguous()
payload = {
    "model": "minimax-h3",
    "input": {
        "prompt": conditioning["prompt"],
        "prompt_embed": {
            "name": "prompt_embed",
            "datatype": "FP32",
            "shape": list(embedding.shape),
            "contents": {"fp32_contents": embedding.flatten().tolist()},
            "parameters": {"prompt_token_tags": {"int64_tensor_param": conditioning["prompt_token_tags"].tolist()}},
        },
    },
    "parameters": {
        "size": "1344*768",
        "num_inference_steps": 50,
        "seed": 42,
        "num_frames": 124,
        "fps": 24,
        "sampling_rate": 32000,
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
        "num_videos_per_prompt": 1,
        "output_type": "base64",
    },
}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/video/generation",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=3600) as response:
    result = json.load(response)
video = result["output"]["results"][0]["video"]["base64"]
Path("output.mp4").write_bytes(base64.b64decode(video, validate=True))
PY
```

结果保存在 `output.mp4`，包含视频和 32 kHz 双声道音频。可用以下命令检查媒体信息：

```bash
ffprobe -v error -show_entries \
  stream=codec_type,width,height,nb_frames,r_frame_rate,sample_rate,channels \
  -of json output.mp4
```

使用 FL2VA 关键帧时，在 `input.media_sources` 中先传首帧，可再传一张尾帧。
默认使用 `image`，单尾帧设置 `name=last_image`、`modality=image`。使用 Base64 传输时，将
`type` 设为 `base64`，并将编码后的图像数据填入 `base64` 字段。
生成 prompt embedding 和 token tags 时，使用同一组图片和顺序。
`--model_impl=python` 支持相同的请求格式。各 TP 组的主 rank 启动时将视频编码器权重
保存在主存，在首个关键帧请求时移入 NPU，后续请求复用驻留的编码器。

同步接口仅支持 batch 1 和 `num_videos_per_prompt=1`。使用 `num_frames` 时按模型对齐到
5～15 秒，上述请求生成 1344×768、124 帧、24 FPS 的音视频。Python 后端也可单独传
`seconds`（24 FPS 下 4～15 秒），按指定时长裁剪音视频。
其他任务、权重格式、精度和并行布局需单独验证。

## Python eager Cache-DiT

Python TP 默认每卡保留一套 AdaLN 投影表，供 50 步请求复用。
设置 `--dit_minimax_h3_adaln_cache_steps=0` 可关闭。

Python TP 可用 `--dit_minimax_h3_adaln_cache_steps=50` 跨请求复用 50 步的 AdaLN 投影，
默认值 0 关闭复用。每卡额外保留一套调制表。

TP 大于 1 且关闭 Cache-DiT 时，权重驻留的 Python eager 路径先计算各层本地 AdaLN 投影，
再在每次 denoiser 调用中合并为一次 gather，保持 FP32 SiLU 和 BF16 调制的运算顺序。
TP 大于 1 且开启 Cache-DiT 时，首尾层的 AdaLN 默认合并为一次 gather，仅在执行中间层时再做一次 gather。

`--model_impl=python` 可启用 Cache-DiT 1.5.1，T2VA 支持上表中的 Python FL2VA 配置。
Ref2VA 支持 4、8 或 16 张昇腾 A3 NPU，分别使用 TP2/SP2/VAE4、TP2/SP4/VAE8 和
TP2/SP8/VAE16。A2/A3 Docker 镜像构建时安装此依赖，版本由 `CACHE_DIT_VERSION`
构建参数控制。

保持 `--enable_graph=false --enable_rolling_load=false`。
Cache-DiT 是近似计算：命中时使用缓存残差或 Taylor 外推替代中间 blocks。
音视频质量需要独立评估。

在 Python 服务启动命令中增加
`--enable_cache_dit=true --cache_dit_config=/path/to/cache_dit.json`。
JSON 文件接受以下七个字段，示例使用 H3 显式对照配置：

```json
{
  "Fn_compute_blocks": 2,
  "Bn_compute_blocks": 1,
  "max_warmup_steps": 4,
  "residual_diff_threshold": 0.4,
  "max_continuous_cached_steps": 4,
  "enable_taylorseer": true,
  "taylorseer_order": 2
}
```

未提供文件时默认值为 Fn=1、Bn=0、warmup=4、threshold=0.24、连续命中上限=3、
TaylorSeer=false、order=1。每次请求可通过 `parameters.enable_cache_dit` 开关，
并使用 `parameters.cache_dit_params` 中显式出现的字段覆盖服务配置。
显式 `false` 会关闭服务默认开启的缓存，`0` 和 `-1` 原样保留。
动态模式下，连续命中上限 `0` 禁止缓存命中，`-1` 不限制；未知字段会报错。
Cache-DiT 1.5.1 开启时要求 Fn >= 1、Bn >= 0，且和不能超过 Transformer 的 block 数量。

在上述示例中设 `Fn_compute_blocks=1`、`Bn_compute_blocks=0`，命中时只执行首层。
50 步均衡方案还需设置 `"static_step_mask": "11110000100001000001000001000000100000010000010000"`。
掩码以 1 开头，每步一位，1 全算、0 复用，取代动态阈值和连续命中上限。默认空串使用动态策略。
两种方案都可能影响画面和音频质量。

每个请求从空的残差、导数和步计数开始。缓存步数取实际 scheduler 布局数量，
一个视频/音频双 timestep 布局仍只算一步。各 rank 日志记录有效配置、全算步与命中步、
残差差异和实际 block 调用数。TP/SP 命中决策通过现有 xLLM C++ 通信组归约保持一致。

服务端和 worker 需要使用同一构建版本。
