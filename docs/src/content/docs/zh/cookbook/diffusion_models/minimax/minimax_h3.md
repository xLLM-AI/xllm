---
title: "MiniMax-H3 部署与使用"
sidebar:
  order: 1
---

在单台 Ascend 910B2 上用 Python eager 管线生成带双声道音频的 MP4。
本例使用 BF16 主干、MindIE-SD Laser Attention、FP16 视频 VAE 和 Cache-DiT。
选择 `fl2va` 而不传首尾帧，即为文生音视频（T2VA）。**需要预先编码的文本条件**，不能只发送提示词。

## 选择并行配置

建议从**四卡 TP4/SP1** 或**八卡 TP8/SP1** 开始。八卡 TP8/SP1 比平均延迟最低的
TP2/SP4 多用 0.186 秒，但单卡最高采样显存少 18.8 GiB。人工检查卧室场景（seed 1101）时，
三组八卡结果中只有 TP8/SP1 按提示词生成了三只猫。这个结果只代表一个提示词和一个种子，
不能据此判断整体质量。选择配置前，请用自己的提示词检查生成结果。

| 卡数 | TP | SP | VAE | 平均延迟（秒） | 单卡最高采样 HBM（MiB） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 1 | 4 | **63.667** | 33,743 |
| 4 | 2 | 2 | 4 | 69.773 | 47,030 |
| 8 | 2 | 4 | 8 | **36.390** | 49,604 |
| 8 | 8 | 1 | 8 | 36.576 | 30,331 |
| 8 | 4 | 2 | 8 | 38.014 | 35,177 |

在 xLLM `1696e73e2`、CANN 9.3.0.P256 上，按下文的 50 步配置生成 1344×768、124 帧、24 FPS 的视频。
每组先用 4 步请求预热，再串行测卧室、小提琴、溪流三个场景各一次，取算术平均。
计时从本机发送 HTTP 请求到完整读回响应，不含文本编码、客户端解码和写盘。
HBM 约每 2 秒采样一次。从四卡 TP4/SP1 到八卡 TP8/SP1 加速 1.74 倍，扩卡效率 87.0%。
若只比较平均延迟最低的两组，则加速 1.75 倍，扩卡效率 87.5%。
这些是单次观测，不能据此判定微小差异可重复。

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

当前 H3 管线要求调用方提供与模型配套的文本编码器生成的文本条件，
不会仅根据 `input.prompt` 自动执行文本编码。xLLM 当前不提供 H3 文本编码的
预处理命令；以下请求从已有编码器输出开始，不能直接仅用原始文本运行。
先取得配套 H3 编码器生成的特征和 token 标签，再将包含以下字段的 PyTorch
字典保存为 `conditioning.pt`。提示词、特征和标签必须来自同一次编码：

| 字段 | 类型与形状 | 说明 |
| --- | --- | --- |
| `prompt` | 字符串 | 生成该文本条件时使用的提示词 |
| `prompt_embed` | BF16 Tensor，`[1, L, 5120]` | H3 文本特征 |
| `prompt_token_tags` | INT64 Tensor，`[L]` | T2VA 使用文本标签 `1`；Ref2VA 可包含视频标签 `0` 和文本标签 `1` |

HTTP 请求中的 embedding 形状为 `[L, 5120]`，服务端添加 batch 维度。
token 标签放在该张量的 `parameters.prompt_token_tags.int64_tensor_param` 中。
不能用随机张量、其他模型的 embedding 或不匹配的标签代替。

## 启动服务

在同一终端中保留上面的 `MODEL_PATH`，选择以下**一组**变量。卡号按实际空闲设备调整。

四卡 TP4/SP1：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
N=4 TP=4 SP=1
```

八卡 TP8/SP1（如需复现实测最低平均延迟，改用 `TP=2 SP=4`）：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
N=8 TP=8 SP=1
```

确保已安装 Cache-DiT 1.5.1 和 MindIE-SD，并为每个 worker 预留 16 MiB 输入和 640 MiB 输出共享内存。
在同一终端启动服务：

```bash
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export XLLM_KERNEL_OVERRIDE_LASER_ATTENTION=mindiesd

xllm serve \
  --nnodes="$N" --backend=dit --model="$MODEL_PATH" --model_id=minimax-h3 \
  --model_impl=python --dit_h3_task_type=fl2va \
  --tp_size="$TP" --sp_size="$SP" --cfg_size=1 \
  --vae_size="$N" --text_encoder_tp_size="$N" \
  --max_seqs_per_batch=1 --enable_rolling_load=false --enable_graph=false \
  --enable_shm=true --input_shm_size=16 --output_shm_size=640 \
  --dit_online_quantization=none --dit_minimax_h3_video_vae_fp16=true \
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=false \
  --dit_sp_communication_overlap=true --enable_cache_dit=true \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

## 生成音视频

在包含 `conditioning.pt` 的目录执行下面的请求。客户端需要安装 PyTorch，
用于读取文本条件；HTTP 和 Base64 处理使用 Python 标准库。

首次请求包含初始化开销。复现预热时先用 seed 1100 对应的条件，设 `num_inference_steps=4`、`seed=1100`，
删除 `static_step_mask`。丢弃该次耗时，再恢复下面的 50 步配置，为每个场景替换条件文件和 seed。

```bash
python - <<'PY'
import base64
import json
import time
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
        "seed": 1101,
        "num_frames": 124,
        "fps": 24,
        "sampling_rate": 32000,
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
        "num_videos_per_prompt": 1,
        "output_type": "base64",
        "enable_cache_dit": True,
        "cache_dit_params": {
            "Fn_compute_blocks": 1,
            "Bn_compute_blocks": 0,
            "max_warmup_steps": 4,
            "residual_diff_threshold": 0.4,
            "max_continuous_cached_steps": 4,
            "enable_taylorseer": True,
            "taylorseer_order": 2,
            "static_step_mask": "11110000100001000001000001000000100000010000010000",
        },
    },
}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/video/generation",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.perf_counter()
with urllib.request.urlopen(request, timeout=3600) as response:
    body = response.read()
print(f"Backend latency: {time.perf_counter() - start:.3f} s")
result = json.loads(body)
video = result["output"]["results"][0]["video"]["base64"]
Path("output.mp4").write_bytes(base64.b64decode(video, validate=True))
PY
```

结果保存在 `output.mp4`，包含视频和 32 kHz 双声道音频。可用以下命令检查媒体信息：

```bash
ffprobe -v error -show_entries \
  stream=codec_type,width,height,nb_frames,r_frame_rate,sample_rate,channels \
  -of json output.mp4
ffmpeg -v error -xerror -i output.mp4 -map 0:v -map 0:a -f null -
```

### 首尾帧条件

使用 FL2VA 关键帧时，在 `input.media_sources` 中先传首帧，可再传一张尾帧。
每项的 `name` 和 `modality` 都设为 `image`。使用 Base64 传输时，将
`type` 设为 `base64`，并将编码后的图像数据填入 `base64` 字段。
生成 prompt embedding 和 token tags 时，使用同一组图片和顺序。
`--model_impl=python` 支持相同的请求格式。各 TP 组的主 rank 启动时将视频编码器权重
保存在主存，在首个关键帧请求时移入 NPU，后续请求复用驻留的编码器。

当前服务仅支持 batch 1 和 `num_videos_per_prompt=1`。分辨率和帧数会按模型要求
对齐，对齐后时长需在 5～15 秒之间；上述请求生成 1344×768、124 帧、24 FPS 的音视频。
其他任务、权重格式、精度和并行布局需单独验证。

## Python eager Cache-DiT

上面的 Reduced Balanced 掩码只适用于 50 步。检查各 rank 的 `Cache-DiT end` 日志：
第 0、1、2、3、8、13、19、25、32、39、45 步执行全部 50 层，其他 39 步仅执行首层，
合计每个 rank 调用 589 次。改变步数时移除掩码或提供等长的新掩码。
对照测试可将请求的 `enable_cache_dit` 设为 `false`，并移除 `cache_dit_params`。

TP 大于 1 且关闭 Cache-DiT 时，权重驻留的 Python eager 路径先计算各层本地 AdaLN 投影，
再在每次 denoiser 调用中合并为一次 gather，保持 FP32 SiLU 和 BF16 调制的运算顺序。
TP 大于 1 且开启 Cache-DiT 时，首尾层的 AdaLN 默认合并为一次 gather，仅在执行中间层时再做一次 gather。

`--model_impl=python` 可启用 Cache-DiT 1.5.1，T2VA 支持上表中的 Python FL2VA 配置。
Ref2VA 支持下文的 910B2 配置，以及 4、8 或 16 张昇腾 A3 NPU，分别使用 TP2/SP2/VAE4、TP2/SP4/VAE8 和
TP2/SP8/VAE16。A2/A3 Docker 镜像构建时安装此依赖，版本由 `CACHE_DIT_VERSION`
构建参数控制。

保持 `--enable_graph=false --enable_rolling_load=false`。
Cache-DiT 是近似计算：命中时使用缓存残差或 Taylor 外推替代中间 blocks。
音视频质量需要独立评估。

要试用下面的动态策略，在启动命令中增加 `--cache_dit_config=/path/to/cache_dit.json`，
并移除请求中的 `cache_dit_params`，以免覆盖文件设置：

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

请求中的静态掩码以 1 开头，每步一位，1 全算、0 复用，取代动态阈值和连续命中上限。默认空串使用动态策略。
两种方案都可能影响画面和音频质量。

每个请求从空的残差、导数和步计数开始。缓存步数取实际 scheduler 布局数量，
一个视频/音频双 timestep 布局仍只算一步。各 rank 日志记录有效配置、全算步与命中步、
残差差异和实际 block 调用数。TP/SP 命中决策通过现有 xLLM C++ 通信组归约保持一致。

服务端和 worker 需要使用同一构建版本。

## 并行与精度

本例中 `TP × SP = N`，CFG 和 DP 均为 1，视频 VAE 使用全部 N 张卡。
VAE 组不计入并行度乘积。各卡加载完整视频 VAE 权重，并行解码空间切片后聚合拼接；
音频 VAE 不参与切片。无需切片或切片少于参与卡数时使用本地解码。
如需默认 FP32 视频解码，设 `--dit_minimax_h3_video_vae_fp16=false`。
使用 FP16 时保持 `--dit_minimax_h3_vae_decoder_partition=false`。

`--max_body_size` 为生成结果的内部传输预留空间，不能按压缩后 MP4 的大小设置。
标准权重有 56 个注意力头、96 个视频 patch 通道和 32 个音频通道；并行配置需满足
`heads % (TP * SP) == 0`、`video_patch_dim % TP == 0` 和
`audio_in_channels % TP == 0`。

## Laser Attention

本例显式启用 Laser。使用与 xLLM 匹配的 xllm-kernel。

在四卡 Ascend 910B 上，如需尝试按 token 切分前馈网络计算，使用 TP4/SP1/VAE4，
启动前设置 `HCCL_DETERMINISTIC=true`。使用标准权重且 Triton-Ascend 和 TorchNPU
融合通信算子可用时，该路径适用于补齐后行数为 8,192 到 65,536 的序列。

TP1 在每张 NPU 上保留完整 Transformer；标准 BF16 权重本身约占 61.7 GiB，
还需为 VAE 和激活预留 HBM。

H3 对有效长度至少为 2,048、head dimension 不超过 128 的 self-attention
选择 Laser，短序列使用现有 dense attention 算子。H3 会排除 SP padding，
Laser 自行处理序列长度与 head dimension 的对齐；用户无需额外补齐输入或
缩放输入数值范围。

该选项提供 dense、非因果注意力，不增加外部 attention mask、dropout 或
GQA 支持。上文的模型和请求限制仍然适用。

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

## Ref2VA RainFusion

切换到 Ref2VA 时，不要直接沿用文生音视频的加速参数。使用 BF16 权重，保留 `transformer_ref`，
安装与 Python 环境匹配的 torch_npu 和 TileLang，并确认 `bisheng` 在 `PATH` 中。
910B2 四卡使用 TP2/SP2，八卡使用 TP2/SP4、TP4/SP2 或 TP8/SP1；A3 十六卡使用 TP2/SP8。
VAE 使用全部卡。将启动命令改为 `--dit_h3_task_type=ref2va`、`--dit_laser_attention_enabled=false`、
`--dit_minimax_h3_video_vae_fp16=false`，保持稀疏注意力和 VAE 解码器分区关闭。
设置 `--dit_minimax_h3_rainfusion_enabled=true` 启用 RainFusion，关闭则使用稠密注意力。
先关闭服务和请求中的 Cache-DiT 并移除缓存参数，单独验证参考输入。

按同一顺序编码并在 `input.media_sources` 中发送参考素材，最多九张图片、一个视频和一段独立音频。例如：

```json
{"type": "base64", "modality": "image", "base64": "<base64-encoded image bytes>"}
```

视频和音频的 `modality` 分别为 `video`、`audio`。图片和视频宽高比须在 1:4 到 4:1 之间，视频帧率须为有限正数。
50 步请求满足形状限制时，RainFusion 在从 0 开始的第 8 至 35 步使用稀疏注意力。
其他步数或不支持的形状回退到稠密注意力，查看 `MINIMAX_H3_RF_ADMISSION` 日志确认。
