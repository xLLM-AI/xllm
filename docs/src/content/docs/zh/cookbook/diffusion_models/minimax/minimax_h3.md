---
title: "MiniMax-H3"
sidebar:
  order: 1
---

本文介绍如何在单机 4 卡或 8 卡 Ascend 910B2 上，使用 xLLM 的 Python 组图路径部署 MiniMax-H3，实现文生音视频（T2VA）。

## 模型和依赖

按 [Ascend NPU 环境指南](/zh/hardware/ascend_npu/) 安装 xLLM，准备 PyTorch、
`torch_npu`、Diffusers 0.43.0、MindIE-SD、`cache-dit==1.5.1` 和 FFmpeg。
使用 `MiniMaxAI/MiniMax-H3` 的 Diffusers 权重，保留 `model_index.json` 声明的组件目录：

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

## 启动配置

以下为单机 4 卡 TP4/SP1 的启动配置。使用 8 卡 TP8/SP1 时，将
`ASCEND_RT_VISIBLE_DEVICES` 改为 `0,1,2,3,4,5,6,7`，并将第二行改为 `N=8 TP=8 SP=1`。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
N=4 TP=4 SP=1
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --nnodes="$N" --model="$MODEL_PATH" --model_id=minimax-h3 \
  --model_impl=python --dit_minimax_h3_task_type=fl2va \
  --tp_size="$TP" --sp_size="$SP" --cfg_size=1 \
  --vae_size="$N" --text_encoder_tp_size="$N" \
  --max_seqs_per_batch=1 --enable_rolling_load=false --enable_graph=false \
  --enable_shm=true --input_shm_size=16 --output_shm_size=640 \
  --dit_online_quantization=none --dit_vae_decode_dtype=fp16 \
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=false \
  --dit_sp_communication_overlap=true --enable_cache_dit=true \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

- `fl2va` 不传首尾帧时执行 T2VA。每个 worker 需要 16 MiB 输入和 640 MiB 输出共享内存。
- 保持 `TP × SP = N`、CFG1、DP1。4 卡也可用 TP2/SP2，8 卡也可用 TP2/SP4 或 TP4/SP2。
- `--vae_size` 必须等于 `--nnodes`。视频空间切片数足够时，各卡并行解码，
  否则由主进程本地解码。音频始终由主进程解码。
- BF16 主干使用 MindIE-SD Laser Attention。视频 VAE 解码默认使用 `--dit_vae_decode_dtype=fp32`。
  示例在 NPU 上使用 `fp16` autocast，要求 `--dit_minimax_h3_vae_decoder_partition=false`。
  音频解码使用 FP32。

## ComfyUI Server Mode

按上方的[启动配置](#启动配置)运行 xLLM。ComfyUI 将文本条件发送到
`/v1/video/generation`，由 Ascend 服务端完成扩散推理和音视频解码。
服务端可省略 `--dit_video_encoder_device`，ComfyUI 客户端无需安装 xLLM。

### 安装节点

使用支持 V3 节点 API、原生 `VIDEO` 类型和 MiniMax-H3 文本编码的 ComfyUI。在 ComfyUI 所在机器的
xLLM 仓库根目录运行以下命令，安装[自定义节点](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui)并检查服务是否可用。

```bash
export COMFYUI_DIR=/path/to/ComfyUI
cp -R xllm-omni/apps/comfyui/xllm_nodes "$COMFYUI_DIR/custom_nodes/"
curl -fsS http://127.0.0.1:8000/health
```

上方示例中的 xLLM 仅监听本机地址。如果 ComfyUI 在另一台机器上运行，
请将服务端的 8000 端口转发到 ComfyUI 所在机器，或使用该机器可访问的 xLLM 地址。

### 运行工作流

选择以下任一输入方式，放置好对应文件后重启 ComfyUI。

- **输入提示词**时，将 [MiniMax-H3 视频文本编码器](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors)
  保存为 `ComfyUI/models/text_encoders/minimax_h3_text_encoder.safetensors`。
  将 **Load CLIP** 的 `type` 设为 `minimax`，连接到 **xLLM MiniMax-H3 Text Encode**
  并输入提示词。示例使用 CPU 编码。若保留其他文件名，请同步修改工作流的 `clip_name`。
- **加载已有条件**时，将可信的 [conditioning.pt](#请求约定) 放入 `ComfyUI/input/`，
  在 **xLLM MiniMax-H3 Conditioning Loader** 中选择该文件。此方式无需在本地加载文本编码器。

在 **xLLM Server** 中将 `base_url` 设为 `http://127.0.0.1:8000`，地址末尾省略 `/v1`。
将 `model` 设为服务端的 `--model_id`（本例为 `minimax-h3`）。
将服务节点和文本条件连接到 **xLLM Generate MiniMax-H3**，
再将其 `VIDEO` 输出连接到 **Save Video**。

也可以跳过手动连线，用 `jq` 和 `curl` 将 API 工作流直接提交给 ComfyUI。
使用已有条件时，设置 `WORKFLOW=minimax_h3_conditioning_api.json`。
若服务地址或模型 ID 与示例不同，请先修改 JSON 中的 `base_url` 或 `model`。

```bash
WORKFLOW=minimax_h3_text_to_video_api.json
jq '{prompt: .}' "xllm-omni/apps/comfyui/workflows/$WORKFLOW" |
  curl -fsS http://127.0.0.1:8188/api/prompt \
    -H 'Content-Type: application/json' --data-binary @-
```

用返回的 `prompt_id` 在 ComfyUI 上通过 `GET /api/history/{prompt_id}` 查询执行结果。
示例将 MP4 保存到 `ComfyUI/output/video/`，视频为 1344×768、124 帧、24 FPS，
音频为 32 kHz 双声道。更换 seed 可重新生成。中断 ComfyUI 会停止客户端等待，
服务端可能继续完成当前生成任务。

## 使用原始提示词生成视频

如需直接传入提示词，安装 `pydantic>=2`，在[启动命令](#启动配置)中添加 `--dit_video_encoder_device=cpu`，
由主节点加载 Qwen3-VL 编码器。也可将 `cpu` 换为独立设备。

```bash
curl http://127.0.0.1:8000/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt":"Three cats walk along a beach"}'
```

`POST /v1/videos` 创建异步任务。`GET /v1/videos` 列出任务，
`GET /v1/videos/{id}` 查询生命周期和进度，
`GET /v1/videos/{id}/content?index=0&wait=true` 等待并下载结果。
`DELETE /v1/videos/{id}` 请求取消或删除已结束的任务。运行中的任务在去噪第 0、1、3 步、每隔 4 至 8 步（取决于总步数和卡数）以及解码前检查取消状态。
结果最多保留一小时，达到 64 个任务或 1 GiB MP4
上限时提前淘汰。任务需匹配部署的 `--dit_minimax_h3_task_type`。原始提示词接口默认每帧最多
1,032,192 像素（`--dit_generation_image_area_max`）。生成 1344x768 的 15 秒视频时，
为每个 worker 设置 `--output_shm_size=1100` MiB 或关闭共享内存。

如需直接获取单个 MP4，请使用 `POST /v1/videos/sync`。该接口接受相同的 JSON 或
multipart 请求，包括媒体和 `cache_dit_params.static_step_mask`，也支持
`--dit_video_encoder_device=shared`。省略 `num_outputs_per_prompt` 或将其设为 `1`；
多输出请求返回 HTTP 400。成功时响应类型为 `video/mp4`，异步列表中不保留任务或结果。

```bash
curl --fail http://127.0.0.1:8000/v1/videos/sync -H 'Content-Type: application/json' \
  -d '{"prompt":"Waves rolling onto a beach","num_outputs_per_prompt":1}' -o output.mp4
```

两个接口均可设置 `task=fl2va` 或 `ref2va`，并按序传入包含模态和 Base64 数据的 `media_sources`。
FL2VA 接受一张或两张图像。单尾帧设置 `name=last_image`。Ref2VA 要求视觉输入，
最多接受九张图、三个视频和三段独立音频，总数不超过十二项。视频参考可设置
`use_audio=true` 复用同一文件的音轨。Ref2VA 也接受 multipart 文件上传，按序传入
`media_sources` JSON 描述及对应的 `media=@file` 字段。

编码器默认使用 256 MiB 的 LRU 缓存跨任务复用条件。通过 `conditioning_cache_hit` 查看命中情况，
设置 `--dit_video_conditioning_cache_mib=0` 关闭复用。该选项不改变 Cache-DiT 或去噪参数。

## 请求约定

`POST /v1/video/generation` 不会仅根据 `input.prompt` 编码文本。
请用配套的 H3 文本编码器预先编码，将以下同一次编码的结果保存为 PyTorch 字典 `conditioning.pt`：

- `prompt`：原始提示词。
- `prompt_embed`：形状为 `[1, L, 5120]` 的 BF16 文本特征。发送时移除 batch 维度并转成 FP32。
- `prompt_token_tags`：形状为 `[L]` 的 INT64 标签。T2VA 的文本标签均为 `1`。

在该文件所在目录执行以下命令，生成 1344×768、124 帧、24 FPS、32 kHz 双声道的 `output.mp4`：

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
tags = conditioning["prompt_token_tags"].tolist()
payload = {
    "model": "minimax-h3",
    "input": {
        "prompt": conditioning["prompt"],
        "prompt_embed": {
            "name": "prompt_embed",
            "datatype": "FP32",
            "shape": list(embedding.shape),
            "contents": {"fp32_contents": embedding.flatten().tolist()},
            "parameters": {"prompt_token_tags": {"int64_tensor_param": tags}},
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

同步接口单次生成一个视频。使用 `num_frames` 时，对齐后的时长须为 5 至 15 秒。
如需指定准确时长，改传 `seconds`（24 FPS 下为 4 至 15 秒）。
使用首尾帧时，在 `input.media_sources` 中依次传入首帧和可选的尾帧，每项的 `name` 和
`modality` 均为 `image`。仅传尾帧时设 `name=last_image`。编码时须使用相同的图片和顺序。

## Cache-DiT

Python 组图开启 Cache-DiT 时保持 `--enable_graph=false --enable_rolling_load=false`。
`--cache_dit_config` 指定服务默认配置，请求可通过 `parameters.cache_dit_params` 逐项覆盖。

上例的 50 步静态掩码中，`1` 表示全算，`0` 表示只计算首层并使用二阶 TaylorSeer 预测中间层残差。
各 rank 的 `Cache-DiT end` 日志应显示 11 个全算步、39 个缓存步、589 次层调用。
静态掩码取代动态阈值和连续命中上限。更改步数时需同步调整掩码，或删除该字段使用动态策略。
缓存可能影响音视频质量，可设 `parameters.enable_cache_dit=false`，用相同输入和 seed 对比。

## Ref2VA RainFusion

保留 `transformer_ref` 权重，安装 TileLang，确保 `bisheng` 在 `PATH` 中。
910B2 使用 4 卡 TP2/SP2 或上述任一 8 卡配置。设置 `--dit_minimax_h3_task_type=ref2va`、
`--dit_minimax_h3_rainfusion_enabled=true`，关闭 Laser、通用稀疏注意力、FP16 视频 VAE 和 VAE 解码器分区。

使用配套的 Ref2VA 编码器处理提示词和参考素材，按相同顺序在 `input.media_sources` 中发送，
须包含视觉输入，最多 9 张图片、3 个视频和 3 段独立音频，总数不超过 12 项。图片示例：

```json
{"type": "base64", "modality": "image", "base64": "<base64-encoded image bytes>"}
```

视频和音频的 `modality` 分别为 `video`、`audio`。查看 `MINIMAX_H3_RF_ADMISSION` 日志确认是否使用 RainFusion。

## 离线 W8A8 权重

使用 CPU PyTorch 和 safetensors 导出权重。xLLM wheel 已包含 `xllm_omni`。
如果直接使用源码，先在仓库根目录运行
`(cd xllm-omni && python setup.py build_py --build-lib ../build/omni-python)`，
再将 `$PWD/build/omni-python` 加入 `PYTHONPATH`。

```bash
python -m xllm_omni.python.dit.quantize_minimax_h3 \
  --input-dir /path/to/MiniMax-H3 \
  --output-dir /path/to/MiniMax-H3-W8A8 \
  --component transformer
```

Ref2VA 改用 `--component transformer_ref`。启动时将 `MODEL_PATH` 指向导出目录，
保留原模型目录和 `--dit_online_quantization=none`。
