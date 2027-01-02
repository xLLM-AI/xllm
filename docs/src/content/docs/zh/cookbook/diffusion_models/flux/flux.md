---
title: "Flux"
description: "在昇腾 NPU 上用 FLUX.1-dev 生成图片。"
---

## 准备权重

按照[昇腾 NPU 指南](/zh/hardware/ascend_npu/)安装 xLLM，使用
`black-forest-labs/FLUX.1-dev` 完整的 Diffusers 目录。
xLLM 根据 `model_index.json` 中的 `_class_name` 选择 `FluxPipeline`，
服务名可以和目录名不同。

如果 CLIP 分词器只有 `vocab.json` 和 `merges.txt`，在仓库根目录生成一次
`tokenizer.json`。

```bash
export MODEL_PATH=/path/to/FLUX.1-dev
python tools/build_fast_tokenizer_json.py --tokenizer-dir "$MODEL_PATH/tokenizer"
```

## 启动服务

以下示例使用一张 64 GB 昇腾 910B2、BF16 权重、Diffusers 0.43.0 和
Transformers 5.23.0。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=flux-dev --model_impl=python \
  --nnodes=1 --tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

Python 实现使用单卡 eager 模式和稠密注意力，每次请求生成一张图。
暂不支持负向提示词、true CFG 和在线量化。

## 生成图片

请求中的 `model` 与启动时的 `--model_id` 一致。下表列出 Python 实现的常用请求参数。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `size` | `512*512` | 图片宽度和高度，单位为像素，均须为 16 的正整数倍。可用 `--dit_generation_image_area_max` 限制总像素数，默认值 0 表示不限。 |
| `num_inference_steps` | 28 | 去噪步数，取值为 1 到 1000。 |
| `guidance_scale` | 3.5 | FLUX.1-dev 的引导强度。 |
| `max_sequence_length` | 512 | T5 序列长度，取值为 1 到 512。 |
| `seed` | 42 | 显式传入 0 时使用 0。 |

```bash
curl http://127.0.0.1:8000/v1/image/generation \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "flux-dev",
    "input": {"prompt": "a glass of iced coffee on a wooden table"},
    "parameters": {
      "size": "1024*1024",
      "num_inference_steps": 28,
      "guidance_scale": 3.5,
      "num_images_per_prompt": 1,
      "seed": 42,
      "output_type": "base64"
    }
  }'
```

## 在 ComfyUI 中生成图片

将 [xllm_nodes](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui/xllm_nodes)
复制到 `ComfyUI/custom_nodes/`，重启 ComfyUI。两种模式都可以用 Save Image 保存图片。

- **服务模式**使用上面启动的服务。在 **xLLM Server** 中填写 `http://127.0.0.1:8000`
  和模型 ID `flux-dev`，接到 **xLLM FLUX.1-dev Generate**。只有服务端需要安装 xLLM 和准备权重。
- **集成模式**使用本地单张昇腾 NPU。在 ComfyUI 的 Python 环境中安装 xLLM，将
  `$MODEL_PATH/transformer` 链接到 `ComfyUI/models/diffusion_models/flux1-dev`。
  将 CLIP-L 和 T5-XXL 放到 `models/text_encoders`，将 `ae.safetensors` 放到 `models/vae`。
  把 **xLLM FLUX.1-dev DiT Loader** 接到 KSampler，批大小和 CFG 都设为 1，
  用 FluxGuidance 调节引导强度。ComfyUI 负责文本编码、采样和解码，无需启动 HTTP 服务。

按实际文件名或服务地址修改[示例工作流](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui/workflows)，从仓库根目录向 ComfyUI 提交任务。使用服务模式时，将文件名换为 `flux_server_api.json`。

```bash
workflow=xllm-omni/apps/comfyui/workflows/flux_integrated_api.json
jq '{prompt: .}' "$workflow" | curl -fsS http://127.0.0.1:8188/api/prompt \
  -H 'Content-Type: application/json' --data-binary @-
```

## 使用 FLUX.1 Fill 修补图片

将 `MODEL_PATH` 改为完整的 `FLUX.1-Fill-dev` 目录，按上面的命令准备分词器并用 Python 后端重启服务。检查点中的 `_class_name` 应为 `FluxFillPipeline`。示例沿用服务名 `flux-dev`。

准备原图 `image.png` 和同尺寸的黑白掩码 `mask.png`。白色标记要重绘的区域。模型会重新解码整张图，掩码外的像素也可能变化。服务使用完整的去噪时间表，当前接口不读取 `strength`。

如果已预计算 `input.masked_image_latent`，仍需提供两张图片。该张量包含掩码和被遮挡的原图编码，会覆盖本次请求中上传的掩码。

```python
import base64
from pathlib import Path

import requests

files = {"image": "image.png", "mask_image": "mask.png"}
sources = [
    {
        "type": "base64",
        "modality": "image",
        "name": name,
        "base64": base64.b64encode(Path(path).read_bytes()).decode(),
    }
    for name, path in files.items()
]
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "flux-dev",
        "input": {"prompt": "a blue ceramic teapot with gold trim", "media_sources": sources},
        "parameters": {
            "size": "1024*1024",
            "num_inference_steps": 28,
            "guidance_scale": 3.5,
            "seed": 42,
            "output_type": "base64",
        },
    },
    timeout=180,
)
response.raise_for_status()
result = response.json()["output"]["results"][0]["image"]
Path("filled.png").write_bytes(base64.b64decode(result))
```

## 使用 FLUX.1 Canny 控制构图

将 `MODEL_PATH` 改为完整的 `FLUX.1-Canny-dev` 目录，按上面的命令准备分词器并用 Python 后端重启服务。检查点中的 `_class_name` 应为 `FluxControlPipeline`。先在客户端生成黑底白线的 Canny 边缘图 `canny.png`。只需上传一张控制图。服务按位置读取，示例中的名称 `control_image` 可以省略。

```python
import base64
from pathlib import Path

import requests

files = {"control_image": "canny.png"}
sources = [
    {
        "type": "base64",
        "modality": "image",
        "name": name,
        "base64": base64.b64encode(Path(path).read_bytes()).decode(),
    }
    for name, path in files.items()
]
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "flux-dev",
        "input": {"prompt": "a blue ceramic teapot with gold trim", "media_sources": sources},
        "parameters": {
            "size": "1024*1024",
            "num_inference_steps": 28,
            "guidance_scale": 3.5,
            "seed": 42,
            "output_type": "base64",
        },
    },
    timeout=180,
)
response.raise_for_status()
result = response.json()["output"]["results"][0]["image"]
Path("controlled.png").write_bytes(base64.b64decode(result))
```

## 使用 Cache-DiT 跳过部分去噪计算

FLUX.1-dev、Fill 和 Canny 可在同一个请求内复用前面步骤的残差。
即使种子相同，复用也可能改变图像。需要对照时，在同一请求的
`parameters` 中设置 `"enable_cache_dit": false`，运行完整计算。

在服务端安装 `cache-dit==1.5.1`，将上面的启动参数改为
`--enable_cache_dit=true`，保持图模式和滚动加载关闭。服务会在启动时检查依赖。
服务默认关闭缓存，此时请求不能自行开启。

在请求的 `parameters` 中加入以下字段即可覆盖服务端配置。
示例中每步都计算前 8 层，最多连续复用 2 步。

```json
{
  "enable_cache_dit": true,
  "cache_dit_params": {
    "fn_compute_blocks": 8,
    "bn_compute_blocks": 0,
    "max_warmup_steps": 8,
    "residual_diff_threshold": 0.12,
    "max_continuous_cached_steps": 2
  }
}
```

未指定的字段沿用 `--cache_dit_config` 中的配置。不提供配置文件时，
默认每步计算前 1 层和后 0 层，预热 4 步，残差阈值为 0.24，最多连续复用 3 步。
前段层数至少为 1，前后两段之和不能超过双流层和单流层总数（FLUX.1-dev 为 19 + 38）。
可选的 `static_step_mask` 每步对应一位，首位必须为 `1`。
`1` 表示执行计算，`0` 表示复用残差。
