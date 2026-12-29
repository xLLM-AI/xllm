---
title: "Wan2.2 部署"
sidebar:
  order: 2
---

Wan2.2 I2V 在昇腾 NPU 上使用 Python 组图，需设置 `--model_impl=python` 并使用 eager 执行模式。

## 在四张昇腾 NPU 上使用 Python 组图

使用 `Wan-AI/Wan2.2-I2V-A14B-Diffusers` 非量化权重和 UniPC 流匹配调度器。
按[昇腾 NPU 环境指南](/zh/hardware/ascend_npu/)安装 xLLM wheel，
Python 依赖与 [Wan2.1 I2V](/zh/cookbook/diffusion_models/wan/wan2_1/) 相同。
下例启用了 Laser Attention，需要安装 MindIE-SD。
Wan2.2 通过 VAE 编码输入图像，无需 CLIP 图像编码器和图像处理器。

模型根目录需包含 `model_index.json` 以及 `transformer`、`transformer_2`、
`text_encoder`、`tokenizer`、`vae` 和 `scheduler` 目录。

两个专家的权重都常驻显存。请关闭滚动加载、在线量化和稀疏注意力。
下例用 TP2 切分注意力和前馈网络权重，用 SP2
切分视频 token。CFG、DP 和文本编码器 TP 均设为 1，每次请求生成一个视频。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/path/to/Wan2.2-I2V-A14B-Diffusers
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=wan22-i2v --model_impl=python \
  --nnodes=4 --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=4 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

将输入图片保存为 `input.jpg`，在另一个终端运行以下客户端。
Python 组图按请求指定的宽高生成视频，宽高均须为 16 的倍数。

```bash
python - <<'PYTHON'
import base64
from pathlib import Path

import requests

image = base64.b64encode(Path("input.jpg").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8000/v1/video/generation",
    json={
        "model": "wan22-i2v",
        "input": {
            "prompt": "The camera moves slowly toward the subject.",
            "negative_prompt": "blurry, distorted, flickering",
            "media_sources": [{"type": "base64", "name": "image", "modality": "image", "base64": image}],
        },
        "parameters": {
            "size": "832*480", "num_frames": 81, "fps": 16, "num_inference_steps": 50,
            "guidance_scale": 3.5, "guidance_scale_2": 3.5, "boundary_ratio": 0.9,
            "flow_shift": 3.0, "seed": 42, "output_type": "base64",
        },
    },
    timeout=3600,
)
response.raise_for_status()
video = response.json()["output"]["results"][0]["video"]["base64"]
Path("wan22.mp4").write_bytes(base64.b64decode(video))
PYTHON
```

当调度器时间步大于或等于 `boundary_ratio * num_train_timesteps` 时，
使用高噪声专家 `transformer`，其余时间步使用低噪声专家 `transformer_2`。
`boundary_ratio` 取值范围为 [0, 1]，默认为 0.9。建议显式指定两段引导系数。
当 `guidance_scale > 1` 时，负数 `guidance_scale_2` 表示沿用第一段系数。
示例将 `flow_shift` 设为权重配置中的 3.0，xLLM 请求默认值为 1.0。

可选的 [Cache-DiT](/zh/cookbook/diffusion_models/wan/wan2_1/#cache-dit)
为每个专家的正负分支分别维护缓存。静态掩码覆盖整个请求，每个专家的第一步都执行完整计算。

## ComfyUI Server Mode

按上文启动服务，在 ComfyUI 所在机器上[安装 xLLM 节点](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui#install)。
将 **Load Image** 和 **xLLM Server**（`http://127.0.0.1:8000`，`wan22-i2v`）
接入 **xLLM Wan2.2 Image to Video**，填写提示词，将 `VIDEO` 接到 **Save Video**。
节点一次提交首帧、提示词和两段引导系数，服务端按 `boundary_ratio` 切换专家。

使用 [API 工作流](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/apps/comfyui/workflows/wan22_i2v_api.json)
时，将首帧保存为 `ComfyUI/input/input.jpg`。示例参数与上方 HTTP 请求一致。
