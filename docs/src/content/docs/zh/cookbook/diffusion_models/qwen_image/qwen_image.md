---
title: "Qwen-Image-Edit"
description: "在昇腾 NPU 上使用 Python 版 Qwen-Image-Edit 和 Qwen-Image-Edit-2511 编辑图片。"
---

## 选择模型

按照[昇腾 NPU 安装指南](/zh/hardware/ascend_npu/)安装 xLLM。
使用完整的 Diffusers 模型目录，保留处理器、分词器、文本编码器、Transformer、VAE 和调度器。
xLLM 根据 `model_index.json` 中的 `_class_name` 选择流水线，服务的 `model_id` 可以自定义。

| 模型 | 流水线 | 参考图 | 示例步数 |
| --- | --- | --- | --- |
| Qwen-Image-Edit | `QwenImageEditPipeline` | 单图 | 50 |
| Qwen-Image-Edit-2511 | `QwenImageEditPlusPipeline` | 一张或多张，按传入顺序编号 | 40 |

## 启动服务

在昇腾上部署这两个模型都需要指定 `--model_impl=python`。
示例使用一张 64 GB 的昇腾 910B2，加载 BF16 权重，依赖 Diffusers 0.43.0 和 Transformers 5.23.0。
将 `MODEL_PATH` 改为本地模型目录。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export MODEL_PATH=/path/to/Qwen-Image-Edit-2511
export OMP_NUM_THREADS=8
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=qwen-edit --model_impl=python \
  --nnodes=1 --tp_size=1 --sp_size=1 --cfg_size=1 --vae_size=1 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648
```

如需多卡并行，将 `nnodes` 设为 `tp_size * sp_size`，并配置相同数量的可见设备。
两者的乘积必须能整除 24 个注意力头。文本编码器、VAE、CFG 和数据并行度均保持为 1。
Python 流水线使用即时执行模式和稠密注意力，每次处理一个请求。

当 `sp_size > 1` 时，Qwen-Image-Edit-2511 默认将图像 AllToAll 通信与文本计算重叠。
设置 `--dit_sp_communication_overlap=false` 可切换为同步通信。

## 编辑图片

下面的 Plus 示例将两张参考图中的内容组合到一张图片中。将输入图片保存为 `cat.jpg` 和 `flower.jpg`，在另一个终端运行客户端。
使用初版 Edit 时，将图片列表改为 `references = ["cat.jpg"]`，提示词改为 `"把猫的毛色改成黑色。"`，推理步数设为 50。

```python
import base64
from pathlib import Path

import requests

references = ["cat.jpg", "flower.jpg"]
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "qwen-edit",
        "input": {
            "images": [base64.b64encode(Path(path).read_bytes()).decode() for path in references],
            "prompt": "Place the flower from Picture 2 on the cat's head in Picture 1.",
            "negative_prompt": " ",
        },
        "parameters": {
            "size": "832*480",
            "num_inference_steps": 40,
            "true_cfg_scale": 4.0,
            "seed": 42,
        },
    },
    timeout=600,
)
response.raise_for_status()
image = response.json()["output"]["results"][0]["image"]
Path("edited.png").write_bytes(base64.b64decode(image))
```

- `size` 按 `宽*高` 指定输出像素数，宽高均须为 16 的倍数。`--dit_vae_image_size` 设置每张参考图的目标面积，默认值为 1,048,576 像素。可设置 `--dit_enable_vae_tiling=true` 降低 VAE 的显存峰值。
- 当负向提示词非空且 `true_cfg_scale > 1` 时启用无分类器引导（CFG）。示例中的负向提示词是一个空格。
- 使用预计算特征时，`prompt_embed` 和可选的 `negative_prompt_embed` 均为形状为 `[tokens, 3584]` 的浮点张量，不含批次维度。传入打包好的初始 `latent` 时，形状为 `[(height / 16) * (width / 16), 64]`，并要求 `num_images_per_prompt=1`。
