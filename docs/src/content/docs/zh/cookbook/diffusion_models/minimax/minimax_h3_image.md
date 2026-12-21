---
title: "MiniMax-H3-Image"
sidebar:
  order: 2
---

本例在单机四张昇腾 910B2 上运行 MiniMax-H3-Image，支持文生图和参考图编辑。请先按照[昇腾环境指南](/zh/hardware/ascend_npu/)安装 xLLM，并安装 Diffusers 0.43.0 和 Transformers 5.23.0。

## 下载权重并启动服务

保留两个索引文件。xLLM 通过 `model_index.json` 识别模型，通过 `modular_model_index.json` 查找 Diffusers 权重。

```bash
export MODEL_PATH=/path/to/MiniMax-H3-Image
hf download MiniMaxAI/MiniMax-H3-Image --local-dir "$MODEL_PATH" \
  --include model_index.json modular_model_index.json 'scheduler/*' \
  'tokenizer/*' 'processor/*' 'text_encoder/*' 'transformer_diffusers/*' 'vae_diffusers/*'

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256 HCCL_DETERMINISTIC=true
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --nnodes=4 --backend=dit --model="$MODEL_PATH" --model_id=minimax-h3-image \
  --model_impl=python --tp_size=1 --sp_size=4 --cfg_size=1 \
  --vae_size=4 --text_encoder_tp_size=4 --max_seqs_per_batch=1 \
  --dit_sp_communication_overlap=true --enable_rolling_load=false \
  --enable_graph=false --enable_cache_dit=false \
  --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
  --dit_online_quantization=none --enable_shm=true \
  --input_shm_size=64 --output_shm_size=256 --max_body_size=2147483648 \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

### 四卡配置选择

- 示例使用 SP4，在四张 910B2 上运行 2K 和 4K 单请求时延迟较低。若要减少每张卡的显存占用，改用 `--tp_size=4 --sp_size=1`，保持 `--text_encoder_tp_size=4` 和 `--vae_size=4`。
- 生成 4K 图片时，安装了 MindIE SD 3.3.1 的环境还可以在启动前设置 `export XLLM_KERNEL_OVERRIDE_LASER_ATTENTION=mindiesd`，并改用 `--dit_laser_attention_enabled=true`。该实现的临时缓冲区使用 FP16，即便种子相同，输出也可能改变。

## 生成与编辑

在另一个终端运行下面的示例。第一次请求生成图片，第二次请求将生成结果作为参考图。

```python
import base64
from pathlib import Path

import requests


def generate(prompt: str, output: str, references: tuple[str, ...] = ()) -> None:
    images = [base64.b64encode(Path(path).read_bytes()).decode() for path in references]
    response = requests.post(
        "http://127.0.0.1:8000/v1/image/generation",
        json={
            "model": "minimax-h3-image",
            "input": {"prompt": prompt, "images": images},
            "parameters": {"size": "2048*2048", "seed": 42, "output_type": "base64"},
        },
        timeout=600,
    )
    response.raise_for_status()
    image = response.json()["output"]["results"][0]["image"]
    Path(output).write_bytes(base64.b64decode(image))


generate("A ceramic teapot beside an open window, morning light.", "teapot.png")
generate("Make the teapot in <Picture 1> blue. Keep the lighting.", "blue.png", ("teapot.png",))
```

- 每次请求只生成一张图，默认随机种子为 0。模型固定采样 6 步，`guidance_scale` 和 `true_cfg_scale` 均为 1。省略这些参数即可使用默认值。只传正向提示词，最多保留 4096 个提示词 token。
- `size` 格式为 `宽*高`，默认 `2048*2048`。内部画布面积至少为 2048 × 2048 像素，边长对齐到 32 像素，解码后恢复到请求尺寸。
- 编辑时按顺序提供最多 16 张 RGB 图片，用 `<Picture 1>`、`<Picture 2>` 等指代对应图片。每张图片的短边至少为 32 像素，长边不超过短边的 8 倍。
- 用相同种子复测时，保留示例中的 `HCCL_DETERMINISTIC=true`，并保持并行配置、注意力实现和软件版本一致。
- 启用共享内存时，输出缓冲区要容纳一张 FP32 RGB 图片和头部。4096 × 4096 图片的数据部分占 192 MiB，示例使用 `--output_shm_size=256`。
