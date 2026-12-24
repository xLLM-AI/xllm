---
title: "Flux2"
description: "CookBook recipe for Flux2 diffusion model inference"
sidebar:
  order: 3
---

This section collects Flux2 diffusion model inference recipes for xLLM.

+ Source code: https://github.com/xLLM-AI/xllm

+ Available in China: https://gitcode.com/xLLM-AI/xllm

+ Weight download: [modelscope-FLUX.2-dev](https://www.modelscope.cn/models/black-forest-labs/FLUX.2-dev/)

Note: Since the default `add_bos_token` in xLLM is `True`, and line 4 of `tokenizer/chat_template.jinja` in the Flux2 model weight directory uses `{{ bos_token }}` by default, you need to comment it out or remove it.

## 1. Pull the Image Environment

First, download the image provided by xLLM:

```bash
# A2 x86
docker pull quay.io/jd_xllm/xllm-ai:xllm-dev-a2-x86-cann9-20260911
# A2 arm
docker pull quay.io/jd_xllm/xllm-ai:xllm-dev-a2-arm-cann9-20260911
# A3 arm
docker pull quay.io/jd_xllm/xllm-ai:xllm-dev-a3-arm-cann9-20260911
```


Then create the corresponding container:

```bash
IMAGE=quay.io/jd_xllm/xllm-ai:xllm-dev-a3-arm-cann9-20260911
CONTAINER=mydocker

docker run \
--name $CONTAINER \
--privileged \
--network=host \
--ipc=host \
--device /dev/davinci_manager \
--device /dev/devmm_svm \
--device /dev/hisi_hdc \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/Ascend/driver/:/usr/local/Ascend/driver/ \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /root/.cache:/root/.cache \
-v /export/home:/export/home \
-v /home/:/home/  \
-w /export/home \
-itd $IMAGE bash
docker exec -it $CONTAINER bash
```

## 2. Pull the Source Code and Build

Download the official repository and module dependencies:

```bash

git clone https://github.com/xLLM-AI/xllm.git
cd xllm

```

Download and install dependencies:

```bash
pip install pre-commit
pre-commit install

git submodule update --init --recursive
```

Run the build to generate the executable `build/xllm/core/server/xllm` under `build/`:

```bash
python setup.py build
```

## 3. Generate an image with the Python DiT backend

Use the original FLUX.2-dev tokenizer template for the Transformers example below.
The BOS change above applies to the xLLM text encoder in section 4.

The DiT service runs the transformer, scheduler and VAE. It reads Mistral
hidden states from `input.prompt_embed`. Changing the text alone does not
change the embedding. Run this example once per prompt with
`MODEL_PATH=/path/to/FLUX.2-dev` on a 64 GB Ascend NPU. Exit the encoder
process before reusing that device for DiT.

```python
import os
from pathlib import Path

import torch
import torch_npu
from diffusers import Flux2Pipeline
from transformers import Mistral3ForConditionalGeneration, PixtralProcessor

root = Path(os.environ["MODEL_PATH"])
device = torch.device("npu:0")
encoder = Mistral3ForConditionalGeneration.from_pretrained(
    root / "text_encoder", dtype=torch.bfloat16, attn_implementation="sdpa"
).eval().to(device)
processor = PixtralProcessor.from_pretrained(root / "tokenizer")
pipe = Flux2Pipeline(text_encoder=encoder, tokenizer=processor, transformer=None, vae=None, scheduler=None)
with torch.inference_mode():
    prompt, _ = pipe.encode_prompt(
        prompt="a blue ceramic teapot with gold trim", device=device, max_sequence_length=128
    )
layers = prompt[0].reshape(128, 3, 5120).transpose(0, 1).cpu().contiguous()
Path("prompt.bf16").write_bytes(layers.view(torch.uint8).numpy().tobytes())
```

Start the service on two 64 GB Ascend 910B2 devices. The example uses
BF16, Diffusers 0.43.0 and Transformers 5.23.0.

```bash
export MODEL_PATH=/path/to/FLUX.2-dev
export ASCEND_RT_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=8
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
xllm serve \
  --model="$MODEL_PATH" --model_id=flux2-test --backend=dit --model_impl=python \
  --nnodes=2 --tp_size=2 --communication_backend=hccl --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

Send the saved states for layers 10, 20 and 30 in that order. The tensor
shape is `[3, tokens, 5120]` with 1 to 512 tokens. There is no batch axis.

```python
import base64
from pathlib import Path

import requests

embedding = {
    "datatype": "BF16",
    "shape": [3, 128, 5120],
    "contents": {"bytes_contents": base64.b64encode(Path("prompt.bf16").read_bytes()).decode()},
}
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "flux2-test",
        "input": {"prompt_embed": embedding},
        "parameters": {
            "size": "1024*1024",
            "num_inference_steps": 28,
            "guidance_scale": 2.5,
            "seed": 42,
            "output_type": "base64",
        },
    },
    timeout=300,
)
response.raise_for_status()
result = response.json()["output"]["results"][0]["image"]
Path("flux2.png").write_bytes(base64.b64decode(result))
```

The Python backend generates one image per request in dense eager mode.
It accepts dimensions divisible by 16 (default `512*512`), 1 to 1000 steps
(default 28), guidance (default 3.5) and a seed (default 42, including
support for explicit zero). Optional `input.latent` has shape
`[128, height/16, width/16]`. Reference images, negative prompts, true CFG,
Cache-DiT and quantization are unsupported.

## 4. Start the native service

### If the service is being started for the first time after the machine has rebooted, initialize the devices first

If this is skipped and the NPU has not been initialized, the xLLM process may fail to start.

```bash
python -c "import torch_npu
for i in range(16):torch_npu.npu.set_device(i)"
```

Flux2 serving in xLLM uses a two-stage mode: you need to start the text-encoder component and the DiT component separately, then trigger the full Flux2 inference pipeline via the Python embedding script. Flux2 supports TP and SP.

### 1. Start the text-encoder component
#### Environment Variables

```bash
##### 1. Configure dependency path environment variables
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

##### 2. Configure log-related environment variables
rm -rf core.*
export ASCEND_MODULE_LOG_LEVEL=ATB=0
export ASDOPS_LOG_TO_FILE=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1

##### 3. Configure performance and communication-related environment variables
export HCCL_IF_BASE_PORT=43432  # HCCL communication base port
```

#### Startup Command - Start the Flux2 text-encoder component (single machine, 1 card with 2 dies, TP=2)

```bash
MODEL_PATH="/path/to/flux2/text_encoder/"          # text_encoder path
MASTER_NODE_ADDR="127.0.0.1:9748"                  # Master node address (must be consistent globally)
START_PORT=18001                                   # Service starting port
LOG_DIR="log"                                      # Log directory
NNODES=2                                           # Number of nodes (this script starts 1 process)

mkdir -p $LOG_DIR

export ASCEND_RT_VISIBLE_DEVICES=4,5               # NPU logical device IDs

for (( i=0; i<$NNODES; i++ ))
do
  PORT=$((START_PORT + i))
  LOG_FILE="$LOG_DIR/mistral_node_$i.log"
  ./build/xllm/core/server/xllm \
    --model $MODEL_PATH \
    --port $PORT \
    --master_node_addr=$MASTER_NODE_ADDR \
    --nnodes=$NNODES \
    --max_memory_utilization=0.86 \
    --max_tokens_per_batch=40000 \
    --max_seqs_per_batch=256 \
    --block_size=128 \
    --tp_size=2 \
    --communication_backend="hccl" \
    --backend="vlm" \
    --enable_prefix_cache=false \
    --enable_chunked_prefill=false \
    --enable_schedule_overlap=false \
    --enable_return_mm_full_embeddings 1 \
    --max_sequence_length=512 \
    --task="embed" \
    --enable_shm=true \
    --node_rank=$i > "$LOG_FILE" 2>&1 &
done
```
### 2. Start the DiT component
#### Environment Variables

```bash
##### 1. Configure dependency path environment variables
export PYTHON_INCLUDE_PATH="$(python3 -c 'from sysconfig import get_paths; print(get_paths()["include"])')"
export PYTHON_LIB_PATH="$(python3 -c 'from sysconfig import get_config_var; print(get_config_var("LIBDIR"))')"
export PYTORCH_NPU_INSTALL_PATH=/usr/local/libtorch_npu/  # NPU PyTorch path
export PYTORCH_INSTALL_PATH="$(python3 -c 'import torch, os; print(os.path.dirname(os.path.abspath(torch.__file__)))')"  # PyTorch installation path
export LIBTORCH_ROOT="$PYTORCH_INSTALL_PATH"  # LibTorch path
export LD_LIBRARY_PATH=/usr/local/libtorch_npu/lib:$LD_LIBRARY_PATH  # Add NPU library path

source /usr/local/Ascend/ascend-toolkit/set_env.sh 
source /usr/local/Ascend/nnal/atb/set_env.sh

##### 2. Configure log-related environment variables
\rm -rf core.*
\rm -rf log/dit_node_*.log

export ASDOPS_LOG_LEVEL=ERROR
export ASDOPS_LOG_TO_STDOUT=1
export ASDOPS_LOG_TO_FILE=1

##### 3. Configure performance and communication-related environment variables
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_MEMORY_FRACTION=0.98
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE=3
export ATB_WORKSPACE_MEM_ALLOC_GLOBAL=1
export OMP_NUM_THREADS=12
export HCCL_CONNECT_TIMEOUT=7200
export INF_NAN_MODE_ENABLE=0
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_IF_BASE_PORT=43432  # HCCL communication base port
```

#### Startup Command - Flux2 DiT component (single machine, 1 card with 2 dies, TP=2)

```bash
MASTER_NODE_ADDR="127.0.0.1:8888"                  # Master node address (must be consistent globally)
START_PORT=18018                                   # Service starting port
LOG_DIR="log"                                      # Log directory
NNODES=2                                           # Number of nodes (this script starts 2 processes)

export ASCEND_RT_VISIBLE_DEVICES=6,7               # NPU logical device IDs

for (( i=0; i<2; i++ ))
do
  PORT=$((START_PORT + i))
  LOG_FILE="$LOG_DIR/dit_node_$i.log"
  ./build/xllm/core/server/xllm \
    --model="/export/home/models/flux2/" \
    --max_memory_utilization=0.6 \
    --backend="dit" \
    --tp_size=2 \
    --master_node_addr=$MASTER_NODE_ADDR \
    --nnodes=$NNODES \
    --port $PORT \
    --communication_backend="hccl" \
    --enable_prefix_cache=false \
    --enable_chunked_prefill=false \
    --enable_schedule_overlap=false \
    --use_contiguous_input_buffer=false \
    --dit_debug_print=true \
    --enable_shm=true \
    --node_rank=$i > $LOG_FILE 2>&1 &
done
```
### 3. Run the Python embedding script

```python
# -*- coding: utf-8 -*-
import sys
import json
from typing import Callable, Optional, Union
from safetensors.torch import load_file
import torch
import os
import base64
import requests
import argparse
import PIL.Image
import PIL.ImageOps
import torch
import math
import io
import numpy as np
import time

from transformers import AutoProcessor, AutoTokenizer
CONDITION_IMAGE_SIZE = 384 * 384
VAE_IMAGE_SIZE = 1024 * 1024

def load_tensor(
    image: Union[str, PIL.Image.Image],
    convert_method: Optional[Callable[[PIL.Image.Image], PIL.Image.Image]] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """
    Load `image` (URL / local path / PIL.Image) and convert to torch.Tensor.

    Args:
        image (str or PIL.Image.Image): URL (http/https) or filesystem path, or PIL Image.
        convert_method (Callable, optional): If provided, apply a custom conversion to the PIL.Image after reading.
            If None, `.convert("RGB")` is called by default.
        device (torch.device, optional): The device to place the tensor on (e.g. torch.device('cuda')).
            If None, no device transfer is performed (defaults to CPU).
        dtype (torch.dtype, optional): The dtype of the returned tensor (e.g. torch.float32). If None, torch.float32 is used.

    Returns:
        torch.Tensor: shape [C, H, W], dtype float, values in [0,1], on the specified device (if provided).
    """
    # Read as PIL.Image
    if isinstance(image, str):
        if os.path.isfile(image):
            pil_image = PIL.Image.open(image)
        else:
            raise ValueError(
                f"Incorrect path or URL. URLs must start with `http://` or `https://`, and {image} is not a valid path."
            )
    elif isinstance(image, PIL.Image.Image):
        pil_image = image
    else:
        raise ValueError(
            "Incorrect format used for the image. Should be a URL linking to an image, a local path, or a PIL image."
        )

    # Handle EXIF orientation
    pil_image = PIL.ImageOps.exif_transpose(pil_image)

    # Custom conversion or default to RGB
    if convert_method is not None:
        pil_image = convert_method(pil_image)
    else:
        pil_image = pil_image.convert("RGB")

    # Convert to numpy then to tensor; ensure contiguous and copy memory to avoid referencing PIL buffer
    np_img = np.asarray(pil_image, dtype=np.float32)  # H x W x C, float32
    # Expand channel if grayscale
    if np_img.ndim == 2:
        np_img = np_img[:, :, None]
    if np_img.shape[2] == 4:
        # RGBA -> RGB (simply strip alpha); customize convert_method for alpha compositing
        np_img = np_img[:, :, :3]

    # Normalize to [0,1]
    np_img = np_img / 255.0

    tensor = torch.from_numpy(np_img).permute(2, 0, 1).contiguous()  # C x H x W

    # dtype & device
    target_dtype = dtype or torch.float32
    tensor = tensor.to(dtype=target_dtype)

    return tensor.clone()

def base64_to_image(base64_string, output_path):
    """
    Save a Base64 string as an image file.
    
    Args:
        base64_string: Base64-encoded string
        output_path: Output image path (e.g. 'output.jpg', 'output.png')
    """
    try:
        # Decode Base64 string
        image_data = base64.b64decode(base64_string)
        
        # Save to file
        with open(output_path, 'wb') as f:
            f.write(image_data)
            
        print(f"Image saved to: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"Conversion failed: {e}")
        return None

def image_to_base64(img: Union[str, PIL.Image.Image]) -> str:
    """
    Convert an image file path or PIL.Image to a Base64 string.
    """
    if isinstance(img, str):
        pil_image = PIL.Image.open(img)
    elif isinstance(img, PIL.Image.Image):
        pil_image = img
    else:
        raise ValueError("img must be a file path or PIL.Image object")

    # Convert to RGB
    pil_image = PIL.ImageOps.exif_transpose(pil_image)
    pil_image = pil_image.convert("RGB")

    # Save to in-memory buffer
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    byte_data = buf.getvalue()
    b64_str = base64.b64encode(byte_data).decode("utf-8")
    return b64_str

def create_tensor(data, name, datatype="FP32"):
        """
        Construct a dictionary conforming to the proto::Tensor format (4 top-level fields).

        Args:
        data: numpy array or Python list, tensor data
        name: tensor name (corresponds to the Proto name field)
        datatype: data type (corresponds to the Proto datatype field), default FP32

        Returns:
        dict: dictionary fully matching the proto::Tensor structure
        """
        # Convert to numpy array to get shape
        if not isinstance(data, np.ndarray):
                data = np.array(data)

        # 1. Handle shape: ensure all dimensions are positive (avoid backend invalid dimension errors)
        shape = list(data.shape)
        print(shape)
        if any(dim <= 0 for dim in shape):
                raise ValueError(f"Tensor {name} has non-positive dimensions: {shape}, all must be positive")

        # 2. Handle data: flatten and store in the corresponding typed contents field
        contents = {}
        flat_data = data.flatten().tolist()
        if datatype == "FP32":
                contents["fp32_contents"] = flat_data # Corresponds to Proto TensorContents.fp32_contents
        elif datatype == "INT64":
                contents["int64_contents"] = flat_data
        elif datatype == "BOOL":
                contents["bool_contents"] = flat_data
        else:
                raise ValueError(f"Unsupported data type: {datatype}, only FP32/INT64/BOOL are supported")

        # 3. Return the 4 top-level fields required by Proto (no extra nesting)
        return {
        "name": name, # Top-level name field
        "datatype": datatype, # Top-level datatype field
        "shape": shape, # Top-level shape field
        "contents": contents # Top-level contents field
        }


def _get_tensor_content(contents, snake_name, camel_name):
        value = contents.get(snake_name)
        if value is None:
                value = contents.get(camel_name)
        return value


def _decode_tensor_bytes(raw_value):
        if raw_value is None or raw_value == "":
                return None
        if isinstance(raw_value, str):
                return base64.b64decode(raw_value)
        if isinstance(raw_value, bytes):
                return raw_value
        if isinstance(raw_value, list):
                return bytes(raw_value)
        raise ValueError(f"Unsupported bytes_contents type: {type(raw_value)}")


def _reshape_tensor_from_bytes(raw_bytes, datatype, shape):
        byte_buffer = bytearray(raw_bytes)
        normalized_datatype = datatype.upper()
        if normalized_datatype == "FP32":
                tensor = torch.frombuffer(byte_buffer, dtype=torch.float32).clone()
        elif normalized_datatype == "FP16":
                tensor = torch.frombuffer(byte_buffer, dtype=torch.float16).clone()
                tensor = tensor.to(torch.float32)
        elif normalized_datatype == "BF16":
                tensor = torch.frombuffer(byte_buffer, dtype=torch.bfloat16).clone()
                tensor = tensor.to(torch.float32)
        else:
                raise ValueError(f"Parsing bytes_contents with datatype={datatype} is not yet supported")

        expected_numel = math.prod(shape)
        if tensor.numel() != expected_numel:
                raise ValueError(
                    f"bytes_contents element count does not match shape: numel={tensor.numel()}, "
                    f"expected={expected_numel}, datatype={datatype}, shape={shape}"
                )
        return tensor.reshape(shape)


def _extract_tensor_payload(tensor, shape):
        datatype = tensor.get("datatype", "FP32")
        contents = tensor.get("contents", {})
        flat_embedding = _get_tensor_content(
            contents, "fp32_contents", "fp32Contents"
        )
        if flat_embedding:
                return torch.tensor(flat_embedding, dtype=torch.float32).reshape(shape)

        raw_value = _get_tensor_content(
            contents, "bytes_contents", "bytesContents"
        )
        raw_bytes = _decode_tensor_bytes(raw_value)
        if raw_bytes is not None:
                return _reshape_tensor_from_bytes(raw_bytes, datatype, shape)

        raise ValueError(
            f"tensor has shape but no usable data: datatype={datatype}, shape={shape}, "
            f"contents keys={list(contents.keys())}"
        )


def extract_prompt_embedding(result, hidden_size=5120, num_layers=3):
        """Extract Flux2 prompt embeddings from text_encoder response."""
        data_items = result.get("data", [])
        if not data_items:
                raise ValueError(f"text_encoder response missing data field or data is empty: {result.keys()}")

        data = data_items[0]
        mm_embeddings = data.get("mm_embeddings", [])
        if mm_embeddings:
                tensor = mm_embeddings[0].get("embedding", {})
                shape = [int(dim) for dim in tensor.get("shape", [])]
                if not shape:
                        raise ValueError("mm_embeddings[0].embedding missing shape field")
                if any(dim <= 0 for dim in shape):
                        raise ValueError(f"mm_embeddings[0].embedding has invalid shape: {shape}")

                print("response_keys", list(data.keys()))
                print("mm_embedding_datatype", tensor.get("datatype", "FP32"))
                print("mm_embedding_shape", shape)
                return _extract_tensor_payload(tensor, shape)

        flat_embedding = data.get("embedding", [])
        if not flat_embedding:
                raise ValueError(
                    f"embedding is empty and no mm_embeddings found in text_encoder response, data keys: {list(data.keys())}"
                )

        seq_len = len(flat_embedding) // (num_layers * hidden_size)
        if seq_len <= 0:
                raise ValueError(
                    f"plain embedding length insufficient, len={len(flat_embedding)}, "
                    f"num_layers={num_layers}, hidden_size={hidden_size}"
                )
        print("response_keys", list(data.keys()))
        print("embedding_shape", [num_layers, seq_len, hidden_size])
        return torch.tensor(flat_embedding, dtype=torch.float32).reshape(
            num_layers, seq_len, hidden_size
        )


def test_image_generation(pos_embed):
        """Test the image generation API (using the corrected Tensor structure)"""
        api_base = "http://127.0.0.1:18018"
        api_endpoint = f"{api_base}/v1/image/generation"
        model_name = "flux2"
        try:
                # Generate example embedding vectors (shape must match model requirements)
                pooled_prompt_embeds = np.random.rand(768).astype(np.float32) # 1D: [768]
                prompt_embeds = np.random.rand(2, 768).astype(np.float32) # 2D: [2, 768]

                ip_adapter_image_embeds = np.random.rand(1, 4, 768).astype(np.float32) # 3D: [1,4,768]
                latents = np.ones((1, 4, 32, 32), dtype=np.float32) # 4D: [1,4,32,32] (ensure all shape dims are positive)

                # 2. Construct request payload (Tensor structure corrected)
                payload = {
                "model": model_name,
                "input": {
                "prompt": "A cat holding a sign that says hello world",
                "prompt_2": "",
                "negative_prompt": " ",
                "negative_prompt_2": "",
                "prompt_embed": create_tensor(
                   pos_embed.to(torch.float32),
                   name = "prompt_embeds",
                   datatype="FP32"
                )
                },
                "parameters": {
                "size": "1024*1024",
                "num_inference_steps": 50, # Note: flux-schnell recommends 4 steps, dev recommends 50; 28 may not be optimal
                "guidance_scale": 2.5,  # Must be consistent with the Python-side setting
                "true_cfg_scale": 3.0,
                "num_images_per_prompt": 1,
                "seed": 42,
                "max_sequence_length": 2048
                },
                "user": "test_user",
                "service_request_id": f"req-{int(time.time())}"
                }
                print("python num_inference_steps:", 50)
                # 3. Send request
                headers = {"Content-Type": "application/json"}

                response = requests.post(
                url=api_endpoint,
                headers=headers,
                data=json.dumps(payload),
                timeout=60 * 5
                )
                response.raise_for_status()
                result = response.json()
                # print("data",json.dumps(payload))
                # 4. Parse response
                print(f"API response: {json.dumps(result, indent=2, ensure_ascii=False)}")
                # print(f"Request elapsed time: {time.time() - :.2f}s")
                if result.get("output") and result["output"].get("results"):
                        for idx, image_result in enumerate(result["output"]["results"]):
                                print(f"\nGenerated image {idx + 1}:")
                if image_result.get("url"):
                        print(f"URL: {image_result['url']}")
                elif image_result.get("image"):
                        print(f"Size: {image_result.get('width')}x{image_result.get('height')}")
                        base64_to_image(image_result['image'], "./result.png")
                else:
                        print(f"Generation failed: {result.get('message', 'No results returned')}")

        except requests.exceptions.RequestException as e:
                print(f"Request error: {str(e)}")
        except json.JSONDecodeError:
                print("Response format error, unable to parse as JSON")
        except Exception as e:
                print(f"Processing failed: {str(e)}")


def calculate_dimensions(target_area, ratio):
    width = math.sqrt(target_area * ratio)
    height = width / ratio

    width = round(width / 32) * 32
    height = round(height / 32) * 32

    return width, height

def main(args: argparse.Namespace):
    start = time.time()            
    # 1. Construct payload with the formatted string as input
    payload = {
        "model": "text_encoder",
        "messages": [
            {"role": "system", "content": [
                {"type": "text", "text": "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object\nattribution and actions without speculation."}
            ]},
            {"role": "user", "content": [
                {"type": "text", "text": "A cat holding a sign that says hello world"}
            ]},
        ],
    }

    # 2. Send request to the text-encoder
    raw_response = requests.post("http://127.0.0.1:18001/v1/embeddings", json=payload)
    result = raw_response.json()

    # 3. Mistral3 Flux2 text encoder output shape: [3, seq_len, hidden_size]
    pos_embed = extract_prompt_embedding(result)
    print("embed_shape", list(pos_embed.shape))

    # 4. Call the DiT component to generate the image
    test_image_generation(pos_embed)
    end = time.time()
    print(f"Elapsed time: {end - start:.2f} seconds")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18001)
    parser.add_argument("--model", type=str, default="text_encoder")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    args = parser.parse_args()
    main(args)
```
