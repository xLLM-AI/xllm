---
title: "Offline Inference"
sidebar:
  order: 7
---

## Text and multimodal generation

Use `xllm.LLM` for both text and multimodal checkpoints. By default, `LLM` selects the loading mode from the model configuration and registry.

```python
from xllm import LLM

model = LLM(model="/path/to/checkpoint")
```

The [generation example](https://github.com/xLLM-AI/xllm/blob/main/examples/generate.py) accepts text or one or more local images. For Qwen vision models, it puts one image placeholder in the prompt for each image in `multi_modal_data`.

```bash
python examples/generate.py --model /path/to/Qwen3 --model_impl python
python examples/generate.py --model /path/to/Qwen3-VL --model_impl python --image a.jpg
python examples/generate.py --model /path/to/Qwen3-VL --model_impl python --image a.jpg b.jpg
```

For text-only inference on a supported multimodal checkpoint, pass `language_model_only=True` to `LLM`. Use `model_impl` to select the model implementation. Set `max_encoder_cache_size` and `max_processor_cache_items` to configure multimodal caching.

## Embeddings

See the [embedding example](https://github.com/xLLM-AI/xllm/blob/main/examples/generate_embedding.py).
