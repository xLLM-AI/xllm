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

- The [text generation example](https://github.com/xLLM-AI/xllm/blob/main/examples/generate.py) takes strings as input.
- The [multimodal example](https://github.com/xLLM-AI/xllm/blob/main/examples/generate_vlm.py) passes images in `multi_modal_data` and includes the image placeholders required by the model in the prompt.

For checkpoints that support both modes, `backend="llm"` loads only the language model and `backend="vlm"` allows the registered multimodal components to load. Both modes use `LLMMaster`, `LLMEngine`, and `LLMWorkerImpl`. A text-only model still rejects images in `vlm` mode.

Use `model_impl` to select the model implementation and `max_encoder_cache_size` and `max_processor_cache_items` to configure multimodal caching. The existing `xllm.VLM` entry point preserves its argument order and selects `vlm` loading.

## Embeddings

See the [embedding example](https://github.com/xLLM-AI/xllm/blob/main/examples/generate_embedding.py).
