---
title: "离线推理"
sidebar:
  order: 7
---

## 文本和多模态生成

文本模型和多模态模型都使用 `xllm.LLM`。默认情况下，`LLM` 根据模型配置和注册信息选择加载模式。

```python
from xllm import LLM

model = LLM(model="/path/to/checkpoint")
```

- [文本生成示例](https://github.com/xLLM-AI/xllm/blob/main/examples/generate.py)使用字符串作为输入。
- [图文生成示例](https://github.com/xLLM-AI/xllm/blob/main/examples/generate_vlm.py)通过 `multi_modal_data` 传入图片，提示词中需保留模型要求的图片占位符。

对于支持两种加载模式的权重，`backend="llm"` 只加载语言模型，`backend="vlm"` 允许加载已注册的多模态组件。两种模式共用 `LLMMaster`、`LLMEngine` 和 `LLMWorkerImpl`。纯文本模型即使以 `vlm` 模式加载也无法处理图片。

`LLM` 支持通过 `model_impl` 指定模型实现，通过 `max_encoder_cache_size` 和 `max_processor_cache_items` 配置多模态缓存。原有的 `xllm.VLM` 保留原参数顺序，并使用 `vlm` 加载模式。

## 向量生成

参见[向量生成示例](https://github.com/xLLM-AI/xllm/blob/main/examples/generate_embedding.py)。
