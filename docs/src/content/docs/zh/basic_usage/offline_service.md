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

[生成示例](https://github.com/xLLM-AI/xllm/blob/main/examples/generate.py)支持纯文本、单图和多图输入。对于 Qwen 视觉模型，示例按 `multi_modal_data` 中的图片顺序为每张图插入一个占位符。

```bash
python examples/generate.py --model /path/to/Qwen3 --model_impl python
python examples/generate.py --model /path/to/Qwen3-VL --model_impl python --image a.jpg
python examples/generate.py --model /path/to/Qwen3-VL --model_impl python --image a.jpg b.jpg
```

使用支持纯语言推理的多模态权重时，给 `LLM` 传入 `language_model_only=True` 即可只加载语言模型。使用 `model_impl` 选择模型实现，通过 `max_encoder_cache_size` 和 `max_processor_cache_items` 配置多模态缓存。

## 向量生成

参见[向量生成示例](https://github.com/xLLM-AI/xllm/blob/main/examples/generate_embedding.py)。
