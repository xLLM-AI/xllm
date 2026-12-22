---
title: "支持的模型"
description: "按任务和硬件查找 xLLM 模型，对比已记录的平台支持情况，并查看部署指南。"
sidebar:
  order: 20
---
<p class="catalog-intro">为你的任务选择合适的模型。对比文本生成、视觉语言、重排序、图像与视频生成的硬件支持情况，从部署指南开始使用。</p>
<div class="catalog-links">
<a href="/zh/getting_started/quick_start/">快速开始 →</a>
<a href="/zh/hardware/overview/">硬件环境配置 →</a>
<a href="/zh/getting_started/launch_xllm/">启动服务 →</a>
</div>

<nav class="catalog-jumps" aria-label="模型分类">
<a href="#llm"><strong>LLM</strong><span>文本生成</span></a>
<a href="#vlm"><strong>VLM</strong><span>视觉语言</span></a>
<a href="#rerank"><strong>Rerank</strong><span>重排序</span></a>
<a href="#dit"><strong>DiT</strong><span>图像与视频生成</span></a>
</nav>

<div data-catalog-filters></div>

<div class="catalog-legend">
<span><b data-support="supported">✓</b> 支持</span>
<span><b data-support="unsupported">×</b> 未支持</span>
<span><b data-support="unknown">—</b> 未确认</span>
</div>

<section data-model-category="llm">

## LLM

用于对话、推理和文本生成的语言模型。

<div class="catalog-table" tabindex="0" role="region" aria-label="文本生成">

| 模型 / 系列 | Ascend NPU | Cambricon MLU | Hygon DCU | 部署指南 |
| :--- | :---: | :---: | :---: | :--- |
| DeepSeek-V3 / R1 / V3.1 | ❌ | ✅ | ❌ | 指南待补充 |
| DeepSeek-V3.2 | ✅ | ✅ | ❌ | 指南待补充 |
| DeepSeek-V4 | ✅ | ✅ | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/deepseek/deepseek_v4/) |
| DeepSeek-V4.1-Flash-1017 | ✅ | — | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/deepseek/deepseek_v4_1_flash/) |
| Qwen2 / Qwen2.5 / QwQ | ❌ | ✅ | ✅ | 指南待补充 |
| Qwen3 | ✅ | ✅ | ✅ | [部署指南 ↗](/zh/cookbook/autoregressive_models/qwen/qwen3/) |
| Qwen3 MoE | ✅ | ✅ | ✅ | [部署指南 ↗](/zh/cookbook/autoregressive_models/qwen/qwen3/) |
| Qwen3.5 | ✅ | ✅ | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/qwen/qwen3_5/) |
| GLM-5 | ✅ | ✅ | ❌ | [部署指南 ↗](/zh/cookbook/autoregressive_models/glm/glm_5/) |
| GLM-5.1 / GLM-5.2 / GLM-5.3 | ✅ | ✅ | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/glm/glm_5/) |
| GLM-5.3-Flash | ✅ | — | — | [预览版指南 ↗](/zh/cookbook/autoregressive_models/glm/glm_5_3_flash/) |
| GLM-5.4 | ✅ | — | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/glm/glm_5_4/) |
| MiniMax-M3 | ✅ | — | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/minimax/minimax_m3/) |
| MiniMax-M3.1-Flash | ✅ | — | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/minimax/minimax_m3_1_flash/) |

</div>

</section>

<section data-model-category="vlm">

## VLM

用于理解图像与文本的视觉语言模型。

<div class="catalog-table" tabindex="0" role="region" aria-label="视觉语言">

| 模型 / 系列 | Ascend NPU | Cambricon MLU | Hygon DCU | 部署指南 |
| :--- | :---: | :---: | :---: | :--- |
| Qwen2.5-VL | ❌ | ✅ | ✅ | 指南待补充 |
| Qwen3-VL（稠密） | ✅ | ✅ | ✅ | [部署指南 ↗](/zh/cookbook/autoregressive_models/qwen/qwen3_vl/) |
| Qwen3-VL MoE | ❌ | ✅ | ✅ | 指南待补充 |
| GLM-5.3-Flash-VL | ✅ | — | — | [预览版指南 ↗](/zh/cookbook/autoregressive_models/glm/glm_5_3_flash/) |
| MiniMax-M3.1-Flash | ✅ | — | — | [部署指南 ↗](/zh/cookbook/autoregressive_models/minimax/minimax_m3_1_flash/#vlm) |

</div>

</section>

<section data-model-category="rerank">

## Rerank

用于检索结果打分与排序的模型。

<div class="catalog-table" tabindex="0" role="region" aria-label="重排序">

| 模型 / 系列 | Ascend NPU | Cambricon MLU | Hygon DCU | 部署指南 |
| :--- | :---: | :---: | :---: | :--- |
| Qwen3-Reranker | ✅ | ❌ | ❌ | 指南待补充 |

</div>

</section>

<section data-model-category="dit">

## DiT

用于生成图像和视频的扩散模型。

<div class="catalog-table" tabindex="0" role="region" aria-label="图像与视频生成">

| 模型 / 系列 | Ascend NPU | Cambricon MLU | Hygon DCU | 部署指南 |
| :--- | :---: | :---: | :---: | :--- |
| Flux | ✅ | ❌ | ❌ | [部署指南 ↗](/zh/cookbook/diffusion_models/flux/flux/) |
| Flux2 | ✅ | — | — | [部署指南 ↗](/zh/cookbook/diffusion_models/flux/flux2/) |
| Qwen-Image-Edit / Qwen-Image-Edit-2511 | ✅ | — | — | [部署指南 ↗](/zh/cookbook/diffusion_models/qwen_image/qwen_image/) |
| Wan2.1 I2V (Python) | ✅ | — | ❌ | [部署指南 ↗](/zh/cookbook/diffusion_models/wan/wan2_1/) |
| Wan2.2 I2V (Python) | ✅ | — | ❌ | [部署指南 ↗](/zh/cookbook/diffusion_models/wan/wan2_2/) |

</div>

</section>
