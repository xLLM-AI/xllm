#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Generate MiniMax-H3 T2VA conditioning.pt files for the 50 VBench prompts.

Mirrors the official diffusers modular pipeline text-encoder step
(MiniMaxH3TextEncoderStep / get_qwen3vl_prompt_embeds):
  * prompt tokenized verbatim, add_special_tokens=False (no chat template)
  * Qwen3-VL conditioner, hidden_states[50] (pre-norm, BF16) -> [1, L, 5120]
  * text_token_tags = all 1 (text_tag=1)

Output per sample (seed = 42 + id): conditioning_<id>.pt with keys
  prompt (str), prompt_embed (BF16 [1,L,5120]), prompt_token_tags (INT64 [L])
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

TEXT_ENCODER_LAYER = 50
HIDDEN_SIZE = 5120


def encode_prompt(prompt: str, tokenizer, processor, encoder, device) -> tuple[torch.Tensor, list[int]]:
    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise ValueError("empty prompt tokenization")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    mm_token_type_ids = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device)
    with torch.inference_mode():
        outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
            output_hidden_states=True,
            logits_to_keep=1,
        )
    embeds = outputs.hidden_states[TEXT_ENCODER_LAYER]
    if tuple(embeds.shape[1:]) != (len(token_ids), HIDDEN_SIZE):
        raise ValueError(f"unexpected prompt_embed shape {tuple(embeds.shape)}")
    tags = [1] * len(token_ids)
    return embeds.to(torch.bfloat16).cpu(), tags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/models/MiniMax-H3")
    ap.add_argument("--samples-json", default="/work/task/vbench50_seed42.json")
    ap.add_argument("--out-dir", default="/work/conditioning")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-id", type=int, default=-1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = ["samples"]
    if args.only_id >= 0:
        samples = [s for s in samples if s["id"] == args.only_id]
    if args.num_shards > 1:
        samples = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard_index]
    if args.limit:
        samples = samples[: args.limit]
    device = torch.device(args.device)
    if device.type == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)

    t0 = time.time()
    tokenizer = Qwen2TokenizerFast.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    processor = Qwen3VLProcessor.from_pretrained(model_dir / "processor", local_files_only=True)
    print(f"[{time.strftime('%H:%M:%S')}] loading text encoder on {device} ...", flush=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir / "text_encoder", dtype=torch.bfloat16, local_files_only=True
    )
    encoder.eval()
    encoder = encoder.to(device)
    print(f"[{time.strftime('%H:%M:%S')}] encoder loaded in {time.time() - t0:.1f}s", flush=True)

    for idx, sample in enumerate(samples):
        sid = int(sample["id"])
        out_path = out_dir / f"conditioning_{sid}.pt"
        if out_path.exists():
            print(f"[{idx + 1}/{len(samples)}] id={sid} exists, skip", flush=True)
            continue
        ts = time.time()
        prompt = sample["prompt"]
        if device.type == "npu":
            torch.npu.set_device(device)
        embeds, tags = encode_prompt(prompt, tokenizer, processor, encoder, device)
        torch.save(
            {
                "prompt": prompt,
                "prompt_embed": embeds,
                "prompt_token_tags": torch.tensor(tags, dtype=torch.long),
            },
            out_path,
        )
        print(
            f"[{idx + 1}/{len(samples)}] id={sid} tokens={len(tags)} "
            f"shape={tuple(embeds.shape)} dtype={embeds.dtype} dt={time.time() - ts:.2f}s",
            flush=True,
        )
    print(f"done {len(samples)} samples in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
