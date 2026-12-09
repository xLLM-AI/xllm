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

import os
from pathlib import Path

import pytest
import torch
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, WanRMS_norm
from safetensors import safe_open

from xllm.python.dit.models.vaes.wan_vae import _WanCausalConv3d, _WanRMSNorm, load_vae
from xllm.python.dit.parallel import load_component_weights


@pytest.fixture(params=["cpu", "npu:0"])
def device(request: pytest.FixtureRequest) -> torch.device:
    if request.param.startswith("npu") and os.environ.get("XLLM_TEST_NPU") != "1":
        pytest.skip("requires an idle NPU")
    if request.param.startswith("npu"):
        import torch_npu

        # The LLM test bootstrap enables private formats; the embedded DiT
        # worker uses ND tensors for the FP32 VAE.
        previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
        torch.npu.config.allow_internal_format = False
        request.addfinalizer(lambda: setattr(torch.npu.config, "allow_internal_format", previous == b"enable"))
    return torch.device(request.param)


@pytest.mark.parametrize("frames", [1, 5, 9])
@torch.no_grad()
def test_encode_decode_preserve_chunks_and_reset_cache(tmp_path: Path, device: torch.device, frames: int) -> None:
    torch.manual_seed(21)
    reference = AutoencoderKLWan(
        base_dim=32,
        decoder_base_dim=32,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        z_dim=2,
        latents_mean=[0.0, 0.0],
        latents_std=[1.0, 1.0],
    ).eval()
    reference.save_pretrained(tmp_path)
    # Compare against the pre-existing xLLM convolution path, isolating the
    # output accumulation and normalization changes from spatial padding.
    for name, layer in reference.named_modules():
        if isinstance(layer, WanCausalConv3d):
            replacement = _WanCausalConv3d(layer)
            replacement.load_state_dict(layer.state_dict())
            reference.set_submodule(name, replacement)
    with safe_open(tmp_path / "diffusion_pytorch_model.safetensors", framework="pt", device="cpu") as shard:
        load_component_weights(reference, [shard], device, lambda _: torch.float32)
        model = load_vae(str(tmp_path), [shard], device).eval()
    assert model.state_dict().keys() == reference.state_dict().keys()
    for repeat in range(2):
        pixels = torch.randn(1, 3, frames, 64, 64, device=device)
        if repeat == 1:
            pixels[:, :, 1:] = 0
        expected = reference.encode(pixels).latent_dist
        actual = model.encode(pixels, return_dict=False)[0]
        torch.testing.assert_close(actual.parameters, expected.parameters, rtol=0, atol=0)
        latent = torch.randn_like(actual.mean)
        expected_video = reference.decode(latent).sample
        actual_video = model.decode(latent, return_dict=False)[0]
        torch.testing.assert_close(actual_video, expected_video, rtol=0, atol=0)
        assert actual_video.shape == pixels.shape
        assert all(entry is None for entry in model._feat_map + model._enc_feat_map)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("channel_first", [False, True])
@torch.no_grad()
def test_fp32_normalization_keeps_rounding(device: torch.device, bias: bool, channel_first: bool) -> None:
    torch.manual_seed(43)
    reference = WanRMS_norm(16, channel_first=channel_first, images=False, bias=bias).to(device)
    model = _WanRMSNorm(16, channel_first=channel_first, images=False, bias=bias).to(device)
    reference.gamma.normal_()
    if bias:
        reference.bias.normal_()
    model.load_state_dict(reference.state_dict())
    shape = (2, 16, 3, 4, 5) if channel_first else (2, 3, 4, 5, 16)
    for scale in (0.0, 1e-15, 1.0, 1e8):
        values = torch.randn(shape, device=device) * scale
        saved = values.clone()
        torch.testing.assert_close(model(values), reference(values), rtol=0, atol=0)
        torch.testing.assert_close(values, saved, rtol=0, atol=0)
