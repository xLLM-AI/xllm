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

import tilelang

from xllm.python.kernels_npu.tilelang import (
    decode_paged_attention_tiling_update as kernel_impl,
)
from xllm.python.kernels_npu.tilelang import (
    utils as tilelang_utils,
)

from ....common.spec import DispatchField, TilelangKernel, register_kernel

DEPENDENCY_MODULES = (kernel_impl, tilelang_utils)


@register_kernel
class DecodePagedAttentionTilingUpdateKernel(TilelangKernel):
    DISPATCH_SCHEMA = [DispatchField("dtype", "dtype")]
    SPECIALIZATIONS = [{"variant_key": "int32", "dtype": "int32"}]

    @staticmethod
    def generate_source(dtype: str) -> str:
        tilelang.disable_cache()
        kernel = kernel_impl.build_decode_paged_attention_tiling_update_kernel(dtype)
        with tilelang.tvm.transform.PassContext(opt_level=3, config=tilelang_utils.DEFAULT_ASCEND_PASS_CONFIGS):
            lowered = tilelang.engine.lower(kernel)
        return lowered.kernel_source
