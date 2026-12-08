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
    pack_uniform_decode_tokens as kernel_impl,
)
from xllm.python.kernels_npu.tilelang import (
    utils as tilelang_utils,
)
from xllm.python.kernels_npu.tilelang.pack_uniform_decode_tokens import (
    build_pack_uniform_decode_tokens_kernel,
)

from ....common.spec import DispatchField, TilelangKernel, register_kernel

DEPENDENCY_MODULES = (kernel_impl, tilelang_utils)


@register_kernel
class PackUniformDecodeTokensKernel(TilelangKernel):
    DISPATCH_SCHEMA = [DispatchField("query_width", "int32")]
    SPECIALIZATIONS = [
        {"variant_key": f"token_w{query_width}", "query_width": query_width}
        for query_width in tilelang_utils.SUPPORTED_PACKED_DECODE_WIDTHS
    ]

    @staticmethod
    def generate_source(query_width: int) -> str:
        tilelang.disable_cache()
        kernel = build_pack_uniform_decode_tokens_kernel(query_width)
        with tilelang.tvm.transform.PassContext(opt_level=3, config=tilelang_utils.DEFAULT_ASCEND_PASS_CONFIGS):
            lowered = tilelang.engine.lower(kernel)
        return lowered.kernel_source
