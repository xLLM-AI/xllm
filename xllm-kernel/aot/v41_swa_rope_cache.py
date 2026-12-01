# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
from compiler.tilelang.common.spec import DispatchField, TilelangKernel, register_kernel
from xllm_kernel import _tilelang_config as utils
from xllm_kernel.ops.attention.dsv41._tilelang import v41_partial_rope

DEPENDENCY_MODULES = (v41_partial_rope, utils)


@register_kernel
class V41SwaRopeCacheKernel(TilelangKernel):
    KERNEL_NAME = "v41_swa_rope_cache"
    DISPATCH_SCHEMA = [DispatchField("head_dim", "int32")]
    SPECIALIZATIONS = [{"variant_key": "d512", "head_dim": 512}]

    @staticmethod
    def generate_source(head_dim: int) -> str:
        if head_dim != 512:
            raise ValueError(f"Unsupported V4.1 SWA cache head dimension {head_dim}")
        tilelang.disable_cache()
        func = v41_partial_rope.build_v41_swa_rope_cache_kernel(head_dim, utils.detect_vec_core_num())
        configs = {
            **v41_partial_rope.PASS_CONFIGS,
            "tl.ascend_auto_cross_core_sync": False,
            "tl.ascend_auto_cv_combine": False,
        }
        with tilelang.tvm.transform.PassContext(opt_level=3, config=configs):
            return tilelang.engine.lower(func).kernel_source
