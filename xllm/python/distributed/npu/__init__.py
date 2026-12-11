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

"""NPU-specific collective implementations."""

from xllm.python.distributed.npu.hccl import (
    all_gather_on_current_stream,
    all_reduce_on_current_stream,
    matmul_reduce_scatter_on_current_stream,
    reduce_scatter_on_current_stream,
    tp_group_options,
)

__all__ = [
    "all_gather_on_current_stream",
    "all_reduce_on_current_stream",
    "matmul_reduce_scatter_on_current_stream",
    "reduce_scatter_on_current_stream",
    "tp_group_options",
]
