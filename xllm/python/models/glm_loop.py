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

"""Legacy imports for GLM-5.4 target and draft models."""

from xllm.python.models.glm5_4 import Glm54ForCausalLM as GlmLoopForCausalLM
from xllm.python.models.glm5_4_mtp import Glm54MtpForCausalLM as GlmLoopMtpForCausalLM

__all__ = ["GlmLoopForCausalLM", "GlmLoopMtpForCausalLM"]
