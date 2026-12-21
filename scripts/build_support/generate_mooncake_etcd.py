# Copyright 2026 The xLLM Authors.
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

"""Generate lazy C entry points from Mooncake's cgo export declarations."""

import re
import sys
from pathlib import Path


def _generate(header: str) -> str:
    wrappers = []
    for result, name, params in re.findall(r"^extern (GoInt|void) (\w+)\(([^()]*)\);", header, re.MULTILINE):
        # cgo names every parameter and uses (void) for an empty argument list.
        args = [] if params == "void" else re.findall(r"(\w+)\s*(?=,|$)", params)
        wrappers.append(f"""extern "C" {result} {name}({params}) {{
  static const auto fn = reinterpret_cast<decltype(&{name})>(load_etcd_symbol("{name}"));
  return fn({", ".join(args)});
}}
""")
    if not wrappers:
        raise ValueError("No Mooncake etcd exports found in the cgo header")
    return "\n".join(wrappers)


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(_generate(source.read_text(encoding="utf-8")), encoding="utf-8")
