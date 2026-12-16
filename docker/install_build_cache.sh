#!/usr/bin/env bash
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

set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mooncake="$root/third_party/Mooncake/mooncake-common"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Keep the source pin and archive checksum owned by Mooncake.
recipe="$mooncake/FindYLT.cmake"
commit=$(sed -nE 's/^set\(YLT_COMMIT ([0-9a-f]{40})\)$/\1/p' "$recipe")
checksum=$(sed -nE 's/.*SHA256=([0-9a-f]{64}).*/\1/p' "$recipe")
if [[ -z "$commit" || -z "$checksum" ]]; then
    echo "Cannot read yalantinglibs commit and checksum from $recipe" >&2
    exit 1
fi
curl -fsSL --retry 3 --max-time 300 -o "$work/ylt.tar.gz" \
    "https://codeload.github.com/alibaba/yalantinglibs/tar.gz/$commit"
echo "$checksum  $work/ylt.tar.gz" | sha256sum -c -
ylt_source="$XLLM_YLT_CACHE/$(sha256sum "$recipe" | cut -d' ' -f1)"
mkdir -p "$ylt_source"
tar -xzf "$work/ylt.tar.gz" -C "$ylt_source" --strip-components=1

# Mirror the Go wrapper builds, including test imports pulled in by tidy.
# k8s-lease generates go.sum, so run in writable copies of the bind mounts.
for backend in etcd k8s-lease; do
    cp -r "$mooncake/$backend" "$work/"
    go -C "$work/$backend" mod tidy
done

target=$(rustc -vV | sed -n 's/^host: //p')
for crate in chat_template/rust state_dict/safetensors tokenizer/tokenizers; do
    cargo fetch --locked --target "$target" \
        --manifest-path "$root/xllm/core/framework/$crate/Cargo.toml"
done
