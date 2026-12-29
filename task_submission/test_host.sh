#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
# Run from the Python environment containing torch. Requires C++20 and glog.
set -eo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
torch_root=$(python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
# Only the unused checkpoint parser is declared here. Include and run the
# original scheduler header, with no copy of its sampling code or private data.
mkdir -p "$work/core/framework/model_loader" "$work/core/util"
cat > "$work/core/framework/model_loader/dit_model_loader.h" <<'HEADER'
#pragma once
#include <string>
namespace xllm {
class DiTFolderLoader final {
 public:
  std::string model_weights_path() const;
};
}
HEADER
cat > "$work/core/util/json_reader.h" <<'HEADER'
#pragma once
#include <optional>
#include <string>
namespace xllm {
class JsonReader final {
 public:
  bool parse(const std::string&);
  template <typename T>
  std::optional<T> value(const std::string&) const;
};
}
HEADER
"${CXX:-g++}" -std=c++20 -O1 -pthread -DH3_TEST_NATIVE \
  -D_GLIBCXX_USE_CXX11_ABI="$abi" -I"$work" -Ixllm \
  -isystem "$torch_root/include" -isystem "$torch_root/include/torch/csrc/api/include" \
  task_submission/test_h3.cpp -L"$torch_root/lib" -Wl,-rpath,"$torch_root/lib" \
  -ltorch -ltorch_cpu -lc10 -lglog -o "$work/test_h3"
OMP_NUM_THREADS=2 "$work/test_h3"
