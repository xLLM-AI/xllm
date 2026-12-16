# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
include(../torch_module.cmake)
target_sources(fabric_block_copy PRIVATE block_transfer.cpp)
