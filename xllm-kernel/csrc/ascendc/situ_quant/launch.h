// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
#pragma once

#include <cstdint>

void launch_situ_quant(void* stream,
                       uint8_t* x,
                       uint8_t* y,
                       uint8_t* scales,
                       uint32_t token_count,
                       uint32_t intermediate_size,
                       uint32_t stride,
                       float beta,
                       float limit);
