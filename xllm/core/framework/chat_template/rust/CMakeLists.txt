# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
include(cargo_library)

cargo_library(
  NAME
    rust_chat_renderer
  HDRS
    renderer.h
)
