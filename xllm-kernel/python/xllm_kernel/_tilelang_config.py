# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Shared pass settings for the Ascend TileLang programs."""

DEFAULT_ASCEND_PASS_CONFIGS = {
    # Use raw pass-config strings to avoid hard dependency on
    # tilelang.PassConfigKey export timing/version.
    "tl.ascend_auto_sync": True,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": True,
    "tl.ascend_auto_cv_combine": True,
}
