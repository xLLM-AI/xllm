# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Which of this family's CANN operators the installed package exports."""

from importlib.util import find_spec

from xllm_kernel.ops.attention.dsa.indexer import CANN_BINDINGS

if find_spec("cann_ops_transformer") is None:
    MISSING_OPERATORS: tuple[str, ...] = tuple(name for _, name, _ in CANN_BINDINGS)
else:
    import cann_ops_transformer

    # The package binds its operators lazily, so only its export list has them
    # before the first lookup.
    _EXPORTED = frozenset(dir(cann_ops_transformer))
    MISSING_OPERATORS = tuple(name for _, name, _ in CANN_BINDINGS if name not in _EXPORTED)
