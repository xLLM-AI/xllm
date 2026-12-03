# Custom Code Style

Project-specific coding style for xllm. The reviewer **MUST** enforce these style.

This guide is split by language. Read this file for the rules shared by all
languages, then read the guide for each language you are editing or reviewing:

| Language | Guide                                                      |
|----------|------------------------------------------------------------|
| C++      | [custom-code-style-cpp.md](custom-code-style-cpp.md)       |
| Python   | [custom-code-style-python.md](custom-code-style-python.md) |

---

## 1. File & Header Rules

- **Copyright header required** on all new files. Use the correct year matching the file creation date.

```cpp
/* Copyright 2025 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
...
==============================================================================*/
```

---

## 2. Online Serving Failures and Fallbacks

- **Prefer the let-it-crash principle for unexpected failures in online execution paths.** Model execution, graph capture/replay, device operations, and runtime state updates should normally let unexpected exceptions propagate instead of catching them and continuing the request.
- **Do not introduce `try/catch` or `try/except` casually in online execution paths.** In particular, do not swallow an exception, retry the operation, fall back to another execution path, or keep serving from state that may already be partially modified.
- **Do not introduce fallback code casually.** A fallback is appropriate only when it is an explicitly supported path selected before execution through observable conditions, and both paths have defined and tested semantics. It must not be used to mask a correctness issue, unsupported state, or failed operation.
- Express expected unsupported conditions through explicit validation, `Status`, or return values before mutating execution state. Do not use exceptions as normal capability detection.
- Exception handling remains valid at required process, RPC, C ABI, untrusted-input, or third-party API boundaries. Such handlers must catch the narrowest practical exception, preserve the failure signal, and must not pretend that a partially failed online operation succeeded.

```cpp
// Good: choose a supported path before execution starts.
if (!graph_supported(params)) {
  return forward_eager(model, params);
}
return forward_graph(model, params);

// Bad: graph execution may have modified runtime state before failing.
try {
  return forward_graph(model, params);
} catch (...) {
  return forward_eager(model, params);
}
```

## 3. Contracts and Reuse

- **Fail-fast validation.** Reject invalid inputs and unsupported
  configurations at the earliest owning boundary with enough information to
  decide, before expensive work, side effects, or asynchronous handoff.
  Preserve established error precedence. Omit redundant checks and assertions
  for invariants already guaranteed by the type or validated input. Verify the
  invariant on every supported path, including after intervening state changes.
- **Boolean simplification.** Remove redundant predicates whose truth value is
  implied by another term in the condition or by preceding control flow.
  Preserve required side effects and short-circuit behavior.
- **Minimal interfaces.** Pass only independent inputs. Do not pass or accept
  parameters that the callee can derive from its arguments or owned state.
  Derive those values inside the function. Keep distinct inputs, such as a
  valid length that a padded view does not carry.
- **API reuse.** Reuse existing xLLM APIs and extension points, standard
  library facilities, and APIs from existing dependencies. Verify ownership,
  failure semantics, and execution cost when substituting an implementation.
- **Rule of Three.** When the same behavior is needed in three or more
  production locations, consolidate it before adding a third copy. Reuse the
  API that owns the behavior or extract a shared implementation at the
  narrowest common owner. Verify that the sites share the same contract and
  preserve hot-path performance.

## 4. Naming

Use established domain terminology. Keep terms consistent across layers while
the meaning and unit stay the same.

For example, prefer `batch`, `request`, `token`, `block`, `page`, or `slot`
rather than `row`. Prefer `layout` rather than `plan` for shape, strides, or
storage mapping. Prefer `metadata` rather than `spec` for descriptive data
passed to an operation.

## 5. Comments and Tests

- Skip comments and tests for straightforward logic. Document non-obvious
  constraints.
- **Regression coverage.** Add focused tests for observable behavior or
  regressions that existing coverage would miss. Verify the intended execution
  path when a fallback could also pass.
- **Test scaffolding.** Exercise production entry points. Keep fixtures, stubs,
  and helpers used only by tests in test targets. Check registries and other
  indirect callers before classifying production code as test-only.
