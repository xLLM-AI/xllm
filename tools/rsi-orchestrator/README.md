# RSI Orchestrator (Design Draft)

This directory contains the design draft for the AI-native autonomous R&D orchestration framework for Ascend model optimization.

The design covers:

- intent intake and no-assumption execution contracts;
- persistent run state, event logs, checkpoints and hard-kill recovery;
- isolated multi-agent contexts and structured handoffs;
- independent verification from raw evidence and SHA256;
- defect/retry loops with an experience store;
- config-driven xLLM and vLLM/OpenAI-compatible adapters without model or topology hardcoding.

See [`docs/design.md`](docs/design.md) for the full design and [`reports/preflight-a3-slice.json`](reports/preflight-a3-slice.json) for a measured preflight blocker report from the current small A3 slice.

This PR is a design draft. The production implementation, F1–F7/E1 automation, and real 8-die/P4D4 model evidence will be added to the companion task deliverable before requesting merge into xLLM.
