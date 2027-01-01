<!--
Use "<type>: <description>." for the PR title and each commit subject.
Start the English description with a verb and use at least four words.
For example, `bugfix: release KV cache blocks after request cancellation.`
-->

## Motivation

<!--
What problem does this solve? For a bug, explain the root cause.
Link related issues or PRs. Use "Fixes #123" if this PR closes the issue.
-->

## Changes

<!--
Summarize the approach and the components or backends it affects.
Call out any breaking changes, migration steps, or areas that need careful review.
-->

## Testing and Results

<!--
Give the commands or reproduction steps and the observed results.
For a bug fix, show how the same steps behaved before and after the fix.
For code changes, run `python setup.py build test` on the affected backends.
Report results by device and explain any skipped checks.

Include the model and configuration when reporting inference results.
- If outputs may change, compare accuracy against a baseline on the same dataset.
- If performance may change, compare latency or throughput before and after on the same workload.
-->

<details>
<summary>PR Checklist</summary>

<!-- To set up the hooks, run `pip install pre-commit` and `pre-commit install`. -->

- [ ] The PR title and commit subjects follow the [xLLM commit format](https://github.com/xLLM-AI/xllm/blob/main/scripts/lint/check-commit-msg.sh).
- [ ] I reviewed the diff, including AI-assisted changes, against the [xLLM style guide](https://github.com/xLLM-AI/xllm/blob/main/.agents/skills/code-review/references/custom-code-style.md).
- [ ] I rebased onto the latest target branch (usually `main`).
- [ ] `pre-commit run --all-files` passed.
- [ ] I added or updated tests where needed and documented any user-facing changes.

</details>
