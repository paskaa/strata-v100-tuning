**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

<!--
Read CONTRIBUTING.md first. Lead with the problem and the result, not a file-by-file list.
Placeholders below are not test results: replace them with what you observed, or write "none".
-->

## Problem and result
<!-- What triggered this change. How it behaves before and after. -->

## Related discussion
<!-- The issue URL and the maintainer's agreement on scope, when the change needs one (features, refactors, defaults). Write "none" if not applicable. -->

## Approach
<!-- Why this fix. Compatibility effects. Keep unrelated cleanup out of the PR. -->

## Validation
<!-- Exact commands, the revision and the environment tested, what you saw. Keep the three lists apart. -->

**Passed:**
<!-- command, revision/environment, observed result, log -->

**Failed:**
<!-- command and failure, or "none observed" -->

**Not run:**
<!-- check, why, and what stays unverified (for example CUDA, HIP, SYCL or Metal builds you could not do) -->

## Contracts (check the ones this PR touches; delete the rest)
<!-- Each contract names its own doc and its own check. `python tools/check_contracts.py` verifies the links. -->
- [ ] Kernel change: follows [src/kernels/KERNEL_CONTRACT.md](../src/kernels/KERNEL_CONTRACT.md) (planted control included)
- [ ] Error wording: [docs/ERROR_WORDING_CONTRACT.md](../docs/ERROR_WORDING_CONTRACT.md) table + `test_wording_contract_single_point` updated, client impact stated
- [ ] Tuning numbers: [docs/OPTIMIZATION_LEDGER.md](../docs/OPTIMIZATION_LEDGER.md) row added with machine/config/source
- [ ] New model family: page follows [docs/MODEL_RECIPE_TEMPLATE.md](../docs/MODEL_RECIPE_TEMPLATE.md)
- [ ] Compaction behavior: [docs/COMPACTION_CONTRACT.md](../docs/COMPACTION_CONTRACT.md) still holds

## Limits
<!-- Known limitations or remaining work. -->
