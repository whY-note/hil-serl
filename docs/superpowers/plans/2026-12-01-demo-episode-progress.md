# Demo episode progress

**Goal:** Print the approved English line after each completed demo episode: `[Demo] Episode 1 SUCCESS | Successes: 1 | Failures: 0`.

**Design:** Directory collection prints after durable publication and before the next reset, to stderr with flushing. Restore counts from validated existing episode packets under the writer lock; retain maximum-file-number numbering, count timeouts as failures, and leave per-invocation budgets and return values unchanged. Legacy collection prints session counts. Partial episodes and failed publications do not produce completion lines.

- [x] Add tests for the three outcomes, before-reset ordering, resumed counts with numbering gaps, incomplete episodes, failed publication, and legacy collection; observe the missing-output failures.
- [x] Reuse episode validation for writer startup statistics and replay loading in `demo_collection.py`; add the approved progress line in `collection.py`.
- [x] Document output in `docs/mrui.md`; run demo persistence, callable training, and run-limit regressions and review the changed code.

**Verification:** 70 related tests passed (69 in the sandbox, plus the existing localhost timeout test outside it). Three existing dependency deprecation warnings. Use the HIL-SERL Python and append MRUI site-packages for pytest so the HIL-SERL NumPy stays first. Independent review found no issues and separately passed all 24 demo progress/persistence tests. No robot service or collection process was started.
