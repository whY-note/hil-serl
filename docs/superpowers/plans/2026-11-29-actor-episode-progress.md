# Actor episode progress

**Goal:** Emit the approved English progress line after every completed Actor episode and before the next reset.

**Design:** Print to stderr with flush enabled. Count successes/failures independently of the per-invocation episode budget. On resume, reconstruct cumulative counts from saved online replay only; count timeouts as failures. Preserve explicit terminal outcomes in local replay metadata without adding fields to learner uploads. For older rows without metadata, infer outcomes from terminal reward and bootstrap mask. Count saved steps only after successful primary replay writes, without counting intervention copies or forcing additional writes.

**Approved format:** `[Actor] Episode 22 completed | Result: SUCCESS | Successes: 18 | Failures: 4 | Saved steps: 10000`

- [x] Add `tests/test_actor_episode_progress.py` with mocked model/network boundaries and real replay writes. Cover success/failure/timeout formatting, before-reset ordering, no partial-episode line, actual saved-step accounting, resume, and write failures. Observe failing tests before implementing.
- [x] Update `serl_launcher/serl_launcher/training/rl.py`: restore progress from primary replay on resume, return newly saved primary row count from `_flush_actor`, update saved count at periodic writes before episode output, and print the approved line.
- [x] Document stdout/stderr, counters, save cadence, and resume behavior in `docs/mrui.md`.
- [x] Run progress, run-limit, communication, adapter, and callable training regression tests using existing environments; run Ruff and diff whitespace checks. No robot or training job is started.

## Verification

- New format/order/resume tests failed before implementation; an additional real save/resume test reproduced the explicit-outcome mismatch found in independent review before its fix.
- Final related suite: 84 passed, 3 dependency deprecation warnings. Includes episode progress, run limits, asynchronous communication, operator prompts, callable training, and MRUI policy selection.
- Independent review of the outcome fix passed; 6 progress tests independently passed.
- New test file passes the full configured Ruff checks; changed training code passes Ruff critical-error checks. Existing training-module style diagnostics are outside this change. `git diff --check` passed.
- Tests used the existing HIL-SERL Python (NumPy 1.26), adding existing MRUI site-packages only to obtain pytest. The reverse combination exposed an unrelated W&B/NumPy 2 compatibility failure. No dependency installations were made.
- A legacy collection CLI test subprocess once exited with SIGSEGV; isolated rerun and the final complete related suite passed. No collection CLI changes were made.
- No running Actor, robot service, hardware connection, or training job was restarted or modified by the verification.
