## What this changes

## Category

Pick one. A PR that needs more than one should be split.

- [ ] **A: pure refactor.** No numerical change. No baseline or xfail touched.
- [ ] **B: crash to working.** Something that raised now works. The matching `xfail` is removed. No previously valid output changes.
- [ ] **C: science change.** Valid inputs give different numbers. Approved by the maintainer, with a "Changed results" entry in `CHANGELOG.md` and a regenerated baseline whose reason is in `tests/golden/CHANGES.md`.
- [ ] **New capability.** New configurations added to `tests/golden/configs.py`, with no existing baseline changed.
- [ ] **Documentation.** Only documents change: no code, tests or results.

## Checks

- [ ] `pytest` passes locally.

## Who did what

With or without AI. See [`AI_POLICY.md`](https://github.com/nespinoza/juliet/blob/dev/AI_POLICY.md).

- **Responsible:** the person who answers for this PR
- **Work by people:** for example, who ran the fits
- **Decisions and approvals:** who approved what, and when
- **AI assistance:** the tool, its model (or "model not available") and what it did (or "none")
- [ ] **`AGENTS.md`:** the AI agents that helped with this PR were given this file, and I checked that the PR follows it, except for: [insert here the points that were not followed, and why; if there are none, delete from "except for"]. I am responsible for this statement. (Or "no AI used".)
- **Existing tests or validation files changed:** each file, why, and who approved it (or "none")
- **Approved to merge:** who and when
