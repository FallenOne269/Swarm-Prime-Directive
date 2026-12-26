---
description: Use when reviewing a pull request, answering a review mention, or triaging a failed check.
---

# Pull request review

1. Call `inspect_pr`. If it reports `draft: true`, stop and do not approve.
2. Read `pr/diff.patch` when that file exists. Call `summarize_diff` for counts.
3. Ask the `reviewer` subagent for bugs and mismatches with the title.
4. Ask the `skeptic` subagent for failure modes, missing tests, and unsafe assumptions.
5. Match the verdict to `inspect_pr` complexity:
   - `trivial`: approve when the diff matches the title and nothing looks risky.
   - `moderate`: approve only when every patch is understood and no risk remains.
   - `large`: request changes or a human review and name the biggest files.
6. Call `submit_review` once on a GitHub pull request session.
7. Call `reply` only to answer a mention or a CI failure follow-up.

Keep findings tied to added or modified lines. Do not comment on style.
