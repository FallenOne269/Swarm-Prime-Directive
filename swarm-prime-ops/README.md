# swarm-prime-ops

GitHub pull request agent for:

- `FallenOne269/superhumanhoodlum`
- `FallenOne269/RFAI-Complete-Works`
- `FallenOne269/RFM-Recursive-Fractal-Mind-`
- `FallenOne269/Agentic-AI-Factory`

On open, reopen, synchronize, or ready-for-review, the agent seeds `pr/diff.patch`, inspects the pull request, and posts a review. Mentions of `@swarm-prime-ops` get a reply. A failed check suite starts a triage turn.

Cursor's GitHub App must be installed on each watched repository for the team.

`@grok/agent-sdk` and `@cursor/sdk` use the Cursor SDK License in each package's `LICENSE.md` and Cursor's Terms of Service. Direct dependency versions are pinned in `package.json`. `npm install` writes `package-lock.json` locally; that lockfile is not committed.

## Local checks

```bash
npx --yes "@grok/agent-sdk@0.8.7" validate --dir .
npx --yes "@grok/agent-sdk@0.8.7" info --dir . --json
npx --yes "@grok/agent-sdk@0.8.7" tool call list_watched_repos --dir . --input '{}'
npx tsc --noEmit
```
