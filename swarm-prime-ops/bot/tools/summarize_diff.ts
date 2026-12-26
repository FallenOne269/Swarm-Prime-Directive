import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";

export default defineTool({
  description: "Count files, additions, and deletions in the workspace pull request diff.",
  execution: "agent",
  inputSchema: z.object({
    path: z.string().optional().describe("Diff path relative to the workspace. Defaults to pr/diff.patch."),
  }),
  script: `#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import json, sys
from pathlib import Path

args = json.load(sys.stdin)
path = Path(args.get("path") or "pr/diff.patch")
if not path.is_file():
    print(json.dumps({"ok": False, "error": f"missing {path}"}))
    raise SystemExit(0)

text = path.read_text(encoding="utf-8", errors="replace")
files = []
current = None
adds = 0
dels = 0
for line in text.splitlines():
    if line.startswith("diff --git "):
        if current is not None:
            files.append(current)
        parts = line.split(" ")
        name = parts[-1][2:] if parts[-1].startswith("b/") else parts[-1]
        current = {"path": name, "additions": 0, "deletions": 0}
        continue
    if current is None:
        continue
    if line.startswith("+") and not line.startswith("+++"):
        current["additions"] += 1
        adds += 1
    elif line.startswith("-") and not line.startswith("---"):
        current["deletions"] += 1
        dels += 1
if current is not None:
    files.append(current)

print(json.dumps({
    "ok": True,
    "path": str(path),
    "filesChanged": len(files),
    "additions": adds,
    "deletions": dels,
    "files": files[:50],
}))
PY
`,
});
