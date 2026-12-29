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
python3 -c '
import json, sys
from pathlib import Path

def decode_git_path(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == "\\"" and raw[-1] == "\\"":
        raw = bytes(raw[1:-1], "utf-8").decode("unicode_escape")
    if raw.startswith("a/") or raw.startswith("b/"):
        raw = raw[2:]
    return raw

def path_from_diff_header(line: str) -> str:
    rest = line[len("diff --git "):]
    if rest.startswith("\\""):
        parts = []
        current = []
        quoted = False
        escape = False
        for char in rest:
            if escape:
                current.append(char)
                escape = False
                continue
            if char == "\\\\" and quoted:
                current.append(char)
                escape = True
                continue
            if char == "\\"":
                quoted = not quoted
                current.append(char)
                if not quoted:
                    parts.append("".join(current))
                    current = []
                continue
            if char == " " and not quoted:
                if current:
                    parts.append("".join(current))
                    current = []
                continue
            current.append(char)
        if current:
            parts.append("".join(current))
        chosen = parts[-1] if parts else rest
        return decode_git_path(chosen)
    marker = " b/"
    index = rest.rfind(marker)
    if index != -1:
        return rest[index + len(marker):]
    parts = rest.split(" ")
    return decode_git_path(parts[-1] if parts else rest)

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
in_hunk = False
for line in text.splitlines():
    if line.startswith("diff --git "):
        if current is not None:
            files.append(current)
        current = {"path": path_from_diff_header(line), "additions": 0, "deletions": 0}
        in_hunk = False
        continue
    if current is None:
        continue
    if line.startswith("@@"):
        in_hunk = True
        continue
    if not in_hunk:
        continue
    if line.startswith("+"):
        current["additions"] += 1
        adds += 1
    elif line.startswith("-"):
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
'
`,
});
