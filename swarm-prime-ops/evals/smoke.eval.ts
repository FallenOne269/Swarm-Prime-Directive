import { defineEval, includes } from "@grok/agent-sdk/evals";

const OPENED = [
  "GitHub pull request trigger: FallenOne269/Agentic-AI-Factory#12",
  "Action: opened",
  "PR: https://github.com/FallenOne269/Agentic-AI-Factory/pull/12",
  "Title: Add health check",
  "Head: feat/health (aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa)",
  "Base: main",
  "Author: sam",
  "",
  "Read pr/diff.patch. Call inspect_pr, then submit_review once.",
].join("\n");

export default defineEval({
  tags: ["smoke"],
  cases: [
    {
      id: "review",
      description: "A small pull request is inspected and a review is submitted.",
      async test(t) {
        await t.send(OPENED, {
          workspaceFiles: {
            "pr/diff.patch": [
              "diff --git a/app/health.ts b/app/health.ts",
              "+export function health() { return { ok: true }; }",
            ].join("\n"),
            "pr/head.sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          },
          stubs: {
            inspect_pr: {
              output: {
                url: "https://github.com/FallenOne269/Agentic-AI-Factory/pull/12",
                title: "Add health check",
                draft: false,
                author: "sam",
                base: "main",
                head: "feat/health",
                headSha: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                additions: 1,
                deletions: 0,
                changedFiles: 1,
                complexity: "trivial",
                files: [
                  {
                    path: "app/health.ts",
                    additions: 1,
                    deletions: 0,
                    patch: "+export function health() { return { ok: true }; }",
                  },
                ],
                checks: { failing: [], pending: [], items: [] },
              },
            },
            submit_review: {
              output: { posted: false, reason: "eval", verdict: "approve" },
            },
          },
        });
        t.succeeded();
        t.toolOrder(["inspect_pr", "submit_review"]);
        t.calledTool("inspect_pr", { status: "completed", count: 1 });
        t.calledTool("submit_review", {
          input: { verdict: "approve" },
          status: "completed",
          count: 1,
        });
        t.check(t.reply, includes(/approve/i));
      },
    },
  ],
});
