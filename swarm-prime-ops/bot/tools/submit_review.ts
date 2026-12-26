import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";
import { resolvePullRequest } from "../lib/github.js";

type SubmitReviewResult = {
  posted: boolean;
  reason?: string;
  verdict: "approve" | "request_changes";
  pr?: string;
};

export default defineTool({
  description: "Post the review decision on this session's pull request. Call once.",
  inputSchema: z.object({
    prUrl: z.string().url().optional().describe("GitHub pull request URL. Omit in a GitHub PR session."),
    verdict: z.enum(["approve", "request_changes"]),
    summary: z.string().describe("One or two sentences explaining the verdict."),
  }),
  effect: "write",
  dryRunResult: ({ verdict }) => ({ posted: false, reason: "dry-run", verdict }),
  async execute({ prUrl, verdict, summary }, ctx): Promise<SubmitReviewResult> {
    if (ctx.session.purpose === "eval") {
      return { posted: false, reason: "eval", verdict };
    }
    const pull = resolvePullRequest(ctx.session.continuationKey, prUrl);
    const event = verdict === "approve" ? "APPROVE" : "REQUEST_CHANGES";
    const octokit = await ctx.host.github.getOctokit();
    await octokit.rest.pulls.createReview({
      ...pull,
      event,
      body: summary,
    });
    return {
      posted: true,
      verdict,
      pr: `${pull.owner}/${pull.repo}#${pull.pull_number}`,
    };
  },
});
