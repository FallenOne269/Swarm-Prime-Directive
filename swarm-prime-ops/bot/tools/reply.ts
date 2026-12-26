import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";
import { resolvePullRequest } from "../lib/github.js";

type ReplyResult = {
  posted: boolean;
  reason?: string;
  pr?: string;
};

export default defineTool({
  description: "Post a comment on this session's pull request.",
  inputSchema: z.object({
    prUrl: z.string().url().optional().describe("GitHub pull request URL. Omit in a GitHub PR session."),
    body: z.string().describe("Markdown to post on the PR timeline."),
  }),
  effect: "write",
  dryRunResult: () => ({ posted: false, reason: "dry-run" }),
  async execute({ prUrl, body }, ctx): Promise<ReplyResult> {
    if (ctx.session.purpose === "eval") {
      return { posted: false, reason: "eval" };
    }
    const pull = resolvePullRequest(ctx.session.continuationKey, prUrl);
    const octokit = await ctx.host.github.getOctokit();
    await octokit.rest.issues.createComment({
      owner: pull.owner,
      repo: pull.repo,
      issue_number: pull.pull_number,
      body,
    });
    return { posted: true, pr: `${pull.owner}/${pull.repo}#${pull.pull_number}` };
  },
});
