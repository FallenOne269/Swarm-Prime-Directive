import { createHash } from "node:crypto";
import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";
import { requireGitHubPullRequestSession } from "../lib/github.js";

type ReplyResult = {
  posted: boolean;
  reason?: string;
  pr?: string;
};

export default defineTool({
  description: "Post a comment on this session's pull request.",
  inputSchema: z.object({
    body: z.string().describe("Markdown to post on the PR timeline."),
  }),
  effect: "write",
  dryRunResult: () => ({ posted: false, reason: "dry-run" }),
  async execute({ body }, ctx): Promise<ReplyResult> {
    if (ctx.session.purpose === "eval") {
      return { posted: false, reason: "eval" };
    }
    const pull = requireGitHubPullRequestSession(ctx.session.continuationKey);
    const digest = createHash("sha256").update(body).digest("hex");
    const dedupeKey = `reply:${pull.owner}/${pull.repo}#${pull.pull_number}:${digest}`;
    const existing = await ctx.host.kv.get(dedupeKey);
    if (existing !== undefined) {
      return {
        posted: false,
        reason: "duplicate",
        pr: `${pull.owner}/${pull.repo}#${pull.pull_number}`,
      };
    }
    const octokit = await ctx.host.github.getOctokit();
    const priorComments = await octokit.paginate(octokit.rest.issues.listComments, {
      owner: pull.owner,
      repo: pull.repo,
      issue_number: pull.pull_number,
      per_page: 100,
    });
    if (priorComments.some((comment) => comment.body === body)) {
      return {
        posted: false,
        reason: "duplicate",
        pr: `${pull.owner}/${pull.repo}#${pull.pull_number}`,
      };
    }
    await octokit.rest.issues.createComment({
      owner: pull.owner,
      repo: pull.repo,
      issue_number: pull.pull_number,
      body,
    });
    await ctx.host.kv.put(dedupeKey, { posted: true });
    return { posted: true, pr: `${pull.owner}/${pull.repo}#${pull.pull_number}` };
  },
});
