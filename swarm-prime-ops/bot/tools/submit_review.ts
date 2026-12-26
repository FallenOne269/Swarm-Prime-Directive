import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";
import { listChecksForSha } from "../lib/checks.js";
import { HEAD_SHA, requireGitHubPullRequestSession } from "../lib/github.js";

type SubmitReviewResult = {
  posted: boolean;
  reason?: string;
  verdict: "approve" | "request_changes";
  pr?: string;
  commitId?: string;
};

export default defineTool({
  description: "Post the review decision on this session's pull request. Call once.",
  inputSchema: z.object({
    verdict: z.enum(["approve", "request_changes"]),
    summary: z.string().describe("One or two sentences explaining the verdict."),
  }),
  effect: "write",
  dryRunResult: ({ verdict }) => ({ posted: false, reason: "dry-run", verdict }),
  async execute({ verdict, summary }, ctx): Promise<SubmitReviewResult> {
    if (ctx.session.purpose === "eval") {
      return { posted: false, reason: "eval", verdict };
    }
    const pull = requireGitHubPullRequestSession(ctx.session.continuationKey);
    const headSha = (await readFile(join(ctx.workspaceDir, "pr/head.sha"), "utf8")).trim();
    if (!HEAD_SHA.test(headSha)) {
      throw new Error("missing pr/head.sha");
    }
    const octokit = await ctx.host.github.getOctokit();
    const { data: pr } = await octokit.rest.pulls.get(pull);
    if (pr.draft) {
      throw new Error("refusing to review a draft pull request");
    }
    if (pr.head.sha.toLowerCase() !== headSha.toLowerCase()) {
      throw new Error("pull request head moved after inspection");
    }
    if (verdict === "approve") {
      const checks = await listChecksForSha(octokit, pull.owner, pull.repo, headSha);
      if (checks.failing.length > 0 || checks.pending.length > 0) {
        throw new Error("refusing to approve while checks are failing or pending");
      }
    }
    const dedupeKey = `review:${pull.owner}/${pull.repo}#${pull.pull_number}:${headSha}:${verdict}`;
    const existing = await ctx.host.kv.get(dedupeKey);
    const reviewState = verdict === "approve" ? "APPROVED" : "CHANGES_REQUESTED";
    const priorReviews = await octokit.paginate(octokit.rest.pulls.listReviews, {
      ...pull,
      per_page: 100,
    });
    const alreadyPosted = priorReviews.some(
      (review) =>
        review.commit_id?.toLowerCase() === headSha.toLowerCase() &&
        review.state === reviewState &&
        review.body === summary,
    );
    if (existing !== undefined || alreadyPosted) {
      return {
        posted: false,
        reason: "duplicate",
        verdict,
        pr: `${pull.owner}/${pull.repo}#${pull.pull_number}`,
        commitId: headSha,
      };
    }
    const event = verdict === "approve" ? "APPROVE" : "REQUEST_CHANGES";
    await octokit.rest.pulls.createReview({
      ...pull,
      commit_id: headSha,
      event,
      body: summary,
    });
    await ctx.host.kv.put(dedupeKey, { posted: true, verdict, commitId: headSha });
    return {
      posted: true,
      verdict,
      pr: `${pull.owner}/${pull.repo}#${pull.pull_number}`,
      commitId: headSha,
    };
  },
});
