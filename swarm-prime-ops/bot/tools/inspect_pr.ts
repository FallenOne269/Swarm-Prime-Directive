import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";
import { listChecksForSha } from "../lib/checks.js";
import { rateComplexity, resolvePullRequest } from "../lib/github.js";

const PATCH_LIMIT = 12_000;

type InspectedFile = {
  path: string;
  additions: number;
  deletions: number;
  patch?: string;
  patchTruncated?: boolean;
};

type InspectPrResult = {
  url: string;
  title: string;
  draft: boolean;
  author: string;
  base: string;
  head: string;
  headSha: string;
  additions: number;
  deletions: number;
  changedFiles: number;
  complexity: "trivial" | "moderate" | "large";
  files: InspectedFile[];
  checks: {
    failing: string[];
    pending: string[];
    items: Array<{ name: string; status: string; conclusion: string | null }>;
  };
};

export default defineTool({
  description:
    "Fetch a pull request's title, files, checks, and complexity. Call this before judging a change.",
  inputSchema: z.object({
    prUrl: z.string().url().optional().describe("GitHub pull request URL. Omit in a GitHub PR session."),
  }),
  effect: "read",
  async execute({ prUrl }, ctx): Promise<InspectPrResult> {
    const pull = resolvePullRequest(ctx.session.continuationKey, prUrl);
    const octokit = await ctx.host.github.getOctokit();
    const { data: pr } = await octokit.rest.pulls.get(pull);
    const files = await octokit.paginate(octokit.rest.pulls.listFiles, { ...pull, per_page: 100 });
    const complexity = rateComplexity(pr.additions + pr.deletions, pr.changed_files);
    const checks = await listChecksForSha(octokit, pull.owner, pull.repo, pr.head.sha);

    return {
      url: pr.html_url,
      title: pr.title,
      draft: pr.draft ?? false,
      author: pr.user?.login ?? "unknown",
      base: pr.base.ref,
      head: pr.head.ref,
      headSha: pr.head.sha,
      additions: pr.additions,
      deletions: pr.deletions,
      changedFiles: pr.changed_files,
      complexity,
      files: files.map((file) => {
        const patch = complexity === "large" ? undefined : file.patch;
        const truncated = patch !== undefined && patch.length > PATCH_LIMIT;
        return {
          path: file.filename,
          additions: file.additions,
          deletions: file.deletions,
          patch: truncated ? patch.slice(0, PATCH_LIMIT) : patch,
          patchTruncated: complexity === "large" ? file.patch !== undefined : truncated,
        };
      }),
      checks: {
        failing: checks.failing,
        pending: checks.pending,
        items: checks.checks,
      },
    };
  },
});
