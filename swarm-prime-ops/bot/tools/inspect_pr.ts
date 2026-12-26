import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";
import { rateComplexity, resolvePullRequest } from "../lib/github.js";

type InspectedFile = {
  path: string;
  additions: number;
  deletions: number;
  patch?: string;
};

type InspectPrResult = {
  url: string;
  title: string;
  draft: boolean;
  author: string;
  base: string;
  head: string;
  additions: number;
  deletions: number;
  changedFiles: number;
  complexity: "trivial" | "moderate" | "large";
  files: InspectedFile[];
};

export default defineTool({
  description:
    "Fetch a pull request's title, files, and complexity. Call this before judging a change.",
  inputSchema: z.object({
    prUrl: z.string().url().optional().describe("GitHub pull request URL. Omit in a GitHub PR session."),
  }),
  effect: "read",
  async execute({ prUrl }, ctx): Promise<InspectPrResult> {
    const pull = resolvePullRequest(ctx.session.continuationKey, prUrl);
    const octokit = await ctx.host.github.getOctokit();
    const { data: pr } = await octokit.rest.pulls.get(pull);
    const { data: files } = await octokit.rest.pulls.listFiles({ ...pull, per_page: 100 });
    const complexity = rateComplexity(pr.additions + pr.deletions, pr.changed_files);

    return {
      url: pr.html_url,
      title: pr.title,
      draft: pr.draft ?? false,
      author: pr.user?.login ?? "unknown",
      base: pr.base.ref,
      head: pr.head.ref,
      additions: pr.additions,
      deletions: pr.deletions,
      changedFiles: pr.changed_files,
      complexity,
      files: files.map((file) => ({
        path: file.filename,
        additions: file.additions,
        deletions: file.deletions,
        patch: complexity === "large" ? undefined : file.patch?.slice(0, 3000),
      })),
    };
  },
});
