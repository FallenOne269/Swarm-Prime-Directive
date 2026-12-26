import { parseGitHubPrContinuationKey } from "@grok/agent-sdk/channels/github";

export type PullRequestRef = {
  owner: string;
  repo: string;
  pull_number: number;
};

export function parsePrUrl(prUrl: string): PullRequestRef {
  const [owner, repo, pulls, number] = new URL(prUrl).pathname.split("/").filter(Boolean);
  const pull_number = Number.parseInt(number ?? "", 10);
  if (pulls !== "pull" || owner === undefined || repo === undefined || Number.isNaN(pull_number)) {
    throw new Error(`Not a pull request URL: ${prUrl}`);
  }
  return { owner, repo, pull_number };
}

export function resolvePullRequest(
  continuationKey: string | null | undefined,
  prUrl: string | undefined,
): PullRequestRef {
  const fromSession = continuationKey ? parseGitHubPrContinuationKey(continuationKey) : undefined;
  if (fromSession !== undefined) {
    return {
      owner: fromSession.owner,
      repo: fromSession.repo,
      pull_number: fromSession.number,
    };
  }
  if (prUrl !== undefined && prUrl.length > 0) {
    return parsePrUrl(prUrl);
  }
  throw new Error("Pass prUrl, or run this tool in a GitHub pull request session.");
}

export function rateComplexity(linesChanged: number, changedFiles: number): "trivial" | "moderate" | "large" {
  if (linesChanged <= 25 && changedFiles <= 2) {
    return "trivial";
  }
  if (linesChanged <= 400 && changedFiles <= 15) {
    return "moderate";
  }
  return "large";
}
