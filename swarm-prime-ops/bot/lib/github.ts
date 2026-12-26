import { parseGitHubPrContinuationKey } from "@grok/agent-sdk/channels/github";
import { watches } from "./repos.js";

export type PullRequestRef = {
  owner: string;
  repo: string;
  pull_number: number;
};

const GITHUB_HOSTS = new Set(["github.com", "www.github.com"]);
const PULL_NUMBER = /^[1-9][0-9]*$/;

export function repoFullName(ref: PullRequestRef): string {
  return `${ref.owner}/${ref.repo}`;
}

export function assertWatched(ref: PullRequestRef): void {
  const fullName = repoFullName(ref);
  if (!watches(fullName)) {
    throw new Error(`Repository ${fullName} is outside the watch list.`);
  }
}

export function parsePrUrl(prUrl: string): PullRequestRef {
  let url: URL;
  try {
    url = new URL(prUrl);
  } catch {
    throw new Error(`Not a pull request URL: ${prUrl}`);
  }
  if (!GITHUB_HOSTS.has(url.hostname.toLowerCase())) {
    throw new Error(`Not a GitHub pull request URL: ${prUrl}`);
  }
  const [owner, repo, pulls, number] = url.pathname.split("/").filter(Boolean);
  if (
    pulls !== "pull" ||
    owner === undefined ||
    repo === undefined ||
    number === undefined ||
    !PULL_NUMBER.test(number)
  ) {
    throw new Error(`Not a pull request URL: ${prUrl}`);
  }
  const ref = { owner, repo, pull_number: Number.parseInt(number, 10) };
  assertWatched(ref);
  return ref;
}

export function resolvePullRequest(
  continuationKey: string | null | undefined,
  prUrl: string | undefined,
): PullRequestRef {
  const fromSession = continuationKey ? parseGitHubPrContinuationKey(continuationKey) : undefined;
  if (fromSession !== undefined) {
    const ref = {
      owner: fromSession.owner,
      repo: fromSession.repo,
      pull_number: fromSession.number,
    };
    assertWatched(ref);
    return ref;
  }
  if (prUrl !== undefined && prUrl.length > 0) {
    return parsePrUrl(prUrl);
  }
  throw new Error("Pass prUrl, or run this tool in a GitHub pull request session.");
}

export function requireGitHubPullRequestSession(
  continuationKey: string | null | undefined,
): PullRequestRef {
  const fromSession = continuationKey ? parseGitHubPrContinuationKey(continuationKey) : undefined;
  if (fromSession === undefined) {
    throw new Error("This write requires a GitHub pull request session.");
  }
  const ref = {
    owner: fromSession.owner,
    repo: fromSession.repo,
    pull_number: fromSession.number,
  };
  assertWatched(ref);
  return ref;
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

export const HEAD_SHA = /^[0-9a-f]{40}$/i;
