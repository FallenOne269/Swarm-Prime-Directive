import type { ChannelDefinition } from "@grok/agent-sdk/channels";
import {
  defaultGitHubAuth,
  defaultGitHubPullRequestDispatch,
  githubChannel,
  type GitHubChannelState,
  type GitHubEventContext,
} from "@grok/agent-sdk/channels/github";
import { REPOS, watches } from "../lib/repos.js";

const MAX_DIFF_CHARS = 150_000;
const BOT_NAME = "swarm-prime-ops";

async function seedPullRequestFiles(
  ctx: GitHubEventContext,
  pullNumber: number,
  headSha: string,
): Promise<Record<string, string>> {
  const octokit = await ctx.github.getOctokit();
  const diff = await octokit.rest.pulls.get({
    owner: ctx.repository.owner,
    repo: ctx.repository.name,
    pull_number: pullNumber,
    mediaType: { format: "diff" },
  });
  const text = typeof diff.data === "string" ? diff.data : "";
  return {
    "pr/diff.patch":
      text.length > MAX_DIFF_CHARS ? `${text.slice(0, MAX_DIFF_CHARS)}\n…[truncated]\n` : text,
    "pr/head.sha": headSha,
  };
}

const channel: ChannelDefinition<GitHubChannelState> = githubChannel({
  botName: BOT_NAME,
  cursorAccount: { repos: [...REPOS], permissions: "pr-write" },
  deliverReplies: false,
  onPullRequest: (ctx, pr) => {
    if (!watches(ctx.repository.fullName) || pr.draft) {
      return null;
    }
    const dispatch = defaultGitHubPullRequestDispatch(ctx, pr);
    if (dispatch === null) {
      return null;
    }
    return {
      auth: dispatch.auth,
      context: ["Read pr/diff.patch. Call inspect_pr, then submit_review once."],
      async workspaceFiles() {
        return seedPullRequestFiles(ctx, pr.number, pr.headSha);
      },
    };
  },
  onComment: (ctx, comment) => {
    if (!watches(ctx.repository.fullName)) {
      return null;
    }
    if (!comment.body.includes(`@${BOT_NAME}`)) {
      return null;
    }
    return {
      auth: defaultGitHubAuth(ctx),
      admission: "coalesce",
      context: ["Answer the mention. Call inspect_pr if a pull request is in scope, then reply."],
    };
  },
  onCheckSuite: (ctx, suite) => {
    if (!watches(ctx.repository.fullName) || suite.conclusion !== "failure") {
      return null;
    }
    const pr = suite.pullRequests[0];
    if (pr === undefined) {
      return null;
    }
    return {
      auth: defaultGitHubAuth(ctx),
      title: `CI failure ${ctx.repository.fullName}#${pr.number}`,
      context: [
        `Check suite ${suite.checkSuiteId} failed on ${suite.headSha}.`,
        "Call inspect_pr, summarize the failing checks, and reply on the pull request.",
      ],
      async workspaceFiles() {
        return seedPullRequestFiles(ctx, pr.number, suite.headSha);
      },
    };
  },
});

export default channel;
