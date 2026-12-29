export type CheckSummary = {
  name: string;
  status: string;
  conclusion: string | null;
};

export type ChecksSnapshot = {
  sha: string;
  checks: CheckSummary[];
  failing: string[];
  pending: string[];
};

type ChecksClient = {
  rest: {
    checks: {
      listForRef: (args: {
        owner: string;
        repo: string;
        ref: string;
        per_page: number;
        page: number;
      }) => Promise<{
        data: {
          check_runs: Array<{
            name: string;
            status: string;
            conclusion: string | null;
          }>;
        };
      }>;
    };
  };
};

export async function listChecksForSha(
  octokit: ChecksClient,
  owner: string,
  repo: string,
  sha: string,
): Promise<ChecksSnapshot> {
  const checks: CheckSummary[] = [];
  for (let page = 1; page <= 10; page += 1) {
    const { data } = await octokit.rest.checks.listForRef({
      owner,
      repo,
      ref: sha,
      per_page: 100,
      page,
    });
    for (const run of data.check_runs) {
      checks.push({
        name: run.name,
        status: run.status,
        conclusion: run.conclusion,
      });
    }
    if (data.check_runs.length < 100) {
      break;
    }
  }
  return {
    sha,
    checks,
    failing: checks
      .filter((check) => check.conclusion === "failure" || check.conclusion === "timed_out")
      .map((check) => check.name),
    pending: checks.filter((check) => check.status !== "completed").map((check) => check.name),
  };
}
