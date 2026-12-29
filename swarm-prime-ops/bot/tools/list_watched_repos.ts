import { defineTool } from "@grok/agent-sdk/tools";
import { z } from "zod";
import { REPOS } from "../lib/repos.js";

type WatchedRepos = {
  repos: string[];
};

export default defineTool({
  description: "List the GitHub repositories this agent watches.",
  inputSchema: z.object({}),
  effect: "read",
  async execute(): Promise<WatchedRepos> {
    return { repos: [...REPOS] };
  },
});
