import { defineAgent } from "@grok/agent-sdk";

export default defineAgent({
  description:
    "First-pass pull request review: bugs, title mismatch, and risky changes in the diff.",
});
