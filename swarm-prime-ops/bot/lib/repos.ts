export const REPOS: readonly string[] = [
  "FallenOne269/superhumanhoodlum",
  "FallenOne269/RFAI-Complete-Works",
  "FallenOne269/RFM-Recursive-Fractal-Mind-",
  "FallenOne269/Agentic-AI-Factory",
];

export function watches(fullName: string): boolean {
  return REPOS.some((repo) => repo.toLowerCase() === fullName.toLowerCase());
}
