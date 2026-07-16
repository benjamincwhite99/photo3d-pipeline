---
name: start-session
description: Audit the current repository, handoff, implementation, and artifacts before resuming work. Use when starting on a new device, continuing a prior task, deciding whether a handoff is safe, or orienting to any worker prototype in this workspace.
---

# Start Session

1. Identify the owning repository from `workspace-repos.json` and the requested files.
2. Run `git status -sb`, record the branch and remote, and preserve all dirty changes.
3. Read `AGENTS.md`, `docs/INDEX.md`, the owning `README.md`, and `NEXT-SESSION.md` when present.
4. Audit current claims against source, tests, manifests, reports, and output summaries. Search those before long logs.
5. Distinguish implemented, wired, runtime-qualified, benchmarked, and promoted state.
6. Return a safe or unsafe resume verdict, exact repository and branch, read-first files, verified facts, stale assumptions, the smallest next action, its completion gate, and blockers.

Do not edit files, launch GPU jobs, download models, or publish changes unless the user also asks for those actions.
