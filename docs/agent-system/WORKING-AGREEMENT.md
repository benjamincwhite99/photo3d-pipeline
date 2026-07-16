# Codex and Claude working agreement

## One task, one driver

Every task declares an owning repository, branch/worktree, execution host, and driver. Codex and Claude may work in parallel only on independent read-only investigations or separate worktrees.

## Driver and reviewer

- The driver plans, edits, validates, and writes the handoff.
- The reviewer inspects the diff, tests, and evidence without rewriting the same worktree.
- The reviewer reports actionable findings with exact files and symbols.

## Execution ownership

Only one session owns GPU execution. Other agents may analyze existing artifacts while the run is active, but they do not start competing reconstructions or downloads.

## Context hierarchy

1. Current user instruction.
2. `AGENTS.md` and tool-specific adapter guidance.
3. Current source, tests, manifests, and reports.
4. `NEXT-SESSION.md` and current status/runbooks.
5. Historical sessions and research plans.

When these conflict, report the conflict and update the stale handoff after verifying the current artifacts.

## Completion

A task is complete only when requested changes, relevant validation, documentation impact, repository status, and the exact next action are all accounted for.
