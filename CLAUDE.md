@AGENTS.md

## Claude Code

- Project skills live in `.claude/skills/` and mirror the common workflows in `.agents/skills/`.
- Project subagents live in `.claude/agents/`; use them for bounded read-only analysis and review.
- Use worktree isolation before delegating edits.
- Keep machine-specific permissions and credentials in `.claude/settings.local.json`; never commit that file.
