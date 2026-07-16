# Development workspace migration runbook

## Goal

Recreate the source, documentation, agent workflows, and repository layout on another machine without copying WSL environments, model weights, generated runs, or credentials.

## Before leaving the desktop

1. Confirm each repository has the intended branch pushed.
2. Confirm `git status -sb` contains no authored files that exist only locally.
3. Keep immutable job artifacts on the desktop and record their run IDs, paths, and SHA-256 hashes in the relevant recovery document.
4. Export or recreate credentials separately. Do not copy `.env`, CLI token stores, SSH private keys, or `.claude/settings.local.json` through Git.

## MacBook bootstrap

```bash
mkdir -p ~/Developer
cd ~/Developer
git clone https://github.com/benjamincwhite99/photo3d-pipeline.git "3d Model Pipeline Worker"
cd "3d Model Pipeline Worker"
bash scripts/bootstrap-workspace.sh
python3 scripts/check-workspace.py
```

Open the parent directory as the Obsidian vault and the editor workspace. Install and authenticate Codex and Claude separately on the MacBook.

## Desktop execution from the MacBook

- Connect the two devices through a private network such as Tailscale.
- Use Windows OpenSSH for the Windows destination.
- Enter `Ubuntu-24.04` and attach to a named `tmux` session before starting Codex, Claude, tests, or long jobs.
- Run WSL-qualified Python binaries directly.
- Use Git commits to move source and Markdown between machines. Use SSH/SFTP only for explicitly requested large artifacts.

## Daily synchronization

1. Pull the owning repository before beginning.
2. Run the `start-session` skill.
3. Create or select one task branch/worktree and one driver.
4. Commit and push source plus updated handoff evidence.
5. Have the other model review the diff or commit.
6. Run the `handoff-session` skill before switching devices or ending a long session.

`scripts/check-workspace.py` verifies that all four repositories are present and
that authored Markdown links resolve in the recreated layout.

## Recovery rule

If a machine has uncommitted authored changes, do not overwrite or sync the folder wholesale. Commit them on a recovery branch, or create a patch, then reconcile through Git.
