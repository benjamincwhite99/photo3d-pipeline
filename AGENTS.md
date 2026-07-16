# Project guidance

## Start every task here

1. Run `git status -sb` in the repository that owns the requested files.
2. Read `docs/INDEX.md`, then `NEXT-SESSION.md` when the task concerns current pipeline work.
3. Read the owning prototype's `README.md` before changing its code.
4. Treat reports, manifests, source, and tests as implementation truth. Treat plans as intent.

## Workspace boundaries

This workspace contains independently versioned repositories. Do not move code across a repository boundary unless the user explicitly requests a consolidation.

- `.`: `photo3d-pipeline`, the production reconstruction worker and shared documentation hub.
- `colmap-trellis/`: Stage 2 classical and hybrid reconstruction research.
- `trellis2-vram-test/`: the standalone TRELLIS AI worker repository. Its authored source is not the local cache-only `aiworker/` directory.
- `vggt-dsine-refiner/`: standalone VGGT plus DSINE surface-refinement prototype.

Use `workspace-repos.json` and `docs/architecture/WORKSPACE-MAP.md` for clone paths and remotes.

## Product and safety constraints

- Customer capture remains one ordinary phone video.
- Keep standalone workers separate unless deeper unification is explicitly requested.
- Do not launch a GPU reconstruction, model download, or long video job unless the user asks for execution.
- Use a new immutable job/run ID. Never overwrite a completed run.
- Respect explicit stop instructions and requested WSL cleanup.
- Keep generated media, meshes, checkpoints, weights, virtual environments, and `jobs*` directories out of Git.

## Qualified execution

- Windows workspace: `C:\Users\Ben\Desktop\3d Model Pipeline Worker`.
- WSL distribution: `Ubuntu-24.04`.
- Main pipeline Python: `/home/ben/photo3d-pipeline/.venv/bin/python`.
- AI worker Python: `/home/ben/aiworker/.venv/bin/python`.
- Prefer the environment-specific WSL binary over bare Windows `python`.
- If the main environment lacks `pytest`, use the AI worker environment for CPU-only regression tests and report the substitution.

## Git and publishing

- One task has one driver, branch, and worktree.
- Never let two agents edit the same worktree concurrently.
- Verify the owning repository and `origin` before staging or pushing.
- Stage explicit paths; do not use `git add .` or scoop unrelated workspace changes.
- Preserve dirty user changes and nested-repository state.
- The second model should review a diff or commit, not independently rewrite the same files.

## Documentation and handoffs

- `docs/INDEX.md` is the documentation catalog.
- `NEXT-SESSION.md` is the single current operational handoff for the main workspace.
- Update the index when adding, moving, or retiring authored Markdown.
- Record exact paths, symbols, commands, run IDs, metrics, hashes, failures, and the next action.
- Mark status as Current, Reference, Historical, Generated, Third-party, or Local-only.
- Do not claim a backend is ready because files exist; distinguish implemented, wired, runtime-qualified, benchmarked, and promoted.

## Validation

- Run the narrowest relevant tests before broader suites.
- For Stage 2, use the main WSL Python with `PYTHONPATH` including `colmap-trellis`.
- For `vggt-dsine-refiner`, use its own environment and CPU test suite unless model inference was explicitly requested.
- Report known test-environment failures separately from regressions caused by the change.
