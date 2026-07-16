# Workspace repository map

The development workspace is a group of independent Git repositories arranged under one directory. The layout is identical on Windows and macOS; only the absolute parent path changes.

| Local path | GitHub repository | Purpose | Heavy local state |
|---|---|---|---|
| `.` | `benjamincwhite99/photo3d-pipeline` | Production reconstruction worker, launchers, evaluation harness, and documentation hub | `jobs/`, `jobs-ai/`, `outputs/` |
| `colmap-trellis/` | `benjamincwhite99/colmap-trellis` | Stage 2 classical, VGGT, CUMVS, SDF, and masked-COLMAP research | `weights/`, `outputs/`, run directories |
| `trellis2-vram-test/` | `benjamincwhite99/trellis2-vram-test` | Standalone TRELLIS AI worker and VRAM qualification | model snapshots, worker jobs, environments |
| `vggt-dsine-refiner/` | `benjamincwhite99/vggt-dsine-refiner` | Standalone normal-guided residual-refinement prototype | `.venv/`, `vendor/`, `checkpoints/`, `artifacts/` |

The parent repository ignores the three nested repository paths. Each nested repository owns its branch, commits, ignores, tests, and remote. This avoids accidental cross-repository staging while preserving relative documentation links.

## Ownership rules

- Keep production graph changes in `photo3d-pipeline`.
- Keep Stage 2 research under `colmap-trellis` until promotion is explicitly approved.
- Keep TRELLIS model/runtime work in `trellis2-vram-test`.
- Keep DSINE licensing and normal-integration experiments in `vggt-dsine-refiner`.
- Exchange data through documented artifacts and manifests rather than importing one prototype's environment into another.

## What migrates through Git

Source, tests, launchers, dependency manifests, authored Markdown, small schemas, and small benchmark catalogs migrate. Videos, meshes, images generated from jobs, weights, checkpoints, vendor clones, caches, virtual environments, and secrets do not.

`workspace-repos.json` is the machine-readable inventory. Run `scripts/bootstrap-workspace.sh` on macOS/Linux or `scripts/bootstrap-workspace.cmd` on Windows after cloning the parent repository. The CMD wrapper applies a process-local PowerShell execution-policy bypass without changing the machine policy.
