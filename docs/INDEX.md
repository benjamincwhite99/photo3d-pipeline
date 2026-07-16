---
aliases:
  - Documentation Hub
tags:
  - docs
  - index
---

# Documentation hub

This is the home note and table of contents for the `3d Model Pipeline Worker`
Obsidian vault. Open the repository root as the vault, then pin this note.

## Start here

1. [`README.md`](../README.md) — product overview and main pipeline entrypoint.
2. [`NEXT-SESSION.md`](../NEXT-SESSION.md) — current operational handoff and the
   exact files to read before resuming Stage 2 work.
3. [`STAGE2-STATUS-2026-07-15.md`](../colmap-trellis/docs/stage2/STAGE2-STATUS-2026-07-15.md)
   — current Stage 2 evidence, outcomes, and promotion state.
4. [`MASKED-COLMAP-HQ-IMPLEMENTATION.md`](../colmap-trellis/docs/plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md)
   — next quality-first implementation plan.
5. [`STAGE2-RUNBOOK.md`](../colmap-trellis/docs/stage2/STAGE2-RUNBOOK.md) — exact
   environment, commands, and artifact paths.
6. [`WORKSPACE-MAP.md`](architecture/WORKSPACE-MAP.md) — repository ownership,
   clone paths, and source-versus-artifact boundaries.
7. [`MIGRATION-RUNBOOK.md`](operations/MIGRATION-RUNBOOK.md) — MacBook bootstrap,
   remote WSL operation, and daily synchronization.

## Organization rules

- Keep `README.md` files beside the code or dependency they explain.
- Keep the active `NEXT-SESSION.md` at the repository root as a stable handoff
  entrypoint.
- Put authored long-form docs in `docs/<category>/`; use `sessions/YYYY-MM/`
  for dated session history.
- The nested `colmap-trellis` Git worktree owns its own `docs/` tree. Do not move
  those docs across the repository boundary.
- Keep generated experiment reports beside their outputs and list them here.
- Promote durable generated findings into `docs/generated/` before ignoring or
  archiving the heavy run tree.
- Leave third-party model cards, contribution guides, and licenses inside their
  dependency trees; they are reference material, not project-authored docs.
- The nested prototype directories are independent repositories listed in
  `workspace-repos.json`; the parent repository intentionally ignores them.
- When adding, moving, or retiring a Markdown file, update this index in the same
  change. Obsidian is configured to update relative Markdown links automatically.

Status vocabulary: **Current** drives present work; **Reference** remains useful
but is not the active handoff; **Historical** records a completed session or old
direction; **Generated** is output evidence; **Third-party** belongs to vendored
or downloaded material; **Cache** is tool-created and not curated.

## Main worker repository

| Document                                                                                    | Status     | At-a-glance contents                                                                                                           |
| ------------------------------------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------ |
| [`README.md`](../README.md)                                                                 | Current    | Modal MVP overview, Stage 2 routing, setup, CLI usage, artifacts, and deployment workflow.                                     |
| [`NEXT-SESSION.md`](../NEXT-SESSION.md)                                                     | Current    | Clean HQ 500K baseline handoff, masked-COLMAP decision, exact read order, validation state, and next-session constraints.      |
| [`photo-video-to-3d-pipeline-design.md`](architecture/photo-video-to-3d-pipeline-design.md) | Reference  | Full end-to-end technical design for turning one ordinary phone video or photos into printable and viewable 3D assets.         |
| [`WORKSPACE-MAP.md`](architecture/WORKSPACE-MAP.md)                                       | Current    | Repository ownership, clone layout, and source-versus-local-artifact boundaries.                                              |
| [`MIGRATION-RUNBOOK.md`](operations/MIGRATION-RUNBOOK.md)                                 | Current    | Cross-device bootstrap, remote WSL access model, synchronization, and recovery procedure.                                     |
| [`AUDIT-2026-07-07.md`](audits/AUDIT-2026-07-07.md)                                         | Historical | Repository audit, key risks, protected behavior, and phased improvement roadmap from July 7.                                   |
| [`WORKER-SETUP.md`](operations/WORKER-SETUP.md)                                             | Reference  | Original RTX 5070 Ti Ubuntu/WSL worker bootstrap for COLMAP, OpenMVS, CUDA, and the local runner.                              |
| [`WORKER-PORT-LOG.md`](operations/WORKER-PORT-LOG.md)                                       | Historical | July 3–4 WSL/RTX 5070 Ti port log, verified preview/full runs, discovered bugs, and environment lessons.                       |
| [`DEPTH-PRO-BENCHMARK-2026-07-03.md`](research/DEPTH-PRO-BENCHMARK-2026-07-03.md)           | Historical | Apple Depth Pro setup, Phoenix benchmark procedure, measurements, and detail-recovery verdict.                                 |
| [`DETAIL-RECOVERY-EXPERIMENT.md`](research/DETAIL-RECOVERY-EXPERIMENT.md)                   | Historical | Depth-residual experiment design, fusion rig, measured failure of DA-V2-Small detail recovery, and reusable research scaffold. |

### Main worker session history

| Document                                                                      | Status     | At-a-glance contents                                                                                        |
| ----------------------------------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------- |
| [`SESSION-NOTES-2026-07-02.md`](sessions/2026-07/SESSION-NOTES-2026-07-02.md) | Historical | Modal pipeline session results, failures and lessons, plus prioritized quality next steps.                  |
| [`SESSION-NOTES-2026-07-03.md`](sessions/2026-07/SESSION-NOTES-2026-07-03.md) | Historical | STL manufacturing layer work, detail-recovery research, delivered changes, validation, and follow-ups.      |
| [`SESSION-NOTES-2026-07-05.md`](sessions/2026-07/SESSION-NOTES-2026-07-05.md) | Historical | Printability round, shipped commit, validation state, audit findings, and deferred work.                    |
| [`SESSION-NOTES-2026-07-06.md`](sessions/2026-07/SESSION-NOTES-2026-07-06.md) | Historical | Fotoscraft/ngrok worker integration, production outage repair, video path work, and operational follow-ups. |

## Component documentation

| Document | Status | At-a-glance contents |
|---|---|---|
| [`gui/README.md`](../gui/README.md) | Current | Local GUI purpose, Windows launcher, WSL/Flask wiring, configuration, and one-time setup. |
| [`eval/README.md`](../eval/README.md) | Current | Regression and A/B harness workflow, safety rules, experiment layout, and result interpretation. |
| [`eval Phase 2 summary`](../eval/results/phase2-20260708-111548/summary.md) | Generated | Phase 2 batch execution log with baselines, experiment states, runtimes, and Chamfer measurements. |
| [`post-mesh isolation decision`](../eval/results/post-mesh-isolation-20260708/DECISION.md) | Generated | Selected visibility-aware isolation result, safety result, visual conclusion, and production direction. |

## COLMAP + TRELLIS worktree

| Document | Status | At-a-glance contents |
|---|---|---|
| [`colmap-trellis/README.md`](../colmap-trellis/README.md) | Current | Strategy overview and current pivot from the coarse uniform-SDF branch to `masked_colmap_hq`. |
| [`STAGE2-STATUS-2026-07-15.md`](../colmap-trellis/docs/stage2/STAGE2-STATUS-2026-07-15.md) | Current | Factual Stage 2 handoff covering executable stacks, Phoenix results, geometry influence, and promotion state. |
| [`STAGE2-IMPLEMENTATION.md`](../colmap-trellis/docs/stage2/STAGE2-IMPLEMENTATION.md) | Current | Implementation index, status vocabulary, executable stacks, package map, and ordered reading list. |
| [`STAGE2-NEXT-STEPS.md`](../colmap-trellis/docs/stage2/STAGE2-NEXT-STEPS.md) | Current | Quality-first decision, ruled-out ablations, prioritized `masked_colmap_hq` work, and benchmark gates. |
| [`STAGE2-RUNBOOK.md`](../colmap-trellis/docs/stage2/STAGE2-RUNBOOK.md) | Current | Verified Windows/WSL environment, exact commands, profiles, artifact locations, and recovery guidance. |
| [`THIRD_PARTY_STAGE2.md`](../colmap-trellis/docs/stage2/THIRD_PARTY_STAGE2.md) | Current | Dependency eligibility and license/use restrictions for Stage 2 components. |

### Plans and research

| Document                                                                                                  | Status     | At-a-glance contents                                                                                                  |
| --------------------------------------------------------------------------------------------------------- | ---------- | --------------------------------------------------------------------------------------------------------------------- |
| [`MASKED-COLMAP-HQ-IMPLEMENTATION.md`](../colmap-trellis/docs/plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md)   | Current    | Bounded implementation plan for masked dense COLMAP, test matrix, artifacts, failure handling, and promotion gates.   |
| [`VGGT-RECONSTRUCTION-PLAN.md`](../colmap-trellis/docs/plans/VGGT-RECONSTRUCTION-PLAN.md)                 | Historical | Original standalone VGGT reconstruction-worker architecture, phases, contracts, tests, and rollout plan.              |
| [`VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`](../colmap-trellis/docs/plans/VGGT-RECONVIAGEN-HYBRID-PIPELINE.md) | Historical | What the first hybrid implementation built, how its stages interact, runtime bugs, measurements, and open items.      |
| [`STAGE-2-UPGRADES.md`](../colmap-trellis/docs/research/STAGE-2-UPGRADES.md)                              | Reference  | Stage 2 roadmap ranked by expected final STL geometry gain under the one-phone-video product constraint.              |
| [`UPGRADES.md`](../colmap-trellis/docs/research/UPGRADES.md)                                              | Historical | Earlier detail-recovery research directions, implementation sketches, and why several ideas were bounded or rejected. |

### Recovery and checkpoints

| Document | Status | At-a-glance contents |
|---|---|---|
| [`HQ-500K-RECOVERY.md`](../colmap-trellis/docs/recovery/HQ-500K-RECOVERY.md) | Current | Exact immutable Phoenix HQ 500K artifact paths, SHA-256 hashes, copy commands, lineage, and rebuild caveats. |
| [`NOON-HQ500K-CHECKPOINT.md`](../colmap-trellis/docs/recovery/NOON-HQ500K-CHECKPOINT.md) | Current | Classical Stage 2 HQ 500K checkpoint, canonical baseline, guarded launcher, and validation checklist. |

### COLMAP + TRELLIS session history

| Document | Status | At-a-glance contents |
|---|---|---|
| [`SESSION-2026-07-12-SM120-WIFI-FIX.md`](../colmap-trellis/docs/sessions/2026-07/SESSION-2026-07-12-SM120-WIFI-FIX.md) | Historical | Wi-Fi fix, Blackwell `sm_120` rebuild, first successful local run, verified commands, bugs, and remaining work. |
| [`SESSION-2026-07-14-TRANSFER-UPGRADES.md`](../colmap-trellis/docs/sessions/2026-07/SESSION-2026-07-14-TRANSFER-UPGRADES.md) | Historical | Detail-transfer registration, source decoupling, subdivision, gated filtering, boundary-cliff lesson, and results. |

## Generated experiment evidence

| Document | Status | At-a-glance contents |
|---|---|---|
| [`Phoenix grain-source and CUMVS report`](generated/PHOENIX-DETAIL-CUMVS-ABLATIONS.md) | Generated | Migratable copy of the frozen-condition CUMVS ablations with samples, IoU, boundary error, support, and locality measurements. |

## TRELLIS AI worker repository

The standalone AI worker is stored in the private `trellis2-vram-test`
repository. The old local `aiworker/` directory in this checkout contains only
ignored caches and is not an authored source of truth.

| Document | Status | At-a-glance contents |
|---|---|---|
| [`AI_WORKER_HANDOFF_2026-07-09.md`](../trellis2-vram-test/AI_WORKER_HANDOFF_2026-07-09.md) | Current | Verified worker state, environment, outputs, and remaining work. |
| [`VRAM_TEST_RUNBOOK.md`](../trellis2-vram-test/VRAM_TEST_RUNBOOK.md) | Reference | TRELLIS VRAM setup and qualification commands. |

## VGGT + DSINE refiner worktree

This standalone prototype appeared during the documentation cleanup and already
uses a conventional root-plus-`docs/` structure, so it remains intact.

| Document | Status | At-a-glance contents |
|---|---|---|
| [`vggt-dsine-refiner/README.md`](../vggt-dsine-refiner/README.md) | Current | Prototype scope, safety boundary, dataflow, current scaffold status, usage, tests, and planned evaluation path. |
| [`THIRD_PARTY.md`](../vggt-dsine-refiner/THIRD_PARTY.md) | Current | VGGT and DSINE dependency/licensing boundaries, manifest requirements, and packaging restrictions. |
| [`ARCHITECTURE.md`](../vggt-dsine-refiner/docs/ARCHITECTURE.md) | Current | Worker inputs, normal-integration geometry, cross-view consensus, fitting stages, artifacts, and component boundaries. |
| [`DECISIONS.md`](../vggt-dsine-refiner/docs/DECISIONS.md) | Current | Accepted design decisions covering repository isolation, perspective integration, authority, safety, and evaluation. |
| [`EXPERIMENT-PLAN.md`](../vggt-dsine-refiner/docs/EXPERIMENT-PLAN.md) | Current | Phased analytic and real-data experiments, success criteria, required outputs, controls, and exit gates. |

## Third-party and tool-owned Markdown

These files remain in place so dependency provenance and generated context stay
intact. They are visible in the repository-root vault but should not be moved or
edited as part of project documentation cleanup.

Downloaded model cards, licenses, vendored READMEs, and cache documentation stay
inside ignored `weights/`, `vendor/`, checkpoint, and cache directories. They
are local provenance inputs, not migratable project documentation. Dependency
eligibility and redistribution decisions belong in the authored `THIRD_PARTY`
documents listed above.

## Adding new docs

Use the narrowest matching folder:

```text
docs/
  agent-system/       shared agent agreement and handoff template
  architecture/       durable system design
  audits/              dated repository or product audits
  generated/           promoted small reports from ignored run trees
  operations/          setup, runbooks, and deployment procedures
  research/            experiments and technical investigations
  sessions/YYYY-MM/    dated session history

colmap-trellis/docs/
  plans/               proposed implementations
  recovery/            artifact recovery and checkpoints
  research/            roadmaps and investigations
  sessions/YYYY-MM/    dated worktree session history
  stage2/              current Stage 2 status, runbook, and execution docs
```
