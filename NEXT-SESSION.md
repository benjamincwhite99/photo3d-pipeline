# Next session - clean HQ 500K baseline and masked COLMAP handoff

Updated 2026-07-16 after establishing the clean classical HQ 500K baseline.

## Read first

1. `colmap-trellis/docs/recovery/NOON-HQ500K-CHECKPOINT.md`
2. `hq500k_pipeline.py`
3. `colmap-trellis/docs/stage2/STAGE2-STATUS-2026-07-15.md`
4. `colmap-trellis/docs/plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md`
5. `colmap-trellis/docs/recovery/HQ-500K-RECOVERY.md`
6. `colmap-trellis/docs/stage2/STAGE2-NEXT-STEPS.md`
7. `colmap-trellis/docs/stage2/STAGE2-RUNBOOK.md`
8. `colmap-trellis/docs/stage2/STAGE2-IMPLEMENTATION.md`

Do not infer backend readiness from file count. Do not add a new backend before
the masked-COLMAP baseline is implemented and measured.

## Clean baseline established

`hq500k_pipeline.py` is now the canonical fresh entry point for the proven
measured-geometry baseline:

```text
one ordinary phone video
  -> full-frame COLMAP sparse solve and bundle adjustment
  -> detail_strict PatchMatch and strict StereoFusion
  -> screened Poisson depth 10
  -> cleanup, artifact removal, watertight repair, Taubin 8
  -> classical Stage 2 evidence fit
  -> verified 500K normalized STL and HQ GLB
```

The clean graph stops at `mesh/filled_highpoly.ply` and immediately runs the
classical Stage 2 stack. It omits the legacy parent decimation, texture,
preview, and package tail because those artifacts did not feed the accepted
500K surface.

Use the guarded PowerShell launcher with a new job directory and run ID:

```powershell
& '.\colmap-trellis\scripts\run_classical_hq500k.ps1' `
  -JobDir 'jobs-ai\my-hq500k-job' `
  -RunId 'my-hq500k-run'
```

The new baseline records its capture hash, exact graph/configuration, runtime
tools, and source dependency hashes. Resume fails closed on drift. Completion
requires 500,000 triangles, watertightness, consistent winding, one component,
no held-out leakage, and at least two held-out evaluations.

Validation completed without launching another full reconstruction:

- 52 WSL tests passed;
- the non-writing Phoenix plan passed against COLMAP/FFmpeg and the pinned
  input hash;
- the new completion validator accepted immutable run
  `phoenix-core-hq500k-v1` with its exact artifact hashes and measured metrics.

No fresh end-to-end run of `hq500k_pipeline.py` has completed yet. Its first
full run must use a new immutable job/run ID and is the next runtime
qualification of this clean orchestration.

## Decision

The current fast `DA3 -> uniform 256 binary SDF` HQ branch is exhausted at its
representation boundary. Preserve it as a 5-minute coarse/fallback/research
path, but stop trying to obtain HQ relief by smoothing, subdivision, bounded
vertex fitting, or global CUMVS fusion.

The next implementation is `masked_colmap_hq`:

```text
one ordinary phone video
  -> full-frame COLMAP sparse solve and bundle adjustment
  -> 48/64 coverage-selected training views
  -> native undistorted masks and object crops
  -> corrected per-crop PINHOLE cameras
  -> COLMAP PatchMatch
  -> native masked StereoFusion
  -> existing screened Poisson/repair/export
  -> held-out HQ evaluation
```

Measured COLMAP depth is authoritative. The uniform SDF is not part of the
accepted final geometry.

## What was learned

- Grain is already severe in the no-CUMVS candidate and first becomes dominant
  at uniform-256 authoritative-SDF extraction.
- CUMVS was not the primary grain source. Its original global influence was a
  locality bug. The two-voxel gate is a valid safety fix, but the retained
  1,063 points cover too little of the model to restore global detail.
- Guarded Taubin-5 reduced normal variation and visible faceting safely, but it
  did not restore measured relief.
- Bounded VGGT fits, including a stronger volume-guarded fit, moved the carrier
  without eliminating terraces. Once topology is quantized, fitting cannot
  recover the lost continuous surface.
- Direct screened Poisson from the open VGGT envelope invented a large closing
  surface, remained non-watertight, and inflated volume by roughly 215%.
- OpenMVS RefineMesh required adapter fixes and its packed gradient-step syntax
  (`20.02` means 20 iterations with a 0.2 step; integer `20` is a zero-step
  no-op). Forced remeshing was destructive. Topology-preserving refinement
  improved metrics, but not the broad visual terraces.
- No OpenVDB/`pyopenvdb` Python binding is installed locally.

## Best late fast-path result

The guarded OpenMVS 0.2-step offline Phoenix A/B retained 243,910 triangles,
watertightness, winding, and one component:

| Candidate | Mean silhouette IoU | Mean boundary px | Normal p95 | Volume drift |
|---|---:|---:|---:|---:|
| Taubin-5 baseline | `0.7742411` | `4.07453` | `44.5668 deg` | `-0.0842%` smoothing |
| OpenMVS gentle 0.1 | `0.7751843` | `4.07027` | `34.8196 deg` | `-0.5883%` |
| OpenMVS guarded 0.2 | `0.7758404` | `4.04485` | `34.0294 deg` | exactly `-1.0%` guard |

This is a useful optional refinement result, not a quality pivot. Matched clay
inspection still shows broad blocky/stepped geometry.

The optional `openmvs_refine` stage is wired after adaptive extraction and 47
Stage 2 tests pass. A fresh integrated parent run was started but interrupted;
only the offline Phoenix A/B and tests are complete.

## Known-good HQ control

Do not lose or casually rerun the known-good classical artifact:

```text
C:\Users\Ben\Desktop\phoenix_stage2_HQ_500k.stl
SHA-256 5078C2FC6F019D2D1095B8AEC6F30B9EA0487D465B7594940A1481F9112A9ACF

C:\Users\Ben\Desktop\phoenix_stage2_HQ_500k.glb
SHA-256 0E45EAA06BEAD47D47CFB39546FF5C57E7F6FED0DCF9F41B28FA8E10433397AC
```

They byte-match immutable run `phoenix-core-hq500k-v1`, profile
`core-v1-hq500k`, candidate `cand_0f52fdc62f6b4969`. See
`colmap-trellis/docs/recovery/HQ-500K-RECOVERY.md` for exact copy commands, lineage, metrics,
and the best-effort rebuild command.

The control has 500,000 triangles, is watertight/winding-consistent/one
component, and has mean held-out silhouette IoU `0.7794807`. Its surface comes
primarily from `detail_strict` measured COLMAP depth, strict fusion, and
screened Poisson, not the fast hybrid SDF.

## First implementation objective

Implement only the minimum `masked_colmap_hq` graph:

1. split dense workspace construction from PatchMatch in
   `reconstruction_pipeline.py`;
2. create aligned masks before dense matching/fusion;
3. make solved-pose coverage selection actually select 48 or 64 training views;
4. add audited native masked crops and corrected intrinsics to
   `stage2/dense_workspace.py`;
5. build selected-view `patch-match.cfg`;
6. pass the mask directory to COLMAP `stereo_fusion` through
   `--StereoFusion.mask_path`;
7. mesh the fused measured cloud through existing Poisson/repair/export without
   a uniform SDF.

The locally installed COLMAP 4.2 help has already been checked: PatchMatch has
no mask argument, while StereoFusion does have `mask_path`. Do not start by
rewriting binary depth maps.

## First benchmark

Freeze the Phoenix video, sparse solution, held-outs, evaluation size, Poisson
settings, scale/orientation, and 500K triangle target. Run exactly:

1. classical immutable HQ 500K control;
2. masked COLMAP HQ with 48 coverage-selected views;
3. masked COLMAP HQ with 64 coverage-selected views.

Use one strict dense preset, 12% crop padding, no crop upscaling, maximum crop
dimension 1600, and the same held-out evaluation. Only test 15% padding after
the view-count comparison if masks show edge loss.

## Promotion gates

- no visible voxel terraces in matched clay renders;
- real relief and crease preservation;
- mean held-out silhouette approximately at least the `0.7795` control without
  material boundary regression;
- fused background fraction below 0.5%;
- watertight, winding-consistent, one-component printable STL;
- under 45 minutes normally and under 50 minutes hard.

These runtime values are planning targets until the first full run completes.

## Local environment

```text
Windows workspace: C:\Users\Ben\Desktop\3d Model Pipeline Worker
WSL distribution: Ubuntu-24.04
Python: /home/ben/photo3d-pipeline/.venv/bin/python
Repo: C:\Users\Ben\Desktop\3d Model Pipeline Worker\colmap-trellis
```

Use WSL explicitly; bare Windows Python is not the qualified environment.
Preserve the dirty worktree and do not overwrite existing run IDs.

## Explicitly deferred

- new MVS/reconstruction backends;
- VGGT global geometry or global completion;
- global CUMVS fusion;
- another smoothing/subdivision sweep on the binary SDF carrier;
- OpenMVS shipping decisions before the AGPL legal review;
- broad dense-parameter tuning before the controlled 48/64 result.
