# Photo/Video → 3D Reconstruction — Modal MVP

A runnable Modal implementation of the
[`photo-video-to-3d-pipeline-design.md`](docs/architecture/photo-video-to-3d-pipeline-design.md)
specification: upload a
video or a set of photos of an object, get back a textured 3D mesh (GLB/OBJ/STL/PLY),
a web preview, and a quality report.

Documentation starts at [`docs/INDEX.md`](docs/INDEX.md). It is the table of
contents for the repository and the home note for the Obsidian vault.

## Development workspace

This checkout is the documentation hub and production worker inside a
multi-repository workspace. The independently versioned research workers are
cloned beneath it so their relative documentation links work without mixing
their Git histories:

- `colmap-trellis/` - Stage 2 classical and hybrid reconstruction research;
- `trellis2-vram-test/` - standalone TRELLIS AI worker and VRAM qualification;
- `vggt-dsine-refiner/` - standalone normal-guided surface-refinement prototype.

See [`WORKSPACE-MAP.md`](docs/architecture/WORKSPACE-MAP.md) for ownership and
artifact boundaries. On a new Mac or Windows machine, clone this repository and
run [`bootstrap-workspace.sh`](scripts/bootstrap-workspace.sh) or
[`bootstrap-workspace.cmd`](scripts/bootstrap-workspace.cmd). Generated runs,
weights, checkpoints, vendor clones, environments, and credentials remain local.

## Stage 2 status

Stage 2 now includes an executable classical evidence/fitting candidate and a
fresh-video fast path that branches after sparse COLMAP cameras:

```text
COLMAP sparse -> DA3 -> VGGT envelope -> CUMVS crop witnesses
              -> master SDF -> CasDiff uncertainty route
              -> final SDF -> adaptive mesh -> held-out evaluation
```

The fresh Phoenix run completed the customer path in 5:16 and matched the
classical control's mean held-out silhouette, but its surface is visibly
grainy/blocky and shallow detail is poor. It remains record-only: the current
score validates outline/background isolation and mesh integrity, not fine
surface fidelity. Start with:

- [`STAGE2-STATUS-2026-07-15.md`](colmap-trellis/docs/stage2/STAGE2-STATUS-2026-07-15.md)
- [`STAGE2-RUNBOOK.md`](colmap-trellis/docs/stage2/STAGE2-RUNBOOK.md)
- [`STAGE2-NEXT-STEPS.md`](colmap-trellis/docs/stage2/STAGE2-NEXT-STEPS.md)

The regular Modal workflow documented below remains the accepted fallback.

The spec targets a local RTX 5070 Ti box; this MVP swaps that single box for a Modal
L4 GPU container (the exact GPU class the spec says the pipeline was tuned for, §14).
Everything else — stage graph (§5), artifact layout (§12), quality gates (§11), error
codes (§15) — follows the spec.

## What it does

```
upload → validate → extract/score/select frames → normalize
       → COLMAP SfM (SIFT-GPU + matching + mapper) → bundle adjust → sparse gate
       → COLMAP PatchMatch dense + fusion → Open3D screened Poisson
       → clean / remove floaters / fill holes / Taubin smooth / decimate tiers
       → OpenMVS TextureMesh (MRF texturing; vertex-color fallback)
       → GLB preview + OBJ/STL/PLY exports + ZIP bundle + quality report
```

All 21 stages run sequentially in one container but keep the spec's stage boundaries,
per-stage logs, and per-stage `manifest.json` — so they can be split into separate
workers later (spec §4), and re-running a job ID resumes at the first incomplete stage.

## Setup

```bash
pip install -r requirements.txt   # just `modal`
modal setup                        # authenticate (opens browser)
```

First run builds the container image (COLMAP base + OpenMVS compile): expect
~15–30 minutes once, cached afterwards.

## Run

```bash
# Video (20–90s orbiting the object works best)
modal run pipeline_modal.py --input ./test_video.mp4

# Photo ZIP (20–200 photos, 60–70% overlap between shots)
modal run pipeline_modal.py --input ./test_photos.zip

# Photo folder (zipped automatically before upload)
modal run pipeline_modal.py --input ./my_photos/

# Full quality tier (higher dense resolution, deeper Poisson, 4K-class atlas)
modal run pipeline_modal.py --input ./test_video.mp4 --tier full

# Resume/re-run a job (skips stages whose artifacts survive on the volume)
modal run pipeline_modal.py --input ./test_video.mp4 --job-id abc12345
```

### Supported inputs
- **Video**: `.mp4 .mov .m4v .avi .mkv .webm` — 10s–10min, ideally 20–90s circling the object
- **Photos**: `.jpg .jpeg .png .heic .heif .tif .webp .bmp` — 12 minimum (hard floor), 60–120 recommended, 500 max — as a `.zip` or a folder

## Outputs

Deliverables download to `./outputs/{job_id}/`:

```
outputs/{job_id}/
  preview/model.glb            # web preview mesh (drop into https://gltf-viewer.donmccurdy.com/)
  preview/turntable.png        # 4-view render from the file's own UVs/texture — trust this,
                               #   not macOS Quick Look (it drops or scrambles GLB textures)
  exports/model_hq.glb         # download-quality GLB
  exports/model.stl            # only if the watertight gate passes (§8)
  exports/pointcloud.ply       # dense colored point cloud
  exports/zips/obj_package.zip # OBJ+MTL+texture (when MRF texturing succeeded)
  exports/zips/all_formats.zip # everything above, bundled
  exports/export_manifest.json # per-format ok/unavailable status + reasons
  reports/quality.json         # full §11 report: score, dimensions, per-stage metrics/timings
  reports/quality_user.json    # user-facing score + warnings
  metadata/                    # validation, frame scores, selection, BA, sparse stats
  logs/{Stage}.log             # per-stage subprocess logs
```

Heavy intermediates (extracted frames, depth maps, high-poly meshes — the full §12
layout) persist on the Modal volume:

```bash
modal volume ls  photo3d-jobs jobs/
modal volume get photo3d-jobs jobs/{job_id} ./outputs/{job_id}-full
```

**A successful run** ends with `Job xxxxxxxx: COMPLETE — quality NN/100 (Good)` and a
`preview/model.glb` you can open in any glTF viewer. `complete_with_warnings` means
the model shipped but the quality report lists capture issues.

## Spec coverage

**Implemented:** intake + validation (§2 A); video frame extraction, sharpness/pHash
scoring, blur rejection, dedup, frame cap, normalization (§6); photo intake incl. HEIC
(§7); Gate 1 and Gate 2 (§11); COLMAP SfM with GPU SIFT, sequential (video) /
exhaustive (photos) matching, incremental mapper, bundle adjustment, registration-rate
gate (§2 B); COLMAP PatchMatch dense + geometric-consistency fusion (§2 C — spec allows
COLMAP or OpenMVS here); Open3D screened Poisson with density trim + RAM-guarded depth
(§8); mesh cleanup, floater removal with over-removal guard, hole fill, Taubin smooth,
quadric decimation tiers (§8); OpenMVS TextureMesh MRF texturing with atlas tiers (§9);
GLB preview with 25MB cap, gated STL, OBJ zip, PLY, all-formats bundle (§13); per-stage
logs/manifests/timings, manifest-based resume, transient-retry with degradation ladder
(§4/§14); composite quality score + capture-language error messages (§11/§15); rembg
masks + point-cloud visibility carving + RANSAC support-plane cut (§8) — **local worker
only**, SAM2 boundary refinement on top of rembg's localization (2026-07-04): rembg finds
the object roughly, SAM2 (box-prompted from rembg's own bbox) tightens the boundary;
falls back to rembg alone when SAM2/CUDA aren't available (Modal doesn't bundle it yet —
`reconstruction_pipeline.py` degrades gracefully either way).

**Best-effort / not yet implemented** (all flagged in code with `ponytail:` comments or
warnings): GLOMAP (incremental mapper only — the spec's sanctioned fallback); pass-2
local-best-frame video re-decode, optical-flow motion analysis, E203 pure-rotation
detection (§6); face-level mask carving in `RemoveArtifacts` (disabled on purpose — see
`SESSION-NOTES-2026-07-02.md` — aggressive carving scrambled textures on rembg-quality
masks; revisit now that SAM2 masks exist, but don't re-enable on a hunch, measure first);
Gaussian splats (§10 — spec says v1.x, don't block MVP); OpenMVS RefineMesh; xatlas
re-bake + normal-map baking (uses the TextureMesh atlas directly); gltfpack
meshopt/KTX2 compression and thumbnail renders; FBX/USDZ (badged unavailable);
original-resolution texturing (textures from working-res frames); coverage/azimuth
binning; scale estimation. If the OpenMVS build ever fails, texturing degrades to
vertex colors with a warning rather than failing the job.

## Common failures

| Message | Meaning | Fix |
|---|---|---|
| E101/E102 at ValidateInput | unreadable/too little media | MP4 or JPG/HEIC; ≥12 photos or ≥10s video |
| E201 "too blurry" | >70% frames below sharpness floor | move slower, more light |
| E202 "not enough distinct viewpoints" | <20 frames after dedup | walk around the subject |
| E301/E302 at RunSfM | photos don't connect / <40% registered | more overlap; orbit, don't pan |
| E304 "not enough surface detail" | <1k sparse points | matte textured objects; avoid glass/shine |
| E401/E402 at dense | depth maps or fusion too weak | more views, better light |
| STL "unavailable" badge | mesh isn't watertight after repair | expected for open scans; not a job failure |

Every failure still writes `reports/quality.json`, `reports/job.json`, and stage logs.

## Debugging

- `modal run` streams all stage progress lines (`[ 42.0%] RunDenseReconstruction ...`) live.
- Per-stage subprocess output: `outputs/{job_id}/logs/{Stage}.log` (also on the volume).
- Stage metrics/timings: `reports/quality.json` → `metrics`, `timings_s`, `stage_status`.
- Re-run with the same `--job-id` to resume after the last good stage instead of recomputing.
- `python test_gates.py` (local, no Modal/GPU) regression-tests the frame-selection gates,
  the quality-score math against the two reference jobs, and the carve patch guard.
- `python render_glb.py any_model.glb` renders any GLB/OBJ's actual texture data to PNG.
- The pipeline core also runs outside Modal on any box with colmap+ffmpeg installed:
  `python reconstruction_pipeline.py --input vid.mp4 --job-dir ./jobs/test --tier preview`

## Next steps (spec §17/§18 order)

1. Calibrate the gates on real captures (matte toy, shoe, shiny mug, fast-pan video —
   the spec's M0 test set) and build the §15 regression set.
2. Texture from original-resolution frames + xatlas re-bake + normal-map baking (§8/§9)
   — the biggest download-quality lever.
3. gltfpack (meshopt+KTX2) for the preview GLB; thumbnail/poster renders.
4. ~~GenerateMasks (rembg → SAM2)~~ done (local worker, 2026-07-04) + mask carving +
   support-plane cut — biggest cleanup win. Next: measure whether SAM2-quality masks
   now justify re-enabling face-level carving in `RemoveArtifacts` (parked, not yet
   revisited).
5. Gaussian splat branch (gsplat) + splat-only rescue for shiny/thin objects (§10).
6. Split stages into separate Modal functions per resource lane (§4) — the manifest
   discipline is already in place, so this is wiring, not redesign.
