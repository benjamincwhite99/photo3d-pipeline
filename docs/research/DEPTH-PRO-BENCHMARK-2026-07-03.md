# Apple Depth Pro Benchmark - 2026-07-03

## Summary

We tested Apple's `ml-depth-pro` as a possible Track C detail-recovery model for the
phoenix job. The goal was not to replace COLMAP/MVS geometry, but to see whether a
monocular model could add tiny high-frequency residual detail to the existing measured
mesh, then survive the same conservative multi-view voting discipline used in the
detail-recovery experiment.

Result: Depth Pro is fast enough on Modal and produces watertight displaced STLs, but it
does not currently clear the bar for production pipeline insertion. Increasing views from
10 to 50 and 100 improved vertex visibility coverage, but did not improve accepted
multi-view agreement. Rejection worsened and the displaced fraction stayed flat around
21%, which looks like correlated monocular-depth bias rather than real detail emerging
from more views.

Recommendation: keep this as an experimental sidecar. Do not wire it into
`reconstruction_pipeline.py`'s default STL path yet.

## Files Added

| File | Purpose |
|---|---|
| `experiments/detail-recovery/bench_depth_pro_phoenix.py` | Local/offline benchmark runner. Prepares crops, runs Depth Pro inference, aligns residuals to trusted mesh depth, fuses offsets, writes STLs and metrics. |
| `depth_pro_benchmark_modal.py` | Modal L4 wrapper for the same benchmark against the existing `photo3d-jobs` volume. Caches Apple's `depth_pro.pt` checkpoint in the Modal volume and downloads only small result artifacts. |
| `DEPTH-PRO-BENCHMARK-2026-07-03.md` | This report. |

Generated outputs live under `outputs/` and `experiments/detail-recovery/out/`, both
ignored by git.

## Setup Performed

Local checks found:

- `outputs/phoenix01` only had deliverables, not the full intermediates.
- The benchmark needed `dense/workspace/images`, `dense/workspace/sparse`,
  `mesh/object_highpoly.ply`, and `mesh/export.ply`.
- Modal volume download command from `pipeline_modal.py`/README was used to fetch the
  full job:

```bash
modal volume get --force photo3d-jobs jobs/phoenix01 ./outputs/phoenix01-full
```

Local dependency probing also found the system Python was missing `torch`, `depth_pro`,
and `pycolmap`, so an isolated local benchmark venv was created:

```bash
python3 -m venv .venv-depthpro-bench
.venv-depthpro-bench/bin/python -m pip install 'numpy<2' pillow scipy matplotlib trimesh open3d pycolmap torch torchvision timm modal pillow-heif
```

Apple Depth Pro was cloned outside the repo workspace and the checkpoint was downloaded:

```bash
git clone --depth 1 https://github.com/apple/ml-depth-pro.git /Users/benjaminwhite/Documents/Codex/ml-depth-pro
curl -L https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt \
  -o /Users/benjaminwhite/Documents/Codex/ml-depth-pro/checkpoints/depth_pro.pt
```

The local path worked but was too slow on MPS: the first two frames took about 93s and
61s. We stopped it and moved the benchmark to Modal.

## Modal Run

The Modal runner mounts the existing `photo3d-jobs` volume at `/data`, runs on an L4 GPU,
and uses `/data/jobs/phoenix01` directly. The first run built a separate experimental
image and cached the 1.8GB Apple checkpoint at:

```text
/data/depth_pro/checkpoints/depth_pro.pt
```

Command:

```bash
.venv-depthpro-bench/bin/modal run depth_pro_benchmark_modal.py \
  --job-id phoenix01 \
  --counts 10,50,100 \
  --precision fp16 \
  --plots 3
```

Remote output:

```text
/data/jobs/phoenix01/depth-pro-benchmark
```

Local downloaded output:

```text
outputs/phoenix01-depth-pro-benchmark
```

## Results

`pm` below means per-mille of the export mesh bounding-box diagonal, matching the existing
detail-recovery experiment convention.

| Requested frames | Analyzed frames | Depth Pro sec/frame | Median HP residual RMS | Median texture corr | Seen >=3 frac | Displaced frac | Vote reject frac | Offset RMS | Offset p95 | Watertight |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | 10 | 0.643 | 88.88pm | 0.316 | 71.5% | 21.9% | 69.4% | 3.89pm | 5.00pm | yes |
| 50 | 50 | 0.553 | 93.76pm | 0.336 | 93.5% | 20.7% | 77.8% | 4.40pm | 5.00pm | yes |
| 100 | 100 | 0.559 | 92.85pm | 0.345 | 95.2% | 21.2% | 77.8% | 4.45pm | 5.00pm | yes |

Result artifacts:

```text
outputs/phoenix01-depth-pro-benchmark/summary.csv
outputs/phoenix01-depth-pro-benchmark/summary.json
outputs/phoenix01-depth-pro-benchmark/n010/analysis/depthpro_displaced.stl
outputs/phoenix01-depth-pro-benchmark/n050/analysis/depthpro_displaced.stl
outputs/phoenix01-depth-pro-benchmark/n100/analysis/depthpro_displaced.stl
```

Each displaced STL was about 25MB and passed watertight/winding checks.

## Interpretation

The important test was whether more views produced more agreement. They did not.

- Vertex visibility improved from 71.5% at 10 frames to 95.2% at 100 frames.
- Accepted displaced coverage stayed flat around 21%.
- Vote rejection worsened from 69.4% to 77.8%.
- Offset p95 hit the 5pm cap in all runs.

That pattern suggests Depth Pro's residual field is not converging toward a shared
physical signal as views increase. It is more consistent with model bias or edge/shading
structure that the voting gate mostly rejects. This matches the earlier DA-V2 lesson:
more views do not rescue a monocular model if its per-view errors are correlated.

Depth Pro is still useful as a sidecar:

- It is fast enough on Modal for experiments, around 0.55s/frame after warmup.
- It produces printable/watertight topology because the displacement stage never changes
  topology.
- The residual PNGs and STLs are useful for visual inspection and future model
  comparison.

But it should not overwrite `mesh/export.ply` in the production pipeline today.

## Where This Would Slot If It Worked

If a future model clears the evidence bar, the stage would slot after `DecimateMesh` and
before `GenerateTextures`:

```text
FuseDepthMaps
-> GenerateMesh
-> CleanMesh
-> RemoveArtifacts
-> FillHoles
-> DecimateMesh
-> RecoverPhotoDetail    # experimental future stage
-> GenerateTextures
-> GenerateTextureAtlas
-> GeneratePreviewGLB
-> GenerateExports
```

Inputs:

- `mesh/export.ply` - the export mesh to displace.
- `mesh/object_highpoly.ply` - trusted high-poly surface for visibility/depth anchoring.
- `dense/workspace/sparse` - COLMAP cameras and poses.
- `dense/workspace/images` - posed undistorted frames.
- optional `masks/` - to reject background and silhouette junk.
- model predictions per selected frame.

Outputs:

- `mesh/export_mvs.ply` - backup of the unmodified MVS export mesh.
- `mesh/export.ply` - displaced mesh only if feature-flagged and gates pass.
- `mesh/photo_detail_offsets.npz` - debug/offset data.
- `mesh/photo_detail_report.json` - frame count, rejection, offset, cap, watertight,
  and timing metrics.
- residual diagnostic PNGs.

Rules before production:

- Feature flag only.
- Off by default.
- Skip for `surface=smooth`.
- Never use it to repair structural geometry.
- Never allow it to replace COLMAP/MVS as the trusted low-frequency shape.

## Promotion Bar

Do not add this to the main pipeline unless a future model shows all of:

- 10 -> 50 -> 100 views improves agreement, not just visibility.
- Vote reject drops well below the current ~70-78%, ideally below 40%.
- Displaced fraction increases with more views in real detailed regions.
- Offsets stop clustering at the cap.
- Results hold on phoenix plus at least one other detailed object.
- Smooth objects like the sneaker do not get rougher.

Until then, the production quality path remains:

1. Track A/B measured-geometry preservation.
2. Full tier / higher dense resolution.
3. Better capture quality.
4. xatlas re-bake and normal-map bake for perceived GLB detail.
5. SAM2-class masks and material/surface guidance.
