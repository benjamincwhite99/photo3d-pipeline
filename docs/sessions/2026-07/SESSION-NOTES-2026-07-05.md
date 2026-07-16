# Session Notes — 2026-07-05: STL geometry/printability round (audit → implementation)

Full pipeline audit (input → STL) then implementation of the highest-impact fixes.
Commits: `a94b4b73` (pipeline changes), `d95fdd2f` (probe instrument).
Plan file with the full ranked audit: `~/.claude/plans/goofy-bouncing-donut.md`.

## ⚠️ Validation state when this was written

`test_gates.py` 14/14 locally. **Modal E2E validation was IN FLIGHT (3 runs), results
not yet confirmed.** Local `outputs/phoenix01` + `outputs/img1929` were backed up to
`outputs/backup-2026-07-05/` before launching. To pick up:

1. Check the runs landed: `outputs/phoenix01/`, `outputs/img1929/` (resume runs — new
   masks→mesh→exports with dense cached; expect scores ~91 / ~100 held) and
   `outputs/phoenix01print/` (fresh `--tier print` run — the headline geometry test).
2. Compare STLs: `python probe_mesh.py outputs/backup-2026-07-05/phoenix01/exports/model.stl outputs/phoenix01*/exports/model.stl`
   Baselines (old STLs): phoenix wave 1.898‰ / lap 0.191; sneaker wave 1.695‰ / lap 0.158.
   Success = print-tier wave amplitude measurably below 1.9‰, scores held, `stl: ok`,
   printability block in `exports/export_manifest.json`, dims ~100mm.
3. Check `quality.json → metrics.GenerateMesh.poisson_depth` (adaptive now; expect 10–11
   where spacing supports it) and `metrics.GenerateMasks.median_area` (isnet vs u2net).
4. Slicer check: STL should import at 100 mm, right way up, base on the bed.
5. Then update design doc §19 + README + this file with the measured results.

## What shipped (commit `a94b4b73`)

All in `reconstruction_pipeline.py` unless noted; no new deps; 11 → 14 gate tests.

1. **`print` tier** — preview intake (100 frames) + full-tier dense (1600px) + Poisson
   depth 10. Rationale: 07-03 measurements proved cm-scale STL waviness is dense-MVS
   data starvation, unfixable downstream. `--tier print` on both entrypoints.
2. **Adaptive Poisson depth** (`_poisson_depth_for` + wiring in `generate_mesh`) —
   octree level chosen from measured median point spacing vs bbox diag, clamped
   [7, tier+2], hard cap 11, RAM guard kept. Flat constants blur resolved detail when
   cells are coarser than points. Metrics gain `point_spacing_frac`.
3. **STL export rework** (`_export_stl`, `_print_transform`, `_minimal_rotation_to_z`,
   `_printability` in `generate_exports`):
   - degenerate/duplicate-face cleanup, then repair ladder: `fill_holes` → guarded
     pymeshfix (same area≥0.80/faces≥0.5 guards as the FillHoles stage). Fails closed
     (E602) as before.
   - **print normalization**: support-plane normal → +Z (minimal Rodrigues rotation —
     trimesh `align_vectors` adds an arbitrary Z-twist, don't use it), longest dim →
     `--target-size-mm` (default 100), XY-centered, base at z=0. Plane comes from
     `metadata/support_plane.json`, now persisted by `_cut_support_plane`; no plane →
     `orientation: "as-scanned"`, scale/base still applied.
   - **printability block** in `export_manifest.json` + quality metrics: watertight,
     winding, components, degenerate_faces_removed, volume, dims_mm,
     self_intersecting (open3d check, only ≤150k tris — it's O(n²); larger = "unchecked").
4. **Mask model**: rembg `u2net` → `isnet-general-use` (`generate_masks` + image bake in
   `pipeline_modal.py`). Cleaner silhouettes → tighter `_mask_carve`. Warn-only stage.
5. **Frame-selection floor cap**: percentile-35 floor now capped at LapVar 100 —
   uniformly sharp captures keep full coverage instead of shedding 35%.
   (`test_relative_floor_keeps_sharpest_65pct` → `test_relative_floor_capped_at_absolute_sharp`.)
6. **`probe_mesh.py`** (commit `d95fdd2f`) — printability + roughness instrument
   (lap residual/edge + 5↔45-pass band-pass waviness in ‰diag, the 07-03 metrics).

## Audit findings NOT implemented (deferred, impact order)

1. **OpenMVS CUDA `RefineMesh`** for the print tier — photometric mesh refinement
   against source photos; the genuine geometry step-change (design doc §19 item 6).
   Needs a CUDA OpenMVS image build (current build is CPU-only, TextureMesh only).
2. **SAM2-class masks** → only then re-enable aggressive carving (all aggressive carve
   variants are disabled on purpose — rembg-mask dead-end, see 07-02/07-03 notes).
3. **True metric scale**: EXIF focal + sensor DB for photo inputs; printed ArUco marker
   option. Today's STL scale is deterministic normalization (100mm), not metric.
4. **Thickness / min-feature printability analysis** (ray-cast sampling on export mesh)
   → warn "features below 0.8mm at this size" + suggested scale-up.
5. **Coverage-aware frame selection** (viewpoint binning) — current selection is
   sharpness + pHash + temporal thinning only; uneven angular coverage undetected
   until SfM.
6. **GLOMAP mapper + vocab-tree loop closure** for long orbit videos (drift).
7. **PatchMatch/stereo_fusion param tuning** — left at defaults; only touch with A/B
   evidence via probe_mesh.
8. **xatlas re-bake + normal-map bake** (visual/GLB side; reuses `_nearest_on_mesh`).
9. **Speed pass** (deliberately after quality): L40S `--gpu` param, warm containers,
   NVDEC decode, GPU rembg, stage fan-out via Modal `.spawn()`.
10. Self-intersection check above 150k tris needs a BVH pair test (open3d's is O(n²));
    also a repair path if the detail transfer ever introduces self-crossings on thin
    features (only measured/reported today, not repaired).

## Gotchas added this session

- `trimesh.geometry.align_vectors(a, b)` maps a→b but with an arbitrary twist about
  the target axis — use `_minimal_rotation_to_z` for orientation work.
- Local test venv: no repo venv has all deps; tests ran in a scratchpad py3.12 venv
  (numpy pillow imagehash scipy trimesh open3d pymeshfix networkx). `pip install` those
  anywhere ≥3.10 to run `test_gates.py`.
- The isnet bake changes a Modal image layer → first run after pull rebuilds (~min).
- Don't confuse this repo's TIERS (preview/full/print) with the printbridge COLMAP
  track's "happy medium"/"max-speed" presets (`outputs/printbridge/vram-test/colmap/`)
  — separate codebases.
