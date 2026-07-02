# Session Notes — Modal 3D Pipeline, 2026-07-01 → 07-02

One overnight session: implemented the full Modal MVP from the design spec, ran three real
captures through it, and iterated the mesh-cleanup stack against what the outputs actually
looked like. Two of three captures ended at Excellent (phoenix 91/100, sneaker 100/100 with
a passing STL); the third (IMG_1928) was killed as capture-limited.

## What went well

- **The spec's architecture held up.** All 21 stages of the §5 graph, the §12 artifact
  layout, §11 gates/scoring, and §15 error codes went from doc to running code without
  redesign. Stage boundaries + per-stage manifests made every fix below a ~6-minute
  partial rerun instead of a 45-minute full one — that resume discipline was the single
  highest-leverage design decision of the spec.
- **Manifest resume survived real chaos**: COLMAP flag renames, OpenMVS build failures,
  two mid-run Modal container preemptions — every time, the job resumed at the right
  stage. (Preemptions exposed that volume commits only happened at job end; now every
  stage checkpoints.)
- **Quality gates worked as designed.** Gate 1 flagged IMG_1928's soft footage (median
  LapVar 25 vs 1929's 244, 49% blur-rejected) before any GPU spend; SfM stats predicted
  final quality accurately across all three captures (18k/80k/12k sparse points →
  91/100/killed).
- **The object-isolation arc landed**: rembg masks → dilated point-carve → de-stray →
  Poisson → plane cut → MeshFix seal turned a room-scan into a watertight, object-only,
  photo-textured model with a printable STL.
- **MRF texturing (OpenMVS master) is the perceived-quality jackpot** — score jumped
  64 → 91 on the same geometry the moment photo projection replaced vertex colors,
  exactly as the spec's §1 priority order predicted.

## What broke, and the lesson each time

| Break | Root cause | Lesson |
|---|---|---|
| SfM crash on first run | COLMAP 4.1 renamed `--SiftExtraction.*` | Don't pass flags whose values are defaults; probe the image before burning a run |
| InterfaceCOLMAP/TextureMesh buffer overflow | OpenMVS v2.3.0 predates Ubuntu 24.04's fortified glibc | Pin *new enough*, not just pinned; base images silently rebase (`latest` → 24.04) |
| OpenMVS master build (4 failures) | vcpkg-era deps: boost-exception, nanoflann, TinyEXIF chain, CGAL 6, OpenCV 4.7 constant | Enumerate deps from the repo once instead of whack-a-mole; delete modules you don't need (SFM strip) |
| Swiss-cheese mesh | Density trim deletes Poisson's honest bridges over glossy/sparse patches | On carved clouds, don't trim at all — webbing > holes; watertight-by-construction is the asset |
| 12k-triangle mesh collapse | Stray carve survivors inflated the bbox; Poisson depth is relative to it | De-stray before Poisson, always |
| Scrambled "camo" texture + distorted geometry | Aggressive occlusion-carve (seen≥3, 60%, patch-wise) condemned thin rim faces in scattered micro-patches; MeshFix rebuilt the swiss cheese wrong | **Carves must be conservative + all-or-nothing guarded.** Distributed micro-removal before a global repair is the worst possible combination |
| Color-based carve backfired | Background ring sample includes the object's own shadow; shadow colors ≈ object colors | Color separation needs an illumination-invariant model, not RGB stats — parked |
| "White model" / "texture killed" false alarms | macOS Quick Look drops GLB textures; untextured STL looks melted vs the same geometry textured | Verify in a real glTF viewer; STL softness is mostly missing texture (spec §8), not broken geometry |
| "Scrambled camo" false alarm on the final no-carve phoenix (2026-07-02 AM) | macOS Preview converts GLB→USDZ on the fly (`model_hq.usdz — Locked` in the title bar) and scrambled the UVs in conversion; the GLB on disk was clean | Quick Look lies two ways: drop *or* scramble. Verify with `render_glb.py` (renders the file's actual UV/texture data to PNG) before touching the pipeline |

## Next steps (quality, in impact order)

1. **Texture from original-resolution frames** (§9's top rule; currently working-res) —
   biggest remaining perceived-quality lever, plus xatlas re-bake + normal-map baking.
2. **Full tier for real use** (`--tier full`): Poisson depth 10 + higher dense res —
   what an untextured STL's crispness lives on.
3. **Dense-stage speed**: COLMAP PatchMatch is 34 min/100 frames on L4 and dominates
   cost. Options: lower preview dense res, L40S (~2×), or per-view fan-out later.
4. **Plane-cut offset tuning** for soft surfaces (carpet pile left a slab under the shoe).
5. **Better masks before smarter carves**: rembg fills gaps between thin structures
   (perch bars) and sometimes excludes stands — SAM2-class masks would make the
   already-built carve machinery much more accurate. Don't add more carve heuristics
   on top of blobby masks.
6. Splat branch (gsplat) for shiny/thin objects — near-free on Modal, per spec §10.

## Hardening round — 2026-07-02 daytime (all shipped + verified)

Executed the approved plan in `~/.claude/plans/validated-stargazing-engelbart.md`
(changes 1–7). Verified by resume-rerunning both reference jobs on the rebuilt image:
texture stages only (~3 min each), scores held — phoenix 91, sneaker 100.

1. **Runtime fully pinned.** Base image by digest (`colmap/colmap@sha256:d00cb611…`),
   all 13 pip packages, OpenMVS commit `4694dedd`, VCG commit `658ba36d` — all probed
   from the last known-good image first (`probe_image.py::probe_versions`), then pinned
   to exactly those. Image rebuilds are now deterministic.
2. **Provenance in every report.** `quality.json` gains an `environment` block (library
   versions, COLMAP version, TextureMesh presence) — output regressions now bisect by
   diffing two reports.
3. **`fill_holes` pymeshfix call made direct.** The probe proved `mf.v`/`mf.f` never
   existed in the shipped version (0.18.1); the blind dual-API fallback was live code
   on every run. Now uses `.points`/`.faces` against the pin.
4. **Timeout 3h → 6h** for full-tier headroom.
5. **`RenderTurntable` stage (non-fatal).** Every job ships `preview/turntable.png`,
   rendered from the deliverable's own UVs/texture (shared code with `render_glb.py`).
   This is the artifact that would have prevented both Quick Look false alarms.
6. **`test_gates.py`** — free local regression tests: E201/E202 gates, pHash dedup, cap
   thinning, relative sharpness floor, carve patch guard, and exact score reproduction
   of both reference jobs. 8/8 passing. (Needs python ≥3.10; system 3.9 is too old —
   use `~/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12`.)
7. **Original-resolution texturing (the #1 lever) is live.** `_fullres_texture_workspace`
   rescales the solved intrinsics to each original's true size via pycolmap, undistorts
   the originals, and TextureMesh projects from those; guarded fallback to the work-res
   path; `texture_source: fullres|workres` in metrics. Measured: **+42% texture pixels
   per unit surface on both jobs** (phoenix 0.45→0.64 Mpx, sneaker 0.57→0.81 Mpx —
   exactly the theoretical 1.44× for 1080p sources; 4K photo captures will gain ~6×).
   Atlas tier metrics no longer fabricate sizes above the source.

Reference inputs for reruns: `outputs/printbridge/vram-test/assets/phoenix_orbit.mov`
and `~/Downloads/IMG_1929.MOV`. Deferred (unchanged order): xatlas re-bake + normal maps
(also fixes the 15–19% atlas packing utilization), gltfpack/KTX2, SAM2 masks, splats,
GLOMAP, `--gpu` param / warm containers.

## Capture-side guidance confirmed this session

Sharpness in, quality out: the sneaker (median LapVar 244) hit 100/100 on the first
full-stack pass; the phoenix (87, glossy + dim) needed the webbing compromise; IMG_1928
(25, fast motion) wasn't worth the GPU. Slow orbit + diffuse light beats any amount of
pipeline tuning.
