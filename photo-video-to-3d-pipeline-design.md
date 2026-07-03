# Photo/Video → 3D Reconstruction Pipeline — Full Technical Design

Scope: the reconstruction pipeline and worker system only. No auth, billing, or app shell. Polycam is used strictly as a public benchmark for output category and UX quality; everything below is an original design built on open tooling with commercially safe licenses.

**Deployment profile: OBJECT-ONLY capture, single local worker.**
Hardware: RTX 5070 Ti (16GB VRAM, Blackwell/sm_120), Ryzen 7600X (6c/12t Zen4), 48GB DDR5, NVMe.
Implications baked into this doc:
- All room/scene branches removed — Poisson is the only meshing path, masks are on by default, coverage logic assumes an orbitable subject.
- One GPU ⇒ GPU stages **serialize** (no parallel splat branch); the job graph is unchanged, only the scheduler runs one GPU stage at a time.
- No cloud queue/autoscaling — a local runner with the same stage/manifest design, so you can lift it to cloud workers later without redesign.
- **Build note (important):** the 5070 Ti is sm_120 — prebuilt COLMAP/OpenMVS/PyTorch binaries with older CUDA will not run. You need CUDA 12.8+ builds: compile COLMAP and OpenMVS from source with `-DCMAKE_CUDA_ARCHITECTURES=120`, and use PyTorch cu128+ wheels for gsplat/SAM2.

---

## 1. Output Target (Polycam-category, product perspective)

What "good" means to the user, in priority order:

1. **A clean textured mesh** — no floaters, no background shell fragments, no melted blobs. The silhouette reads correctly from every angle; the base is either cleanly cut or plausibly closed.
2. **Texture quality carries the product.** Users forgive ~1–2mm geometric error; they do not forgive smeared, ghosted, or seam-riddled textures. Texture projection quality is the single biggest perceived-quality lever — invest disproportionately here.
3. **Geometry completeness, honestly bounded.** Unseen surfaces (object underside, occluded corners) should be either cleanly absent or minimally hallucinated via hole fill — never large invented lumps.
4. **Instant, smooth web preview.** GLB that loads in <5s on mid-range mobile, renders at 60fps: ≤150k triangles, ≤2K compressed textures, Draco/Meshopt + KTX2.
5. **Exports that work in target software on first import**: GLB/GLTF, OBJ+MTL+PNG, STL (only when print-viable), PLY, FBX, USDZ, splat formats.
6. **Optional splat visualization** — for shiny, thin, or fuzzy objects (glassware rims, plants, plush, jewelry), a Gaussian splat view renders what the mesh can't. Ship it as an extra render mode, not a replacement for mesh.
7. **Scale/measurement support (best-effort).** Pure photogrammetry has scale ambiguity. Recover approximate scale from: EXIF focal length + known sensor + heuristics (weak), ARKit/ARCore pose metadata from guided capture (strong, later), or a user-entered reference dimension (simple, ship early). Report a `scale_confidence` value; only enable measurement UI above a threshold.
8. **Clear failure and quality messaging.** When a scan fails, tell the user *why in capture terms* ("the video was too blurry — move slower") not pipeline terms ("bundle adjustment diverged"). Partial success (preview-only, splat-only) beats hard failure.
9. **Tolerable latency.** Realistic targets on the 5070 Ti box (§14 for the full breakdown): preview-quality object ≈4–7 min wall clock; full-quality object ≈12–20 min; +8–15 min if splat mode is requested (serialized on the single GPU). Show live stage-level progress; users tolerate long waits when progress moves.

---

## 2. End-to-End Reconstruction Pipeline

Ordered stages, upload → final model. Stages map 1:1 onto jobs in §5.

**Phase A — Intake (CPU, cheap, fail fast)**
1. **Upload received** — raw media lands in object storage under `jobs/{job_id}/raw/`; DB row created, status `queued`.
2. **Input classification** — video vs photo set vs mixed, by MIME + ffprobe/EXIF probing.
3. **Media validation** — decodable, duration/count/resolution within limits, not corrupt, supported codecs (H.264/H.265/ProRes; HEIC/JPEG/PNG/RAW→converted).
4. **Video → frame extraction** — decode at adaptive rate into candidate frames (§6).
5. **Frame sampling** — reduce candidates to a working set with temporal + visual spacing.
6. **Sharpness scoring** — variance-of-Laplacian + Tenengrad per frame; per-batch relative thresholds.
7. **Blur rejection** — drop frames below sharpness percentile; detect motion blur via directional gradient anisotropy.
8. **Duplicate removal** — perceptual hash (pHash) + ORB-match overlap; drop near-identical frames.
9. **Exposure/lighting analysis** — histogram clipping stats, mean luminance drift across sequence, flicker detection.
10. **Resolution normalization** — downscale to pipeline working resolution (e.g., long edge 1600–2400px by tier), preserve originals for texturing.
11. **EXIF/metadata extraction** — focal length, sensor model, GPS, orientation, ARKit pose files if present → camera intrinsics priors for SfM.
12. **Object/background segmentation (optional, object mode)** — SAM2/rembg-class model produces per-frame masks.
13. **Mask generation** — binary masks stored per selected frame; used by SfM (ignore background features), dense reconstruction (bound the volume), and mesh cleanup.

**Phase B — Sparse reconstruction (GPU/CPU)**
14. **Feature detection** — SIFT (COLMAP GPU) on normalized frames.
15. **Feature matching** — sequential + vocab-tree loop closure for video; exhaustive for ≤150 photos, vocab-tree above.
16. **Structure-from-Motion** — incremental (COLMAP mapper) or global (GLOMAP) → camera poses.
17. **Camera pose estimation** — output of SfM; compute registration rate (registered/total frames).
18. **Sparse point cloud** — triangulated 3D points with track lengths and reprojection errors.
19. **Bundle adjustment** — global BA refines poses + intrinsics; record final mean reprojection error.

**Quality gate #1**: registration rate, sparse density, reprojection error → continue / warn / fail early (§11).

**Phase C — Dense reconstruction (GPU)**
20. **Multi-view stereo** — patch-match depth per registered view (COLMAP PatchMatch or OpenMVS Densify).
21. **Depth map generation + filtering** — geometric consistency check across ≥2–3 neighbor views.
22. **Dense fusion** — filtered depths fused into a dense point cloud with normals + per-point color/confidence.

**Phase D — Meshing (high-mem CPU or GPU)**
23. **Mesh reconstruction** — Screened Poisson (Delaunay fallback for thin structures) → high-poly mesh.
24. **Mesh cleanup** — remove non-manifold edges, degenerate faces, self-intersections.
25. **Background/artifact removal** — drop disconnected components below size threshold; mask-based and density-based background carving in object mode.
26. **Hole filling** — bounded hole fill (only holes below perimeter threshold), optional flat base-closing for objects.
27. **Surface smoothing** — light Taubin smoothing (feature-preserving; never plain Laplacian at high strength).
28. **Decimation** — quadric edge collapse to tiered targets (high: 1–3M tris, export: 300–500k, preview: 80–150k).
29. **Normal correction** — coherent winding, recompute vertex normals, flip via visibility test.

**Phase E — Texturing (GPU preferred)**
30. **Texture projection** — per-face best-view selection from *original-resolution* frames (MRF labeling à la Waechter et al. / OpenMVS TextureMesh).
31. **Seam leveling + color harmonization** — global + local (Poisson) blending across view seams.
32. **UV unwrap + atlas** — xatlas for decimated tiers; 4K/2K/1K atlas tiers.

**Phase F — Outputs (CPU)**
33. **GLB preview generation** — preview mesh + KTX2 textures + Meshopt/Draco compression.
34. **Gaussian splat generation (optional, parallel from Phase B output)** — gsplat/splatfacto training from the same poses; export .spz/.ply/.sog.
35. **Export conversion** — OBJ/MTL, STL (with watertightness gate), FBX, USDZ, PLY, high-quality GLB.
36. **ZIP packaging** — per-format archives + all-formats bundle.
37. **Quality scoring** — composite 0–100 + per-dimension report + user-facing warnings (§11).
38. **Final status update** — DB status `complete`/`complete_with_warnings`/`failed`, artifacts registered, webhooks/notifications fired.

---

## 3. Recommended Technical Path

### Comparison

| Path | Quality | Speed | License risk | Verdict |
|---|---|---|---|---|
| **COLMAP (+GLOMAP) + OpenMVS** | Best OSS mesh+texture quality; OpenMVS texturing is the closest OSS gets to Polycam-grade textures | Medium (GPU MVS) | COLMAP BSD-3 ✓; **OpenMVS AGPL-3** ⚠ (see below) | **Recommended core** |
| Meshroom / AliceVision | Good, very complete, nice node graph | Slowest of the group | MPL-2.0 ✓ | Fallback if you must avoid AGPL entirely; noticeably slower and weaker texturing than OpenMVS |
| OpenMVG + OpenMVS | OpenMVG SfM is solid but COLMAP is more robust on casual captures | Medium | MPL-2.0 + AGPL ⚠ | No advantage over COLMAP front-end; skip |
| Gaussian splatting (gsplat/nerfstudio) | Best *visual* fidelity for scenes/rooms; weak native geometry | Fast (5–20 min GPU) | Apache-2.0 ✓ (avoid Inria reference impl — non-commercial) | **Add in v1.x as parallel render mode**, and as geometry path via 2DGS/SuGaR later |
| Depth-estimation-assisted (Depth Anything v2/3, MoGe, monocular priors) | Helps textureless/low-feature regions; not a standalone path | Fast | Model-dependent (check weights licenses) | Add later as MVS prior/infill, not a pillar |
| AI image-to-3D generation (TRELLIS, Hunyuan3D, TripoSR class) | Impressive single-object assets but *not faithful to the real object* — hallucinated geometry/texture | Very fast | Weights licenses vary, several non-commercial ⚠ | Wrong category for a "scan" product. Optional later as a "creative mode" or failure-rescue, clearly labeled as AI-generated |
| Feedforward geometry (VGGT-class, MASt3R/DUSt3R) | Excellent pose/depth init, robust on sparse/hard captures | Very fast | **DUSt3R/MASt3R weights CC-BY-NC ⚠; verify VGGT weights license before commercial use** | Later: use as SfM rescue path when COLMAP registration fails, license permitting |
| Hybrid photogrammetry + AI cleanup | Photogrammetry truth + learned segmentation/hole-fill/texture inpaint | — | Per-model | This is the end-state; adopt incrementally |

### The AGPL question (OpenMVS)
OpenMVS is AGPL-3.0. Running it server-side as an *unmodified*, process-isolated CLI tool is a defensible position (AGPL §13 targets modified versions conveyed over a network, and users don't interact with OpenMVS itself), but many companies treat AGPL as radioactive. Your options, in order of pragmatism:

1. **MVP:** use OpenMVS unmodified as a subprocess, keep it strictly process-isolated (no linking), document the decision, and be prepared to comply (publish any patches you make) — lowest effort, best quality.
2. **De-risked:** replace OpenMVS piecewise: COLMAP PatchMatch (BSD) for depth, Open3D (MIT) Screened Poisson for meshing, and a custom MRF texturing step (the Waechter algorithm — mvs-texturing reference impl is BSD-3) — all permissive. This is ~2–4 weeks of extra work and gets ~90–95% of OpenMVS quality.
3. If revenue justifies it, contact the OpenMVS author about commercial licensing.

**Recommendation:** MVP on path 1 with path 2 as a planned v1.1 hardening task. Never touch the Inria 3DGS reference code (non-commercial); use gsplat (Apache-2.0).

### What to build first vs later
- **Now (MVP):** COLMAP 4.x (SIFT + sequential/vocab-tree matching + GLOMAP with incremental-mapper fallback) → OpenMVS (Densify → ReconstructMesh → RefineMesh → TextureMesh) → Open3D/trimesh cleanup → xatlas + gltfpack → GLB/OBJ/STL/PLY. This alone produces genuinely commercial object scans.
- **v1.x:** Gaussian splat parallel output (gsplat) reusing COLMAP poses; SAM2 object masks; quality scoring maturity; USDZ/FBX.
- **v2:** 2DGS/SuGaR-style splat→mesh for rooms; monocular depth priors for textureless regions; feedforward pose rescue; texture inpainting for unseen regions; guided mobile capture with ARKit poses (this is the single biggest real-world quality unlock — known intrinsics, known metric scale, guaranteed coverage).

---

## 4. Worker / Job Architecture (single local machine)

One box runs everything. Keep the *logical* separation of worker classes as **resource lanes** so the design lifts to cloud workers unchanged later.

### Resource lanes on the 7600X + 5070 Ti

| Lane | Budget | Runs | Concurrency |
|---|---|---|---|
| `cpu` | up to 12 threads, ~8GB | validation, extraction, scoring, selection, packaging | shard across cores; can run while GPU lane is busy on a *different* job |
| `cpu-heavy` | 12 threads, up to ~36GB RSS cap | Poisson meshing, cleanup, decimation, exports | one at a time (Poisson at depth 11 on a big fused cloud can pull 20–30GB) |
| `gpu` | the 5070 Ti, 16GB VRAM | SIFT, matching, Densify, RefineMesh, TextureMesh, splat training, masks | **strictly one GPU stage at a time**, enforced by a single-slot semaphore/lock |

6 cores is the real constraint, not the GPU: ffmpeg decode, GLOMAP's global solve, Poisson, and decimation are all CPU-bound. Don't oversubscribe — pin OpenMVS/COLMAP `--num_threads 12` and run nothing else heavy concurrently.

### Queue system
- No Redis needed at this scale: **SQLite (WAL mode) as the job/stage store** + a single Python orchestrator process that owns dispatch. Table `stages(job_id, stage_name, status, attempt, started_at, finished_at, lane, input_manifest, output_manifest, metrics json, error json)`. Same schema you'd use with Postgres+Redis later — the migration is a driver swap, not a redesign.
- A stage becomes eligible when all `depends_on` are `succeeded`; the dispatcher pops the highest-priority eligible stage *per lane* (GPU lane = 1 slot, cpu-heavy = 1 slot, cpu = 2–3 slots). With multiple queued jobs this naturally pipelines: job B's CPU preprocessing overlaps job A's GPU dense stage — that's your throughput multiplier on one machine.
- Each stage runs as a **subprocess** (not in the orchestrator process): crash isolation, clean kill on cancel, RSS/VRAM limits per process.

### Artifact storage between stages
- Plain local NVMe under a data root: `~/recon-data/jobs/{job_id}/...` using exactly the §12 layout. Each stage writes `manifest.json` (files, sizes, checksums, metrics); the next stage validates it before starting — this is what makes resume/retry safe, locally and later in the cloud.
- No sync step needed (everything is local), but keep the manifest discipline anyway; it's the contract that lets you move any stage to a remote worker later by adding sync-down/sync-up around it.
- Watch disk: a full-tier job peaks at ~5–15GB of intermediates (frames + depth maps + high-poly meshes). TTL-clean `frames/` and `dense/` after N days or keep a rolling cap (e.g., prune oldest intermediates past 200GB).

### Retry logic
- Per-stage `max_attempts` (default 2; 1 for deterministic-failure stages like SfM — a rerun on identical input fails identically).
- Classify errors: `TRANSIENT` (GPU OOM, timeout, process crash) → retry with a degrade ladder — halve MVS resolution level, reduce Poisson depth, cap gaussian count. There is no "bigger instance" locally, so **degradation replaces escalation**. `DETERMINISTIC` (too few features, no registration) → fail stage, surface user message.
- OOM on this box is mostly VRAM (16GB): the ladder in §14 keeps every stage under budget.

### Resume-from-checkpoint
- Stage outputs are durable on disk with validated manifests, so resume after a crash/reboot = "find deepest stage whose manifest is valid, re-dispatch its dependents." A power cut at minute 15 resumes at meshing, not from upload.
- Long single stages get internal checkpoints: splat training saves every 5k iterations; MVS depth maps are written per-view so an interrupted Densify resumes at the unfinished view set.

### Progress tracking
- Each stage owns a fixed share of the progress bar (§5 "progress contribution", sums to 100). Stage-internal progress (e.g., "depth map 42/180") interpolates within its share. Workers POST heartbeats `{job_id, stage, pct, message}` every 5–15s; missing 3 heartbeats → worker presumed dead → stage re-dispatched.
- Expose user-facing stage labels: "Analyzing video" / "Solving camera positions" / "Building geometry" / "Painting textures" / "Packaging files".

### Cancellation
- Cancellation flag on the job row. Workers check it at heartbeat; on cancel, kill subprocess tree, upload nothing, mark `cancelled`. The dispatcher never enqueues stages of a cancelled job. Already-stored artifacts are garbage-collected by TTL policy.

### Logs, timing, cost
- Per stage: stdout/stderr streamed to `jobs/{job_id}/logs/{stage}.log`. Record `duration_s`, `lane`, `gpu_seconds`, `peak_rss`, `peak_vram` into `stages.metrics`.
- "Cost" locally = **GPU-minutes and wall-clock** (your throughput currency: one 5070 Ti ≈ 3–5 full-tier objects/hour, §14). Track it identically to cloud cost so tier pricing is data-backed the day you scale out.

### Quality-based early exits
- Gate after frame selection (too few usable frames → fail, seconds of CPU spent), after SfM (registration <40% → fail before Densify, which is ~half the job's GPU time), after dense (density too low → downgrade to preview-only/splat-only instead of failing). Never discover a doomed job at texturing — on a single GPU a doomed job also delays every queued job behind it.

### Quality modes (tiers)
- `preview`: 1080p working res, ≤100 frames, `--resolution-level 2` MVS, no RefineMesh, 100k mesh, 2K texture — ~4–7 min on this box.
- `full`: 1600px working res, ≤200 frames, `--resolution-level 1` MVS, RefineMesh on, 4K texture — ~12–20 min.
- `splat add-on`: +8–15 min serialized after (or instead of) the mesh chain.

---

## 5. Exact Job Graph

Progress contributions sum to 100. "Cache result" = keyed by content hash of inputs, so re-runs (e.g., re-export with new settings) skip completed upstream work.

```
ValidateInput
 └─ ExtractVideoFrames (video only)
     └─ ScoreImages ── SelectBestFrames ── NormalizeImages ─┬─ GenerateMasks (optional)
                                                            └─ RunSfM ── RunBundleAdjustment ── GenerateSparseCloud
                                                                          ├────────────► GenerateGaussianSplat (parallel branch)
                                                                          └─ RunDenseReconstruction ── FuseDepthMaps ── GenerateMesh
                                                                                └─ CleanMesh ── RemoveArtifacts ── FillHoles ── DecimateMesh
                                                                                      └─ GenerateTextures ── GenerateTextureAtlas
                                                                                            ├─ GeneratePreviewGLB
                                                                                            └─ GenerateExports
                                                                                                  └─ PackageResults ── GenerateQualityReport ── MarkJobComplete
```

**ValidateInput**
- Purpose: reject bad uploads before spending anything.
- Input: `raw/` media, job params. Output: `metadata/validation.json` (type, codec, duration, count, resolutions, EXIF summary).
- Worker: CPU. Depends on: —. Parallel: n/a. Cache: yes.
- Retry: 2× (transient storage errors only).
- Failures: corrupt file, unsupported codec, 0-byte upload, video >10 min, >500 photos.
- User message: "We couldn't read your upload. Please re-export as MP4 (H.264) or JPEG/HEIC photos."
- Progress: 2.

**ExtractVideoFrames**
- Purpose: decode candidate frames.
- Input: `raw/video.*`. Output: `frames/` JPEGs + `metadata/frames_index.json` (timestamps).
- Worker: CPU (ffmpeg; NVDEC on GPU worker only for 4K/long videos).
- Depends: ValidateInput. Parallel: with nothing. Cache: yes.
- Retry: 2×. Failures: decode error mid-file, variable frame rate weirdness.
- User message: "We had trouble reading your video. Try re-recording or exporting at standard settings."
- Progress: 4.

**ScoreImages**
- Purpose: per-frame sharpness, exposure, duplicate-hash metrics.
- Input: `frames/` (or `raw/` photos). Output: `metadata/frame_scores.json`.
- Worker: CPU (OpenCV, parallel across frames). Depends: ExtractVideoFrames | ValidateInput. Parallel: internally sharded. Cache: yes.
- Retry: 2×. Failures: none common (pure compute).
- User message: — (internal).
- Progress: 3.

**SelectBestFrames**
- Purpose: choose the working set (sharp, well-spaced, non-duplicate); **first quality gate**.
- Input: frame scores + frames. Output: `selected_frames/` (symlink list / copy) + `metadata/selection_report.json`.
- Worker: CPU. Depends: ScoreImages. Parallel: no. Cache: yes.
- Retry: 1× (deterministic). Failures: <20 usable frames; >70% blur-rejected; coverage heuristic fails.
- User message: "Not enough sharp, distinct frames. Move slower, keep the object centered, and film 20–60 seconds circling it."
- Progress: 3.

**NormalizeImages**
- Purpose: working-resolution copies, EXIF orientation fix, HEIC→JPEG, intrinsics priors file.
- Input: `selected_frames/`. Output: `selected_frames/normalized/` + `metadata/cameras_prior.json`.
- Worker: CPU. Depends: SelectBestFrames. Parallel: sharded. Cache: yes.
- Retry: 2×. Failures: rare decode edge cases.
- Progress: 2.

**GenerateMasks** *(optional, object mode)*
- Purpose: per-frame object masks for background suppression.
- Input: normalized frames. Output: `masks/*.png` + confidence stats.
- Worker: GPU (SAM2-class or rembg for MVP). Depends: NormalizeImages. Parallel: with RunSfM (SfM can start unmasked; masks consumed by dense + cleanup) — or before SfM in strict object mode. Cache: yes.
- Retry: 2×. Failures: model can't find a subject (mask covers <2% or >95% of frame).
- User message (warn only): "We couldn't clearly separate the object from the background; results may include background geometry."
- Progress: 4.

**RunSfM**
- Purpose: features + matching + camera poses.
- Input: normalized frames (+ optional masks, + intrinsics priors). Output: `sfm/database.db`, `sfm/sparse/0/` (COLMAP model), registration stats.
- Worker: GPU (SIFT-GPU; matching GPU; GLOMAP global solve CPU-heavy). Depends: NormalizeImages. Parallel: with GenerateMasks. Cache: yes (keyed on frame set hash + settings).
- Retry: 1× deterministic; on failure retry once with fallback strategy (incremental mapper instead of GLOMAP, relaxed matching, upright SIFT off).
- Failures: <40% frames registered, multiple disconnected models, degenerate geometry (all-planar, pure rotation).
- User message: "We couldn't figure out the camera path. Make sure you *move around* the subject (don't just pan), with plenty of overlap between shots."
- Progress: 15.

**RunBundleAdjustment**
- Purpose: global refinement of poses + intrinsics; final error metrics.
- Input: `sfm/sparse/0/`. Output: refined model + `metadata/ba_report.json` (mean/median reprojection error, per-camera stats).
- Worker: CPU-heavy. Depends: RunSfM. Parallel: no. Cache: yes.
- Retry: 1×. Failures: divergence (rare if SfM sane), error >2.5px.
- User message (warn): "Camera alignment is imprecise; the model may look soft in places."
- Progress: 4.

**GenerateSparseCloud**
- Purpose: export sparse PLY + compute density/coverage metrics; **second quality gate**.
- Input: refined model. Output: `sparse/sparse.ply`, `metadata/sparse_stats.json` (point count, mean track length, spatial coverage histogram).
- Worker: CPU. Depends: RunBundleAdjustment. Cache: yes.
- Retry: 2×. Failures: <1,000 sparse points (object) / <5,000 (room).
- User message: "The subject didn't have enough visual detail to reconstruct. Matte, textured objects work best; avoid glass, mirrors, and plain surfaces."
- Progress: 2.

**RunDenseReconstruction**
- Purpose: per-view depth maps (PatchMatch MVS).
- Input: refined model + normalized frames (+ masks). Output: `dense/depth_maps/` + `dense/normal_maps/`.
- Worker: GPU (the most expensive stage). Depends: GenerateSparseCloud. Parallel: internally per-view; checkpointable per view. Cache: yes.
- Retry: 2× (OOM → halve resolution or fewer neighbor views).
- Failures: GPU OOM, <50% views produce valid depth.
- User message: "We couldn't build detailed geometry from these images." (usually preceded by coverage warnings).
- Progress: 18.

**FuseDepthMaps**
- Purpose: geometric-consistency filtering + fusion → dense cloud.
- Input: depth maps + poses. Output: `dense/fused.ply` (points + normals + colors), density stats.
- Worker: GPU or high-mem CPU. Depends: RunDenseReconstruction. Cache: yes.
- Retry: 2× (OOM → highmem CPU fallback).
- Failures: fused cloud too sparse (<100k object / <500k room), OOM on large scenes.
- User message: same category as dense failure; or downgrade → "We've published a preview-quality model" (splat-only/preview-only path).
- Progress: 6.

**GenerateMesh**
- Purpose: surface from dense cloud (Screened Poisson depth 9–11; Delaunay graph-cut fallback for thin structures).
- Input: `dense/fused.ply` (+ masks-derived bounding volume). Output: `mesh/raw_highpoly.ply` (1–10M tris).
- Worker: high-mem CPU (Poisson) / GPU (OpenMVS ReconstructMesh). Depends: FuseDepthMaps. Cache: yes.
- Retry: 2× (reduce Poisson depth on OOM).
- Failures: OOM, Poisson blob explosion from noisy normals, empty output.
- User message: "Geometry reconstruction failed for this capture."
- Progress: 8.

**CleanMesh**
- Purpose: topological repair — non-manifold edges, duplicate/degenerate faces, self-intersections, normals winding.
- Input: raw mesh. Output: `mesh/clean_highpoly.ply` + repair stats.
- Worker: CPU-heavy. Depends: GenerateMesh. Cache: yes. Retry: 2×.
- Failures: rare; pathological topology.
- Progress: 3.

**RemoveArtifacts**
- Purpose: delete floaters + background shell (component analysis; mask-visibility carving; density-based trimming of low-support Poisson regions).
- Input: clean mesh + masks + camera poses. Output: `mesh/object_highpoly.ply`.
- Worker: CPU-heavy. Depends: CleanMesh. Cache: yes. Retry: 1×.
- Failures: over-aggressive removal deletes subject (guard: largest component must retain ≥60% of area).
- Progress: 3.

**FillHoles**
- Purpose: close small holes (perimeter < threshold); optional flat base cap for objects; leave big honest gaps.
- Input: artifact-free mesh. Output: `mesh/filled_highpoly.ply` + hole report (count, sizes, filled vs left).
- Worker: CPU. Depends: RemoveArtifacts. Cache: yes. Retry: 1×.
- Progress: 2.

**DecimateMesh**
- Purpose: quadric decimation to export (300–500k) and preview (80–150k) tiers, feature+boundary preserving.
- Input: filled high-poly. Output: `mesh/export.ply`, `mesh/preview.ply` + Hausdorff-error stats.
- Worker: CPU-heavy. Depends: FillHoles. Parallel: tiers in parallel. Cache: yes. Retry: 2×.
- Progress: 3.

**GenerateTextures**
- Purpose: per-face view selection + projection from original-resolution frames, seam leveling.
- Input: export-tier mesh + original frames + poses. Output: `textures/projected/` (per-view label map, raw texture data).
- Worker: GPU. Depends: DecimateMesh. Cache: yes. Retry: 2×.
- Failures: too few valid views per region (texture holes), OOM at 4K.
- User message (warn): "Some areas had no clear photo coverage and may look blurry."
- Progress: 10.

**GenerateTextureAtlas**
- Purpose: UV unwrap (xatlas) + bake to atlas tiers (4K export / 2K preview / 1K thumb) + color harmonization.
- Input: textured mesh data. Output: `textures/atlas_4k.png`, `atlas_2k.png`, `atlas_1k.png` + UV-mapped mesh `mesh/textured.obj/.ply`.
- Worker: CPU-heavy (unwrap) + GPU (bake). Depends: GenerateTextures. Cache: yes. Retry: 2×.
- Progress: 4.

**GeneratePreviewGLB**
- Purpose: web-optimized GLB (preview mesh + KTX2 2K + Meshopt) + poster thumbnail render.
- Input: preview mesh + 2K atlas. Output: `preview/model.glb`, `preview/thumbnail.png`, `preview/poster.webp`.
- Worker: CPU. Depends: GenerateTextureAtlas. Parallel: with GenerateExports. Cache: yes. Retry: 2×.
- Failures: gltfpack/validator errors.
- User message: "Preview generation failed — downloads are still available."
- Progress: 3.

**GenerateGaussianSplat** *(optional)*
- Purpose: train 3DGS from same frames+poses; export splat.
- Input: `sfm/sparse/0/` + normalized frames. Output: `splats/model.spz`, `splats/model.ply`, `splats/preview.sog` + training metrics (PSNR).
- Worker: GPU. Depends: RunBundleAdjustment (NOT the mesh chain). Parallel: logically parallel with Phase C–E, but **on the single 5070 Ti it serializes after the mesh chain** (mesh output first — it's the primary deliverable); the graph stays as-is so cloud deployment parallelizes it for free. Cache: yes.
- Retry: 2× (resume from iteration checkpoint).
- Failures: divergence (bad poses), OOM (cap gaussian count), low PSNR (<20 → discard, mesh-only).
- User message: — (splat silently omitted, or "Interactive view unavailable for this capture").
- Progress: 0 (parallel branch; don't let it hold the main bar — gate MarkJobComplete on it only if splat-only mode).

**GenerateExports**
- Purpose: OBJ+MTL+PNG, STL (gated), FBX, USDZ, PLY, hi-q GLB.
- Input: export mesh + 4K atlas + dense cloud. Output: `exports/*` per format.
- Worker: CPU-heavy (Blender headless / assimp / usd tools). Depends: GenerateTextureAtlas. Parallel: per-format fan-out. Cache: yes. Retry: 2× per format; single-format failure ≠ job failure.
- Failures: STL watertightness gate, USDZ toolchain quirks, FBX texture path issues.
- User message: per-format badge, e.g. "STL unavailable: this scan isn't watertight enough for printing."
- Progress: 3.

**PackageResults**
- Purpose: ZIP per format + bundle; checksums; register artifact rows.
- Input: `exports/`, `preview/`, `splats/`. Output: `exports/zips/*.zip` + manifest.
- Worker: CPU. Depends: GenerateExports, GeneratePreviewGLB. Cache: yes. Retry: 3× (storage flakiness).
- Progress: 1.

**GenerateQualityReport**
- Purpose: composite score, per-dimension metrics, user warnings, internal debug block (§11).
- Input: every stage's `metrics`. Output: `reports/quality.json`, `reports/quality_user.json`.
- Worker: CPU. Depends: PackageResults (+ GenerateGaussianSplat if enabled). Retry: 2×.
- Progress: 1.

**MarkJobComplete**
- Purpose: flip DB status, fire webhook/notification, schedule intermediate-artifact TTL cleanup.
- Input: quality report + manifests. Output: final job row.
- Worker: CPU. Depends: GenerateQualityReport. Retry: 3× idempotent.
- Progress: 0 (bar hits 100 at report).

---

## 6. Video Input Pipeline (video → near-photo-set quality)

**Best video length:** 20–90s for an object orbit. Under 15s almost never has coverage; over 3 min adds redundancy and cost — hard-cap ingest at 5 min, warn at 2.

**Target frame counts:** extract 200–500 candidates → select 80–150. More than ~200 frames into SfM yields diminishing returns for a single object and superlinear matching cost — on the 6-core box, cap at 200.

**Extraction strategy (two-pass, adaptive):**
1. *Pass 1 — uniform decode* at 3–5 fps (`ffmpeg -vf fps=4`) with per-frame cheap metrics: Laplacian variance (sharpness), global luminance, pHash, and inter-frame optical-flow magnitude (Farneback on 480p proxies).
2. *Pass 2 — targeted re-decode*: within each temporal window, re-extract the sharpest frame at full resolution (±0.25s around the pass-1 winner, pick max sharpness of ~5 candidates). This "local best frame" trick alone dramatically improves video results because video frames are systematically softer than photos.
- Prefer extracting around low-motion moments (flow minima) — these are the frames without motion blur.

**Blur scoring:** variance of Laplacian on the green channel at working resolution, plus Tenengrad. Use *relative* thresholds (drop bottom 30–40 percentile within the batch) with an absolute floor (LapVar < ~25 on 1080p is unusable regardless).

**Motion-blur detection (distinct from defocus):** FFT/gradient anisotropy — motion blur kills gradients along one direction. Compute the ratio of max/min directional gradient energy over 8 orientations; ratio > ~3 with low overall sharpness ⇒ motion blur ⇒ the user moved too fast at that moment.

**Duplicate removal:** pHash Hamming distance < 6 ⇒ near-duplicate; also require minimum camera baseline: median optical-flow displacement between consecutive *selected* frames should be 15–60px (at 1080p). <15px ⇒ redundant (drop); >120px ⇒ gap risk (keep both + flag coverage risk).

**Camera-motion analysis:** cumulative flow direction tells you the capture pattern. A healthy walkaround shows steady lateral flow with the subject roughly centered. Detect and flag: pure rotation in place (flow radial pattern, near-zero parallax — fatal for SfM: "walk *around* the subject, don't pan"), speed spikes (flow > threshold for >1s: "you moved too fast around 0:23"), stationary segments >3s (pure redundancy, sample thinly).

**Coverage estimation (pre-SfM heuristic):** track total accumulated lateral flow as a proxy for orbit angle; a full orbit at typical framing accumulates a predictable flow budget. Post-SfM, compute actual azimuthal coverage from camera poses: bin camera azimuths (object centroid frame) into 24×15° bins; report % occupied and largest contiguous gap. Gap > 60° ⇒ warn "one side of the object wasn't captured"; > 120° occupied-total < 50% ⇒ likely half-model.

**Lighting checks:** luminance drift > 1.5 stops across the sequence ⇒ auto-exposure swings (warn, harmonize in texturing); >5% clipped highlights on the subject region ⇒ blown textures; flicker (frame-to-frame luminance oscillation at mains frequency) ⇒ note for texture blending.

**Early rejection (before any GPU spend):** duration <10s; >70% frames below blur floor; pure-rotation motion signature; <20 surviving frames after selection. Message pattern: state the problem in capture terms + one concrete fix + a "how to scan" link.

**Making video ≈ photo set:** the quality gap is (a) motion blur, (b) rolling shutter, (c) compression, (d) auto-exposure. Mitigations: local-best-frame reselection (above), prefer HEVC high-bitrate/4K input and texture from originals, request 60fps capture in guided mode (more sharp candidates), harmonize exposure at texture time, and (later) rolling-shutter-aware BA (COLMAP supports approximations) or simply bias selection to low-flow frames.

---

## 7. Photo Input Pipeline

**Counts:** minimum viable 20 with good coverage, recommended 60–120. Hard floor 12 — below that, fail at intake with guidance. Cap 200 (thin uniformly above that).

**Coverage model (object):** three rings around the object — low (~20° below horizontal… i.e., slightly upward-looking), mid (~15–30° above), high (~45–60° above), each ring 24–36 shots (every 10–15°), plus 3–5 top-down shots and optional detail close-ups. 60–70% overlap between adjacent shots. This is the pattern to teach in guided capture; in freeform uploads, *estimate* how close the user got via pose azimuth/elevation binning post-SfM.

**Texture/feature requirements:** subjects need matte, textured, opaque surfaces. Pre-SfM proxy: mean ORB/FAST keypoint count per frame on the subject region. <300 keypoints/frame at 1600px ⇒ textureless warning; <100 ⇒ likely failure.

**Repetitive-image detection:** same pHash + baseline logic as video; also detect the classic failure of 40 photos from nearly the same spot: if pose cluster analysis (post-SfM) shows >50% of cameras within a small spatial cluster, warn "your photos were taken from very similar positions."

**Missing-angle detection:** azimuth/elevation binning of registered poses (as §6). Also detect no-low-ring (bottom will be a hole — fine, but tell the user) and no-top (open top on containers etc.).

**Blur/lighting problems:** same scoring as video but with absolute thresholds tuned for photos (photos should be sharp; a blurry *photo* set is a worse sign than a blurry video). Mixed lighting across shots (some flash, some not; WB shifts) → detect via per-image WB estimate variance → warn + rely on texture harmonization.

**Hard-material detection (reflective/transparent/thin/shiny/textureless):**
- *Proxy signals pre-SfM:* specular highlight detection (small saturated blobs that move between frames), low keypoint counts, high keypoint-match failure rate between obviously-adjacent frames.
- *Definitive signals post-SfM:* low registration rate with high per-image feature counts (features exist but don't match consistently ⇒ view-dependent appearance ⇒ shiny/reflective); sparse points concentrated on background while subject region is empty (transparent/reflective subject); extremely low sparse density on subject (textureless).
- Thin structures (chair legs, plants): survive SfM but die in MVS/Poisson — detect via dense-cloud thinness analysis; warn "thin parts may be missing"; splat output handles these far better (upsell splat mode).
- Response: these are *warn-and-attempt* at intake, *fail-with-specific-message* post-SfM. "This object is highly reflective — try dulling spray, diffuse lighting, or our splat mode."

**Continue/fail decision:** fail early if <12 photos, >60% blur-rejected, or aggregate keypoint counts near zero. Everything else: attempt SfM (cheap relative to dense) and gate hard *after* SfM where the evidence is definitive.

---

## 8. Mesh Generation and Cleanup

**Sparse → dense:** sparse SfM points (thousands) seed PatchMatch MVS: for each view, per-pixel depth+normal hypotheses are iteratively propagated/refined by photometric cost against neighbor views (typically 4–8 neighbors chosen by view-angle/baseline heuristics). Depths passing geometric consistency (reprojected depth agreement across ≥2–3 views, <1% relative error) are kept — this filter is what keeps garbage out of the fusion.

**Dense → mesh:**
- **Screened Poisson (the default and only path in object-only mode):** solves an implicit indicator function from oriented points; octree depth 9 (preview) / 10–11 (full — depth 11 on a multi-million-point cloud can pull 20–30GB RAM; fine within the 48GB/36GB-cap budget, auto-drop to 10 above ~15M points). Pros: smooth, watertight-by-construction, robust to noise. Cons: hallucinates surface in unobserved regions (the "Poisson balloon") — must be trimmed by the density/confidence mask (`SurfaceTrimmer` at density percentile ~7) or it wraps the object in blob.
- **Delaunay + graph-cut (OpenMVS `ReconstructMesh`)** — keep as a fallback for thin-structure-heavy objects (plants, wire frames) where Poisson eats detail: tetrahedralize + inside/outside labeling via camera visibility rays. Noisier and not watertight, but doesn't invent unseen surface.
- OpenMVS `RefineMesh` (variational photometric refinement against the images) afterwards is a genuine quality step-change for the `full` tier — recovers fine detail decimation-level detail that fusion smoothed away. GPU, expensive, skip in preview tier.

**Floater removal:** connected-component analysis; keep the largest component plus any component >2–5% of its area within the subject bounding volume; drop the rest. For rooms keep components above absolute area threshold instead (furniture is legitimately disconnected from walls at mesh level sometimes).

**Background identification (object mode):** three cooperating signals — (1) **masks**: a face is background if it projects outside the object mask in the majority of views that see it; (2) **support geometry**: detect the dominant plane under the object (RANSAC) = turntable/floor, cut everything below it + the plane itself; (3) **distance**: components whose centroid lies far outside the mask-derived bounding volume. Mask-based carving is the most reliable — this is why GenerateMasks pays for itself even though SfM doesn't strictly need it.

**Hole filling without lying:** fill only holes with perimeter < ~5% of mesh bounding-sphere circumference (Open3D/MeshLab close-holes with max-hole-size parameter). Large holes = honest missing data; filling them creates ugly webbing. Exception: optional "close base" for objects (planar cap at the support plane) — makes STL possible and looks intentional.

**Smoothing without melting:** Taubin λ/μ smoothing (volume-preserving) 5–10 iterations, or bilateral normal smoothing. Never strong pure-Laplacian (shrinks + melts edges). If `RefineMesh` runs, smooth *before* refine, not after (refine re-sharpens from photos).

**High/low poly tiers:** keep the post-cleanup high-poly (1–10M) as archival; quadric-decimate (with UV-boundary and sharp-edge preservation weights) to export (~300–500k) and preview (~80–150k). Always texture the *export* tier and reuse the atlas for preview via matched UVs — i.e., decimate preview *from* the UV'd export mesh so UVs survive — rather than re-unwrapping (prevents texture mismatch between what the user previews and downloads).

**Web preview mesh:** 80–150k tris, single material, single 2K atlas, meshopt-compressed. Validate against a triangle *and* draw-call budget; merge geometry to 1 primitive.

**Detailed downloadable mesh:** export tier + 4K atlas; optionally offer raw high-poly PLY for pro users (no texture, vertex color from fusion).

**STL validity for printing:** run gates in order — single shell after floater removal (or explicitly union'd), watertight (zero boundary edges after hole fill + base cap), manifold (every edge shared by exactly 2 faces), no self-intersections, minimum wall/feature thickness sane at target size. Use trimesh `is_watertight` + `is_winding_consistent` + intersection check. If gates fail, attempt one automatic repair round (fill, cap base, remove intersecting slivers); if still failing, ship no STL + badge the reason. Do NOT silently ship a broken STL — slicers are unforgiving and this generates support tickets.

**Watertight-when-possible strategy:** Poisson output *is* watertight before trimming — so for print-mode, trim less aggressively and cap the base instead; alternatively voxel-remesh (e.g., trimesh/OpenVDB levelset at ~0.2% bbox resolution) the cleaned mesh to force watertightness at slight detail cost. Offer "print-optimized STL" as a distinct export that accepts this trade.

**Preserve texture while cutting geometry:** perceived detail lives in the 4K atlas + normal map, not the wireframe. Bake a tangent-space normal map from high-poly → export-tier mesh during atlas generation; a 300k mesh with 4K color + normal maps is visually indistinguishable from 3M tris in most viewers and is the core trick behind commercial-feeling downloads at small file sizes.

---

## 9. Texture Generation

**Projection model (Waechter-style MRF, what OpenMVS TextureMesh / mvs-texturing implement):** each mesh face gets *one* source view, chosen by minimizing a global energy: data term = view quality for that face (projected area — favors orthogonal + close views, sharpness of the frame, no occlusion via depth test) + smoothness term = penalty when adjacent faces pick different views (minimizes seam count). Solved as MRF labeling (graph cut / loop belief propagation). This "best single view per region + seam minimization" approach beats naive per-pixel blending, which averages misregistrations into mush — it's the main reason OpenMVS textures look crisp.

**Per-face image selection details:** exclude views where the face is occluded (render-depth test), grazing angle >75°, frame sharpness below floor, or the face falls in a blown-highlight/deep-shadow region of that frame. **Texture from original-resolution uploads, not the normalized SfM copies** — poses transfer, resolution doesn't have to.

**Blending/seams:** after labeling, two-stage seam correction: *global* color adjustment (per-view affine color transforms solved jointly so adjacent patches agree at seams — this also absorbs auto-exposure drift) then *local* Poisson blending in a strip along each seam. Result: seams invisible except under extreme scrutiny.

**Exposure/color harmonization:** solve per-image gain+bias (per channel) from sparse-point color observations shared across images *before* projection; the seam-leveling then only handles residuals. This is what fixes video auto-exposure drift.

**Blurry-source handling:** the data term already penalizes soft frames; additionally, if a region's *only* views are soft, mark it in the quality report ("some regions textured from blurry frames") rather than sharpening artificially.

**UV/atlas:** xatlas on the export mesh; pack with 2–4px gutters at 4K (bleed/dilate colors into gutters to prevent mip-seam artifacts). Bake tiers: **4K PNG** (export), **2K** (web), **1K** (thumb). Bake normal map (high-poly→export) and optional AO into the same UV set.

**Web compression:** KTX2/BasisU (UASTC for normal maps, ETC1S for color where acceptable) inside the GLB — 2K color drops from ~8MB PNG to ~1–2MB with GPU-native upload. JPEG quality 90 fallback for OBJ/FBX packages (PNG for normal maps always).

**Resolution tiers by quality mode:** preview tier bakes 2K only; full bakes 4K+2K+1K; pro (later) 8K or multi-atlas (2×4K) for large rooms.

**Keeping it Polycam-esque:** the checklist that matters — MRF single-view labeling (no ghosting), global+local seam leveling (no patchwork), original-res sources (no softness), exposure harmonization (no brightness quilting), gutter dilation (no black seam sparkles), normal map baking (perceived detail). Nail these six and textures will read as commercial-grade.

---

## 10. Gaussian Splatting Option

**When splats beat mesh (object mode):** shiny/reflective/transparent objects (view-dependent appearance is *modeled*, not averaged — this is your rescue path for E305/E306 failures), thin/fuzzy structures (plants, plush, hair, wire frames), and "spin it around" share links. **When mesh beats splats:** anything downstream — 3D printing, game engines, ecommerce viewers, AR quick-look, measurement, CAD. Splats are a *rendering* format; mesh is an *asset* format. A commercial product needs mesh as the primary deliverable and splats as the premium visualization.

**Generation from the same inputs:** splat training consumes exactly what SfM already produced — camera poses + sparse points + undistorted frames. So `GenerateGaussianSplat` branches off `RunBundleAdjustment` at zero extra preprocessing cost; on the single 5070 Ti it runs after the mesh chain (or instead of it, in rescue mode). Stack: **gsplat (Apache-2.0)** directly or via nerfstudio `splatfacto`; 15–30k iterations ≈ 8–15 min on the 5070 Ti; enable MCMC/absgrad densification for floater control; cap gaussian count (~1–1.5M for objects) to stay comfortably inside 16GB VRAM.

**Fast preview trick:** a 7k-iteration checkpoint is viewable in ~90s of training — you can show the user *something interactive* minutes before the mesh finishes. This, more than anything, creates the modern-capture-app feel.

**Export formats:** `.ply` (3DGS convention, universal), **`.spz`** (Niantic, open-sourced ~90% smaller, becoming the interchange default), `.sog`/`.ksplat` (web-optimized). Web viewer: PlayCanvas SuperSplat-style renderer or gsplat.js/Spark (MIT-licensed options exist — verify the specific viewer's license before embedding).

**Splat → mesh:** possible via 2DGS (train with 2D disk primitives + TSDF-fuse rendered depth), SuGaR (surface-aligned regularization + Poisson), or GOF; quality for objects still generally trails photogrammetry MVS, but for *rooms* 2DGS-class meshing is competitive and much more complete than MVS on textureless walls. Roadmap: keep MVS as object geometry path; adopt 2DGS-style mesh extraction for room mode in v2 (evaluate then — this area moves fast).

**MVP or later?** Later — v1.x, first fast-follow after mesh pipeline is stable. Rationale: it's additive (parallel branch), Apache-licensed, cheap to bolt on once SfM exists, and it's the feature that makes room scans feel Polycam-like. Don't block MVP on it. When it ships, add a "splat-only rescue" mode: when dense/mesh fails but poses were good, deliver the splat + a "mesh unavailable" note instead of a hard failure.

---

## 11. Quality Scoring and Capture Feedback

### Metrics collected (with gate thresholds)

| Metric | Fail early | Warn + continue | Downgrade |
|---|---|---|---|
| Usable frame count | <20 | 20–40 | — |
| Median frame sharpness (LapVar, 1080p-normalized) | <25 | 25–60 | — |
| Angle coverage (azimuth bins occupied, object) | <35% | 35–60%, or gap >90° | — |
| Feature richness (median keypoints/frame) | <100 | 100–400 | — |
| Registration rate (SfM) | <40% | 40–70% | — |
| BA mean reprojection error | >4px | 1.5–4px | — |
| Sparse density (points) | <1k | <10k | — |
| Dense cloud (points) | — | — | <100k → splat-only or preview-only |
| Mesh completeness (dense pts within 2×mean spacing of mesh) | — | <85% | <60% → preview-only |
| Hole count / open-boundary length | — | boundary >10% of surface-equivalent | — |
| Texture sharpness (mean gradient energy of atlas vs source) | — | atlas notably softer than sources | — |
| Texture coverage (% faces with valid view) | — | <95% | <80% → warn heavily |
| Export success | — | any single format fails → badge | GLB fail = job fail |
| Preview performance (tri count, GLB size, load estimate) | — | >25MB or >200k tris → recompress | — |
| Scale confidence | — | low → hide measurement UI | — |

Two gate points do the heavy lifting: **Gate 1 after SelectBestFrames** (frame count, sharpness, motion signature — costs fractions of a cent to reach) and **Gate 2 after SfM/sparse** (registration, reprojection, density — the definitive capture-quality verdict, reached before ~80% of compute is spent).

### Composite score
`Q = 100 × Π(dimension subscores)` clamped per dimension to [0.5, 1.0] so one weak dimension dents rather than zeroes the score; dimensions: capture (frames+sharpness+coverage), alignment (registration+BA error), geometry (density+completeness+holes), texture (coverage+sharpness). Display as a small badge (Excellent ≥85 / Good ≥70 / Fair ≥50 / Poor <50) with expandable per-dimension detail.

### User-facing messages — principles and examples
Always: (1) capture-language, not pipeline-language; (2) one specific cause; (3) one concrete fix; (4) escalate to the capture guide.
- Coverage gap: "One side of your object wasn't captured — the model has a hole there. Walk fully around the subject next time."
- Fast motion: "Parts of your video (around 0:23) were too blurry from fast movement. Move about half as fast."
- Reflective: "Shiny surfaces confuse 3D reconstruction. Try diffuse lighting or a matte spray — or view this capture in Splat mode."
- Downgrade: "This capture didn't have enough detail for a full 3D model, so we've generated a preview-quality version. Here's how to improve it: …"

### Debug logging (internal)
Per job: all stage metrics + timings + costs; SfM match graph stats (matches per pair distribution, connected components); per-view depth completeness; mesh repair counts; texture label-map entropy (high entropy = fragmented view selection = ghosting risk); final artifact sizes. Persist `reports/quality.json` forever even when artifacts are TTL'd — it's your dataset for tuning gates and (later) training capture-quality predictors.

---

## 12. Artifact Storage Layout

```
jobs/{job_id}/
  raw/                # untouched uploads: video.mp4 / IMG_*.heic; upload_manifest.json (names, sizes, checksums)
  frames/             # all extracted candidates: f_000001.jpg …; frames_index.json (timestamp, extraction pass)
  selected_frames/    # the SfM working set: originals/ (full-res picks) + normalized/ (working-res); selection_report.json
  masks/              # m_000001.png binary per selected frame; mask_stats.json (area %, confidence)
  metadata/           # validation.json, frame_scores.json, cameras_prior.json (intrinsics priors from EXIF),
                      # ba_report.json, sparse_stats.json, coverage.json, per-stage manifest.json copies
  sfm/                # database.db (COLMAP features+matches), sparse/0/{cameras,images,points3D}.bin, undistorted/ if produced
  sparse/             # sparse.ply (export for debugging/PLY deliverable input)
  dense/              # depth_maps/*.bin|pfm, normal_maps/, fused.ply (points+normals+colors), fusion_stats.json
  mesh/               # raw_highpoly.ply → clean_highpoly.ply → object_highpoly.ply → filled_highpoly.ply
                      # export.ply (decimated, UV'd), preview.ply, textured.obj, repair_report.json
  textures/           # atlas_4k.png, atlas_2k.png, atlas_1k.png, normal_4k.png, ao_4k.png, label_map.bin, uv_layout.png (debug)
  splats/             # checkpoints/ckpt_*.pt, model.ply, model.spz, preview.sog, training_metrics.json
  preview/            # model.glb (meshopt+KTX2), thumbnail.png (512²), poster.webp, viewer_config.json (camera framing)
  exports/            # model_hq.glb, model.obj+model.mtl+textures/, model.stl, model.fbx, model.usdz, pointcloud.ply,
                      # zips/{obj_package.zip, all_formats.zip, …}, export_manifest.json (per-format status+reason)
  reports/            # quality.json (full internal), quality_user.json (rendered warnings/score), cost.json, timing.json
  logs/               # {stage}.attempt{n}.log per stage run + orchestrator event log
```

Lifecycle: `raw/`, `preview/`, `exports/`, `reports/` retained per plan policy; `frames/`, `dense/`, `sfm/` TTL 7–30 days (kept short-term to allow cheap re-export/re-texture without full recompute); `mesh/*highpoly*` 30 days (re-decimation source). All stage caching keys derive from checksums in these manifests.

---

## 13. Export Format Strategy

| Format | Content | Gate | Size target | Notes |
|---|---|---|---|---|
| **GLB (preview)** | 80–150k tris, 2K KTX2, meshopt | always (job fails without it) | **<10MB, hard cap 25MB** | default web viewer asset; Draco OR meshopt via gltfpack (meshopt preferred: faster decode, better with KTX2) |
| **GLB (HQ)** | 300–500k tris, 4K textures + normal map | always | <60MB | download default |
| **OBJ+MTL+PNG (zip)** | export mesh, 4K PNG | always | <150MB | maximum-compatibility legacy path; relative texture paths, test in Blender+Maya |
| **STL** | watertight print mesh (voxel-remeshed variant if needed) | watertight+manifold gates (§8) | <100MB, offer decimated 1M-tri version | binary STL; no textures by format; include a README noting units are approximate unless scale confidence high |
| **PLY** | dense point cloud w/ color+normals; optionally high-poly mesh PLY | always (cloud exists even when mesh fails) | subsample to ≤10M pts | good "we still gave you something" artifact |
| **FBX** | export mesh + embedded or side-car textures | practical: yes, via Blender headless (`bpy` export) — avoid Autodesk SDK licensing by using Blender | <100MB | test in Unity/Unreal import |
| **USDZ** | preview-tier mesh + 2K JPEG/PNG | practical: yes — Apple `usdzconvert`/OpenUSD toolchain from the GLB | <25MB (AR Quick Look budget) | unlocks iOS AR viewing; strict: single material preferred |
| **Splat .spz/.ply/.sog** | when splat branch ran | PSNR ≥ 20 | .spz typically 5–30MB | label clearly as "interactive view format" |

**Pre-generate vs on-demand:** pre-generate preview GLB + HQ GLB + OBJ zip + PLY (the >90% downloads) during the job; generate STL/FBX/USDZ **on first request** from the cached `mesh/export.ply` + atlas (seconds of CPU, saves storage and skips the gates for users who never print). Cache on-demand results back to `exports/`.

---

## 14. Performance on the Local Worker (5070 Ti / 7600X / 48GB)

### Expected per-stage wall clock — object scan, ~120 frames

| Stage | Lane | `preview` (1080p, res-level 2) | `full` (1600px, res-level 1, RefineMesh) |
|---|---|---|---|
| Validate + extract + score + select | CPU | 30–90s (video) / 10–30s (photos) | same |
| Masks (SAM2-class, 120 frames) | GPU | 20–60s | 20–60s |
| SIFT + sequential matching | GPU | 30–60s | 45–90s |
| GLOMAP/mapper + BA | CPU | 30–90s | 1–2 min |
| DensifyPointCloud (**dominant stage**) | GPU | 1.5–3 min | 3–6 min |
| Poisson mesh (depth 9 / 10–11) | CPU | 20–60s | 1–3 min |
| Cleanup + decimate | CPU | 30–60s | 1–2 min |
| RefineMesh | GPU | — (skipped) | 2–4 min |
| TextureMesh (2K / 4K, original-res) | GPU | 45–90s | 1.5–3 min |
| Atlas tiers + normal bake + GLB + exports | CPU | 45–90s | 1–2 min |
| **Total** | | **≈4–7 min** | **≈12–20 min** |
| Gaussian splat add-on (30k iters, serialized) | GPU | +8–12 min | +8–15 min |

The 5070 Ti sits around 4070 Ti Super/4080 territory with 16GB VRAM — comfortably above the class this pipeline was tuned for (L4/A10). The 6-core 7600X is the actual bottleneck: GLOMAP's solve, Poisson, and decimation are CPU-bound, and CPU stages can't overlap much within one job. **Throughput: roughly 3–5 full-tier or 8–12 preview-tier objects/hour**, sustained, if the queue pipelines job B's CPU stages against job A's GPU stages.

### Levers, in impact order (local edition)
1. **Early gates** (§11): a doomed job on a single GPU delays everything queued behind it; Gate 1 and Gate 2 keep the GPU lane clean.
2. **Frame caps**: matching is O(n²) exhaustive — sequential matching + the 200-frame ceiling keep SfM linear-ish and protect the 6-core CPU.
3. **Resolution tiers**: MVS cost scales ~quadratically with resolution. SfM at 1600px, MVS res-level 1–2, texture from full-res. Never run Densify at native 4K.
4. **CPU-first ordering + lane pipelining**: nothing touches the GPU until Gate 1 passes; the dispatcher overlaps CPU stages of the next job with GPU stages of the current one.
5. **Cache + reuse**: SfM output feeds mesh *and* splat *and* any re-run with different downstream settings ("re-texture at 8K" = texture stage only). Content-hash cache keys make this automatic.
6. **Per-stage timeouts** (preview/full): extract 3m, SfM 5/10m, dense 8/20m, mesh 5/10m, texture 5/10m, splat 20m. Timeout ⇒ retry at reduced settings, then downgrade.
7. **VRAM ladder (16GB)**: Densify OOM → res-level +1 → fewer fusion views; splat OOM → cap gaussians at 1M → 600k; RefineMesh OOM → skip with warning. Also cap Poisson depth by point count (RAM) and cgroup the subprocesses.
8. **Thermals/stability**: hours-long sustained GPU+CPU load — set a modest power limit (`nvidia-smi -pl`) for ~5% speed loss and much better sustained clocks/reliability, and monitor VRAM temps.
9. **Queue priority**: small jobs first at equal priority (median latency), retries slightly boosted.
10. **Time estimation pre-run**: `est = f(frame_count, resolution, tier)` fitted from `stages.metrics` history — show users an honest ETA and use it to schedule the GPU lane.

**Scaling later:** the manifest/lane design means "add a cloud GPU worker" = point the same stage runner at S3 paths with sync-down/sync-up. Local box ≈ 75–120 full-tier models/day if saturated — a real ceiling for a commercial service, but plenty for MVP and early customers.

---

## 15. Error Table

| Code | Stage | Cause | Retry? | User message | Dev details | Fix |
|---|---|---|---|---|---|---|
| E101 | Validate | Corrupt/unsupported media | No | "We couldn't read your upload — please use MP4 (H.264/HEVC) or JPG/HEIC/PNG." | ffprobe/exif error dump | Expand codec support; client-side pre-validation |
| E102 | Validate | Too little media (<12 photos / <10s) | No | "Please upload at least 20 photos or a 20+ second video circling the subject." | counts vs thresholds | Capture guide link |
| E201 | SelectFrames | >70% frames blur-rejected | No | "Your video was too blurry to use. Move slower and keep the subject in focus." | blur histogram, flow stats | Client capture warnings |
| E202 | SelectFrames | <20 usable frames after dedup | No | "Not enough distinct viewpoints. Walk around the subject while filming." | pHash cluster sizes | — |
| E203 | SelectFrames | Pure-rotation motion signature | No | "It looks like you panned from one spot. 3D capture needs you to *move around* the subject." | flow parallax stats | Guided capture |
| E301 | SfM | Feature matching failed / graph disconnected | Once (fallback matcher) | "We couldn't connect your photos into one scene. Ensure each shot overlaps the previous by ~60%." | match-pair histogram, component sizes | Vocab-tree + relaxed ratio retry |
| E302 | SfM | Pose estimation <40% registered | Once (incremental fallback) | "We couldn't determine camera positions for most of your images." + coverage tips | per-image registration log | Feedforward rescue path (later) |
| E303 | BA | Bundle adjustment diverged / error >4px | Once | "Camera alignment wasn't precise enough for a quality model." | BA residual report | Check intrinsics priors, rolling shutter |
| E304 | SparseCloud | Sparse cloud too weak | No | "The subject didn't have enough surface detail. Matte, textured objects scan best." | point count, track lengths | Textureless detection earlier |
| E305 | SfM | Object too reflective (features exist, matches inconsistent) | No | "Shiny/reflective surfaces can't be scanned reliably. Try matte spray or diffuse light — or Splat mode." | match consistency stats | Splat-only rescue |
| E306 | SfM | Object transparent (points only on background) | No | "Transparent objects can't be captured with photo scanning." | subject-region point density | Splat-only rescue |
| E307 | SfM | Object textureless | No | "Plain, uniform surfaces don't give us enough detail. Add temporary markers or texture nearby." | keypoint density map | — |
| E308 | SfM/Coverage | Angle coverage insufficient (gap >120°) | No (warn ≥ threshold) | "Only one side was captured — we can't build a complete model." | azimuth bin map | Continue-as-partial option |
| E401 | Dense | MVS produced <50% valid depth maps | Once (reduced res) | "We couldn't build detailed geometry from these images." | per-view depth completeness | — |
| E402 | Fuse | Dense cloud below floor | No → downgrade | "We've generated a preview-quality model instead of a full one." | fusion stats | Splat-only / preview-only path |
| E403 | Mesh | Poisson/Delaunay failed or empty | Once (lower depth / other method) | "Geometry reconstruction failed for this capture." | solver logs, point/normal sanity | Normal re-estimation retry |
| E501 | Texture | Projection failed / <80% faces covered | Once | "We couldn't produce clean textures for parts of this model." | label map coverage | Ship with warning if ≥60% |
| E601 | Export | GLB generation/validation failed | 2× | "Something went wrong preparing your model. We're on it." | gltfpack/validator output | Job-fail; page on-call — this should be ~never |
| E602 | Export | STL not watertight after repair | No | "STL unavailable: this scan isn't sealed enough for 3D printing." (badge, not failure) | boundary-edge count, repair log | Voxel-remesh print variant |
| E603 | Export | USDZ/FBX converter error | 2× | "USDZ export unavailable for this model." (badge) | converter stderr | Toolchain pinning |
| E901 | Any GPU | CUDA OOM | 2× (reduce res / bigger node) | — (transparent) | VRAM peak, settings | Auto-degrade ladder |
| E902 | Any | Stage timeout | 1× (reduced settings) | "This capture is taking longer than expected…" then degrade | stage timings | Tier timeout tuning |
| E903 | Any | Artifact upload/download failed | 3× backoff | — (transparent) | S3 error, checksums | Multi-region retry |
| E904 | Any | Worker died / spot preempted | Auto re-dispatch | — (transparent) | heartbeat gap, instance metadata | Checkpointing |

---

## 16. Pseudocode

Python-flavored; `store` = object storage client; `db` = orchestrator DB.

```python
# ---------- Orchestrator: dispatcher ----------
STAGES = load_stage_graph()          # name -> {depends_on, queue, max_attempts, timeout, progress_share}

def dispatcher_loop():
    while True:
        for job in db.jobs.where(status="processing"):
            if job.cancel_requested:
                cancel_job(job); continue
            for stage in STAGES:
                if db.stage_status(job.id, stage) == "pending" \
                   and all(db.stage_status(job.id, d) == "succeeded" for d in STAGES[stage].depends_on) \
                   and stage_enabled(job, stage):          # e.g. skip ExtractVideoFrames for photo jobs
                    enqueue(STAGES[stage].queue, {"job_id": job.id, "stage": stage,
                                                  "priority": job.priority, "attempt": db.attempt(job.id, stage)})
                    db.set_stage(job.id, stage, "queued")
        sleep(1)

# ---------- Worker: stage runner ----------
def run_stage(task):
    job, stage = task.job_id, task.stage
    db.set_stage(job, stage, "running", worker=WORKER_ID)
    scratch = make_scratch_dir(job, stage)
    try:
        inputs = STAGES[stage].input_folders                     # e.g. ["selected_frames/normalized", "sfm/sparse"]
        for f in inputs: store.sync_down(f"jobs/{job}/{f}", scratch)
        verify_manifests(scratch, inputs)                        # checksums from upstream manifest.json

        with heartbeat(job, stage), timeout(STAGES[stage].timeout), log_capture(job, stage):
            result = STAGE_IMPL[stage](scratch, load_params(job))   # the actual work

        write_manifest(scratch, result.outputs, result.metrics)
        for f in result.outputs: store.sync_up(scratch/f, f"jobs/{job}/{f}")
        db.set_stage(job, stage, "succeeded", metrics=result.metrics)
        apply_quality_gates(job, stage, result.metrics)          # may set job status=failed/downgraded
    except Exception as e:
        handle_stage_failure(job, stage, e)
    finally:
        cleanup(scratch)

# ---------- Status updates ----------
def heartbeat(job, stage):                        # context manager; thread posts every 10s
    def post(pct_within_stage, message=""):
        base = sum(STAGES[s].progress_share for s in stages_completed(job))
        db.update_progress(job, base + STAGES[stage].progress_share * pct_within_stage,
                           user_label(stage), message)
        if db.job(job).cancel_requested: raise Cancelled()
    return HeartbeatThread(post)

# ---------- Retry handling ----------
def handle_stage_failure(job, stage, e):
    kind = classify(e)                            # TRANSIENT | OOM | TIMEOUT | DETERMINISTIC | CANCELLED
    attempt = db.attempt(job, stage)
    if kind == "CANCELLED":
        db.set_stage(job, stage, "cancelled"); return
    if kind in ("TRANSIENT", "OOM", "TIMEOUT") and attempt < STAGES[stage].max_attempts:
        params = degrade_params(job, stage, kind)  # OOM: halve res / bigger node; TIMEOUT: faster preset
        db.save_params(job, stage, params)
        db.set_stage(job, stage, "pending", attempt=attempt+1, backoff=2**attempt)
    elif kind == "DETERMINISTIC" and has_fallback(stage, attempt):
        db.save_params(job, stage, fallback_params(stage, attempt))   # e.g. GLOMAP -> incremental mapper
        db.set_stage(job, stage, "pending", attempt=attempt+1)
    elif downgrade_available(job, stage):          # e.g. dense failed but splat branch succeeded
        db.mark_downgraded(job, mode=pick_downgrade(job, stage), error=to_error_code(e))
    else:
        db.fail_job(job, error=to_error_code(e), user_message=USER_MESSAGES[to_error_code(e)])

# ---------- Frame extraction ----------
def extract_video_frames(scratch, p):
    meta = ffprobe(scratch/"raw/video.mp4")
    fps = clamp(target_candidates(p) / meta.duration, 1, 6)
    run(f"ffmpeg -i video.mp4 -vf fps={fps} -qscale:v 2 frames/f_%06d.jpg")
    flow = optical_flow_series(scratch/"frames", proxy_res=480)      # per-frame motion magnitude
    for w in temporal_windows(meta.duration, len(listdir("frames"))):
        best_t = argmax_sharpness_near(flow_minimum(w))              # low-motion moment in window
        reextract_exact(video, best_t, hires=True)                   # pass-2 local best frame
    return Result(outputs=["frames/"], metrics={"candidates": n, "duration": meta.duration,
                                                "motion_profile": summarize(flow)})

# ---------- Frame quality scoring ----------
def score_images(scratch, p):
    scores = {}
    for f in parallel(listdir(scratch/"frames")):
        g = cv.cvtColor(imread(f), GRAY)
        scores[f] = {
          "sharpness": cv.Laplacian(g, CV_64F).var() * res_norm(g),
          "tenengrad": sobel_energy(g),
          "motion_blur_ratio": directional_gradient_anisotropy(g, orientations=8),
          "exposure": {"mean": g.mean(), "clip_hi": (g > 250).mean(), "clip_lo": (g < 5).mean()},
          "phash": phash(g), "keypoints": len(cv.ORB_create(2000).detect(g)),
        }
    return Result(outputs=["metadata/frame_scores.json"], metrics=aggregate(scores))

# ---------- Frame selection ----------
def select_best_frames(scratch, p):
    S = load("metadata/frame_scores.json")
    floor = max(ABS_SHARPNESS_FLOOR, percentile([s.sharpness for s in S], 35))
    keep = [f for f in S if S[f].sharpness >= floor and S[f].exposure.clip_hi < 0.10]
    keep = dedup_by_phash(keep, max_hamming=6)
    keep = enforce_min_baseline(keep, flow, min_px=15)               # drop redundant micro-steps
    keep = cap_with_uniform_thinning(keep, MAX_FRAMES[p.tier])       # keep temporal spread when capping
    if len(keep) < 20: raise Deterministic("E202", stats)
    if pure_rotation_signature(flow): raise Deterministic("E203", stats)
    copy_originals_and_normalize(keep, long_edge=WORK_RES[p.tier])   # + EXIF -> cameras_prior.json
    return Result(outputs=["selected_frames/", "metadata/selection_report.json"],
                  metrics={"kept": len(keep), "rejected_blur_pct": ..., "est_coverage": ...})

# ---------- SfM ----------
def run_sfm(scratch, p):
    run("colmap feature_extractor --database_path db.db --image_path normalized "
        "--ImageReader.camera_model OPENCV --ImageReader.single_camera 1 "        # one camera for video
        f"--SiftExtraction.max_image_size {WORK_RES[p.tier]} --SiftExtraction.use_gpu 1")
    if p.input_type == "video":
        run("colmap sequential_matcher --database_path db.db "
            "--SequentialMatching.loop_detection 1 --SequentialMatching.overlap 10")
    elif p.n_images <= 150:
        run("colmap exhaustive_matcher --database_path db.db")
    else:
        run("colmap vocab_tree_matcher --database_path db.db --VocabTreeMatching.vocab_tree_path tree.bin")
    ok = try_run(f"glomap mapper --database_path db.db --image_path normalized --output_path sparse")
    if not ok or registration_rate("sparse/0") < 0.4:
        run("colmap mapper --database_path db.db --image_path normalized --output_path sparse")  # fallback
    rate = registration_rate("sparse/0")
    if rate < 0.4: raise Deterministic("E302", {"registered": rate})
    return Result(outputs=["sfm/"], metrics={"registration_rate": rate, "n_models": count_models()})

# ---------- Dense reconstruction ----------
def run_dense(scratch, p):
    run("colmap image_undistorter --input_path sfm/sparse/0 --image_path originals --output_path undist")
    # OpenMVS path (best quality):
    run("InterfaceCOLMAP -i undist -o scene.mvs")
    run(f"DensifyPointCloud scene.mvs --resolution-level {1 if p.tier=='full' else 2} "
        "--number-views-fuse 3 --optimize 7")                        # per-view checkpoints land in dense/
    stats = cloud_stats("scene_dense.ply")
    if stats.points < DENSE_FLOOR[p.mode]: raise Downgradable("E402", stats)
    return Result(outputs=["dense/"], metrics=stats)

# ---------- Mesh generation ----------
def generate_mesh(scratch, p):
    pcd = o3d.io.read_point_cloud("dense/fused.ply")
    pcd = pcd.crop(mask_derived_bbox(p)) if p.has_masks else pcd
    depth = min(p.poisson_depth, ram_safe_depth(len(pcd.points)))       # 48GB guard: drop 11->10 above ~15M pts
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.07))        # trim the Poisson balloon
    # fallback for thin-structure objects where Poisson eats detail:
    # run("ReconstructMesh scene_dense.mvs")                            # Delaunay graph-cut
    if p.tier == "full":
        run("RefineMesh scene_dense.mvs --resolution-level 1 --max-face-area 16")
    return Result(outputs=["mesh/raw_highpoly.ply"], metrics={"tris": tri_count()})

# ---------- Mesh cleanup ----------
def clean_mesh(scratch, p):
    m = trimesh.load("mesh/raw_highpoly.ply")
    m.update_faces(m.nondegenerate_faces() & m.unique_faces()); m.remove_unreferenced_vertices()
    m = drop_small_components(m, keep_ratio=0.02, guard_min_area_kept=0.60)
    if p.has_masks:  m = carve_by_mask_visibility(m, cameras, masks, agree=0.6)
    if p.mode == "object" and (plane := detect_support_plane(m)): m = cut_below(m, plane)
    m = fill_holes(m, max_perimeter=0.05 * bsphere_circumference(m))
    if p.close_base: m = cap_base(m, plane)
    m = taubin_smooth(m, lam=0.5, mu=-0.53, iters=8)
    m.fix_normals()
    export_tier  = quadric_decimate(m, target=EXPORT_TRIS[p.tier], preserve_boundary=True)
    return Result(outputs=["mesh/filled_highpoly.ply", "mesh/export.ply"],
                  metrics={"holes_filled": ..., "components_removed": ..., "watertight": m.is_watertight})

# ---------- Texture generation ----------
def generate_textures(scratch, p):
    # OpenMVS path:
    run(f"TextureMesh scene.mvs --mesh-file mesh/export.ply --export-type obj "
        f"--resolution-level 0 --texture-size {ATLAS[p.tier]} "     # level 0 = original-res images
        "--patch-packing-heuristic 3 --global-seam-leveling 1 --local-seam-leveling 1")
    # (Permissive-license alternative: mvs-texturing (BSD) with same MRF labeling + seam leveling)
    rebake_atlas_tiers(["4k", "2k", "1k"]); bake_normal_map("mesh/filled_highpoly.ply", "mesh/export.ply")
    coverage = textured_face_ratio()
    if coverage < 0.80: warn("E501", coverage)
    return Result(outputs=["textures/", "mesh/textured.obj"], metrics={"coverage": coverage})

# ---------- Preview generation ----------
def generate_preview(scratch, p):
    preview = quadric_decimate_preserving_uvs("mesh/textured.obj", target=PREVIEW_TRIS)
    write_glb(preview, atlas="textures/atlas_2k", normalmap=True)
    run("gltfpack -i model_raw.glb -o preview/model.glb -cc -tc")     # meshopt + KTX2/BasisU
    validate_glb("preview/model.glb"); assert filesize < 25*MB
    render_turntable_poster("preview/model.glb", out=["thumbnail.png", "poster.webp"])
    return Result(outputs=["preview/"], metrics={"glb_mb": ..., "tris": ...})

# ---------- Export generation ----------
def generate_exports(scratch, p):
    results = {}
    for fmt in requested_formats(p):                                   # fan-out, isolated failures
        try:
            if fmt == "obj":  results[fmt] = package_obj("mesh/textured.obj", "textures/atlas_4k.png")
            if fmt == "glb_hq": results[fmt] = write_glb(export_mesh, atlas="4k", compress="meshopt")
            if fmt == "stl":
                m = trimesh.load("mesh/export.ply")
                if not m.is_watertight: m = voxel_remesh(m, pitch=0.002*m.scale)  # print variant
                if not (m.is_watertight and m.is_winding_consistent): raise Gate("E602")
                m.export("model.stl")
            if fmt == "fbx":  blender_headless("export_fbx.py", mesh, textures)
            if fmt == "usdz": run("usdzconvert preview/model.glb exports/model.usdz")
            if fmt == "ply":  subsample_cloud("dense/fused.ply", max_pts=10_000_000)
        except Exception as e: results[fmt] = failed(e)                # badge, don't fail job
    return Result(outputs=["exports/"], metrics={"formats": results})

# ---------- Quality report ----------
def generate_quality_report(scratch, p):
    M = db.all_stage_metrics(p.job_id)
    dims = {"capture":  score_capture(M), "alignment": score_alignment(M),
            "geometry": score_geometry(M), "texture":  score_texture(M)}
    Q = round(100 * prod(clamp(v, 0.5, 1.0) for v in dims.values()))
    warnings = collect_threshold_warnings(M)                           # §11 messages
    write("reports/quality.json", {"score": Q, "dims": dims, "metrics": M,
                                   "cost": cost_rollup(M), "timings": timing_rollup(M)})
    write("reports/quality_user.json", {"score": Q, "badge": badge(Q), "warnings": warnings})
    return Result(outputs=["reports/"], metrics={"score": Q})
```

---

## 17. MVP Build Plan (pipeline only)

**M0 — Local script MVP (week 1)**
- Build: first, compile COLMAP + OpenMVS from source with CUDA 12.8+/`sm_120` (budget half a day — this is the 5070 Ti tax). Then one `reconstruct.sh`/`run.py`: folder of photos → COLMAP (extract/match/map) → OpenMVS (Densify/ReconstructMesh/TextureMesh) → textured OBJ.
- Success: 3 test objects (matte toy, shoe, plant pot) come out recognizable and textured.
- Files: `sparse/`, `scene_dense.ply`, `scene_texture.obj/png`.
- Run: single CLI command.
- Test failures: too few photos, shiny object, textureless mug — record what breaks and how it looks; this calibrates every later gate.

**M1 — Folder-based artifact pipeline (week 1–2)**
- Build: split M0 into discrete stage functions writing the §12 folder layout locally + per-stage `manifest.json`; add a trivial sequential runner that skips stages whose manifests exist (poor man's cache/resume).
- Success: kill the process mid-dense; rerun; it resumes at dense.
- Test: corrupt a manifest → stage re-runs.

**M2 — Video ingestion (week 2)**
- Build: ffmpeg extraction + scoring + selection (§6, two-pass local-best-frame).
- Success: a 45s walkaround phone video of an object produces a model close to its photo-set equivalent.
- Files: `frames/`, `selected_frames/`, `frame_scores.json`, `selection_report.json`.
- Test: fast pan video (must reject E203), dim blurry video (E201), 8s clip (E102).

**M3 — Cleanup + preview outputs (week 3)**
- Build: trimesh/Open3D cleanup stage (§8), decimation tiers, xatlas re-bake, Blender-headless export script, gltfpack GLB.
- Success: GLB <10MB loads in `<model-viewer>` and Babylon sandbox; OBJ imports into Blender with textures intact; STL passes a slicer check on a watertight object.
- Files: `mesh/*`, `preview/model.glb`, `exports/*`.
- Test: floaters removed without eating the model; STL gate correctly refuses an open mesh.

**M4 — Local orchestrator + lanes (week 3–5)**
- Build: SQLite stage table + dispatcher process; stages as subprocesses with lane semaphores (1 GPU slot, 1 cpu-heavy slot, 2–3 cpu slots); progress heartbeats + cancellation; job intake via a watched upload dir or minimal HTTP endpoint.
- Success: queue 5 jobs → CPU stages of later jobs overlap GPU stages of earlier ones; kill -9 the machine mid-dense → reboot → jobs resume at the right stage.
- Test: cancel mid-dense (subprocess tree dies cleanly), double-dispatch idempotency, disk-full behavior.

**M5 — Quality gates + reports (week 5–6)**
- Build: Gate 1 + Gate 2 thresholds, error-code table wiring, `quality.json` + user warnings, per-stage metrics/cost capture.
- Success: the M0 "known bad" captures all fail early with the correct user message; good captures pass ungated.
- Test: every E-code in §15 has a repro capture in a regression set — build this set now; it's your CI.

**M6 — Tiers + hardening (week 6–8)**
- Build: preview vs full tier settings; per-stage timeouts; VRAM/RAM degradation ladders (§14); sustained-load burn-in (run the regression set on loop overnight, watch thermals/VRAM/disk).
- Success: 20 queued uploads complete unattended; wall-clock per model matches §14's table; no OOM kills at depth-11 Poisson or 4K texturing.

**M7 — Gaussian splats (v1.x)**
- Build: gsplat/splatfacto stage off the SfM branch (serialized in the GPU lane); .spz/.ply export; web splat viewer; early-checkpoint fast preview; splat-only rescue mode for shiny/thin objects.
- Success: a glossy or plush object that fails/degrades in mesh mode looks convincing as a splat; PSNR gate discards divergent runs gracefully.

**M8 — AI assists (v2)**
- Build: SAM2 masks (better background carving), monocular depth prior for MVS infill on textureless regions, texture inpainting for uncovered faces, feedforward pose rescue for failed SfM (license permitting), ARKit-pose guided capture ingestion (metric scale!).
- Success: measurable lift on the regression set (fewer E3xx failures, higher texture coverage).

---

## 18. Final Recommendation

**Start with exactly this stack:** COLMAP 4.x (SIFT-GPU + sequential/vocab-tree matching + GLOMAP with incremental fallback) → OpenMVS (Densify → Poisson via Open3D → RefineMesh → TextureMesh) → Open3D/trimesh cleanup → xatlas + gltfpack (meshopt + KTX2) → Blender-headless for FBX/OBJ, OpenUSD tools for USDZ — all compiled for CUDA 12.8+/sm_120. Python stage subprocesses, SQLite orchestrator with lane semaphores, local NVMe artifacts in the §12 layout, the §5 graph. ffmpeg two-pass frame selection is your video story from day one.

**Build first (in order):** ValidateInput → frame extraction/scoring/selection → SfM → dense → mesh → cleanup → texture → GLB preview → exports → the two quality gates. That's the entire commercial core; everything else is additive.

**Avoid early:** the Inria 3DGS reference code (non-commercial — use gsplat); DUSt3R/MASt3R weights in production (CC-BY-NC); AI image-to-3D generators as your main path (hallucinated ≠ scanned; wrong product category); NeRF training pipelines (superseded for your use case); building your own SfM/MVS math; supporting >300 frames or native-4K MVS; FBX via the Autodesk SDK (use Blender); and shipping STL without watertight gates.

**Add later, in this order:** (1) Gaussian splat output + splat-only rescue — biggest perceived-quality jump per engineering week, and the answer for shiny/thin objects; (2) SAM2 masks + support-plane removal maturity — biggest cleanup-quality jump; (3) RefineMesh + normal-map baking everywhere — biggest download-quality jump; (4) guided mobile capture with ARKit/ARCore poses — biggest *reliability* jump and unlocks metric scale/measurement; (5) monocular-depth and feedforward-geometry assists; (6) cloud GPU workers behind the same manifests when the local box's ~75–120 models/day ceiling binds.

**Path from MVP to commercial quality** is mostly not new algorithms — it's: a regression suite of ~50 real captures spanning §15's failure modes, run on every change; gate thresholds tuned from `quality.json` telemetry; texture-stage polish (harmonization, seam leveling, gutters, normal maps); and capture-side guidance driven by the feedback loop your quality reports create. Polycam-grade output is roughly 30% reconstruction stack and 70% relentless handling of bad inputs.

**Commercial safety:** you are building on public research and open tooling — camera geometry, PatchMatch MVS, Poisson surfaces, MRF texturing, and Gaussian splatting are all published methods with permissive implementations. Keep it safe by: tracking licenses per component (BSD/MIT/Apache/MPL fine; AGPL isolated-or-replaced per §3; no non-commercial weights in production); never scraping or replicating Polycam assets, UI, branding, or datasets; benchmarking against them only via public outputs you legitimately generate; and keeping your capture-guidance content and quality heuristics original. Nothing in this pipeline requires anything proprietary of theirs — the entire category is buildable from the open stack above.





---

## 19. Implementation Status — Modal MVP (2026-07-01)

**Built and running.** The pipeline above is implemented as a Modal cloud MVP in
`~/Documents/Codex/2026-06-12/looking-to-make-this-how-would/`:

- `pipeline_modal.py` — Modal app: `colmap/colmap` CUDA image + OpenMVS v2.3.0 compiled in
  (CPU build, TextureMesh/InterfaceCOLMAP), L4 24GB GPU, 8 CPU / 32GB RAM, persistent
  volume `photo3d-jobs` holding the exact §12 layout per job.
- `reconstruction_pipeline.py` — all 21 stages of the §5 graph as separate functions,
  run sequentially in one container with per-stage logs, manifests (resume works),
  §11 gates/score, §15 error codes, and the §14 degrade-on-retry ladder.
- Run: `modal run pipeline_modal.py --input <video|photos.zip|folder> [--tier full]`.
  Deliverables land in `./outputs/{job_id}/`; intermediates stay on the volume.

**Deviations from the spec (deliberate, MVP):**
- **Modal L4 replaces the 5070 Ti box** — same GPU class the doc tuned for (§14). The
  sm_120 build tax (§0) doesn't apply; stock CUDA COLMAP works.
- **Dense = COLMAP PatchMatch + stereo_fusion** (the §2-stage-20 / §3-path-2 permissive
  option) instead of OpenMVS Densify — avoids a fragile CUDA OpenMVS container build and
  sidesteps AGPL for the geometry path. OpenMVS is used only as an isolated CLI for
  TextureMesh (§3 path 1 stance), with a vertex-color fallback if it's unavailable.
- **Incremental mapper only** (the spec's own GLOMAP fallback); GLOMAP not yet in the image.
- Not yet built: masks, splats, RefineMesh, two-pass frame re-decode, optical-flow/E203,
  coverage binning, original-res texturing (textures bake from working-res undistorted
  frames), xatlas re-bake, normal maps, gltfpack/KTX2, FBX/USDZ, scale estimation.

### Next steps — quality (in impact order, post first successful run)
1. **Texture from original resolution** (§9's #1 rule): undistort the full-res selected
   frames with intrinsics scaled from the SfM solve and hand those to TextureMesh.
   Biggest single perceived-quality lever currently left on the table.
2. **Masks (rembg now, SAM2 later)** + mask carving + RANSAC support-plane cut (§8) —
   the current component-analysis-only cleanup will keep turntables/floors attached.
3. **xatlas re-bake + tangent-space normal map** high-poly→export (§8) — the
   "commercial-feeling download" trick; also fixes preview/export UV mismatch.
4. **gltfpack (meshopt+KTX2)** on the preview GLB + a turntable thumbnail render.
5. **GLOMAP in the image** with incremental fallback (§16 pseudocode as written).
6. **RefineMesh for the full tier** — needs an OpenMVS CUDA build (nvidia/cuda devel
   base); genuine step-change per §8, skip in preview tier.
7. Two-pass local-best-frame video extraction + flow-based E203/coverage gates (§6).

### Next steps — speed
1. **Warm containers**: set a min-container/idle timeout on the Modal function so repeat
   jobs skip cold start; cache the COLMAP vocab tree in the image if adopted.
2. **Bigger GPU per job**: PatchMatch dominates wall clock; L40S/A100 on Modal roughly
   halves dense time for ~2x cost/min — expose `--gpu` as a job param and let tier pick.
3. **Parallelize the graph — the spec's single-GPU serialization no longer binds.**
   On Modal, each §4 "lane" can be its own function: CPU intake on a cheap non-GPU
   container, GPU stages on the L4, splat branch *actually parallel* to Phase C–E
   (the §5 graph already allows it; the local box was the only reason it serialized).
   The manifest/volume discipline is already in place, so this is `.spawn()` wiring.
4. **NVDEC decode** (`-hwaccel cuda`) for 4K video extraction; per-view fan-out of
   PatchMatch across containers is possible later via the same manifests.

### Stack-change suggestions
- **Stay on COLMAP dense; drop the OpenMVS Densify plan entirely.** Quality delta is
  small for objects, the AGPL surface shrinks to TextureMesh only, and one fewer CUDA
  source build to maintain. Revisit only if fused clouds look thin on the regression set.
- **Replace TextureMesh with mvs-texturing (BSD-3) in v1.1** as §3 path 2 already
  proposes — same Waechter MRF algorithm, kills the last AGPL dependency; the fallback
  hook in `generate_textures()` is where it slots in.
- **Pin the base image** (`colmap/colmap@sha256:...`) — `latest` moved to Ubuntu 24.04 /
  Boost 1.83 already; a silent rebase shouldn't be able to break OpenMVS compilation.
- **Splats are cheaper than planned here**: gsplat needs torch+cu12x which Modal serves
  trivially; as a *parallel* Modal function the §10 "+8–15 min serialized" cost becomes
  ~0 wall-clock added. Promote splat-only rescue earlier than v1.x if shiny-object
  failures show up in testing.
- **Orchestration**: the §4 SQLite dispatcher is unnecessary on Modal — Modal's queue,
  retries, and per-function resource limits *are* the lanes. Keep the manifest contract
  (it's what makes resume + stage splitting work) and let Modal own scheduling; the
  SQLite orchestrator remains the right design only if the local-box deployment returns.
- **Keep L4 as default** — §14's cost model transfers almost 1:1 (L4 ≈ the 5070 Ti class);
  meter `gpu_seconds` from `reports/quality.json` (already recorded) to price tiers.

### §19 update — first real captures processed (2026-07-02)

**Results:** phoenix_orbit.mov → 91/100 Excellent (object-only, watertight, MRF-textured,
STL passes); IMG_1929 sneaker → 100/100 Excellent; IMG_1928 → killed at operator's call
(median LapVar 25, 49% blur-rejected — capture-limited, exactly what Gate 1 is for).
Full detail in `SESSION-NOTES-2026-07-02.md` next to the code.

**Now implemented beyond the original MVP list:**
- GenerateMasks (rembg) + mask-visibility carving of the fused cloud (dilated masks,
  majority vote) + statistical de-stray before Poisson.
- No density trim on carved clouds — Poisson's watertight webbing over sparse (glossy)
  patches beats trimming, which swiss-cheeses the surface (§8 revision worth folding in).
- Conservative face-level mask carve (seen≥5, 75% outside vote, 30% total-area guard)
  + RANSAC support-plane cut + MeshFix watertight seal → STL gate passes.
- OpenMVS **master** TextureMesh (MRF) working: CGAL 6 headers, SFM module stripped,
  Ubuntu 24.04 toolchain patches. v2.3.0 is unusable on 24.04 (fortify overflows).
- Per-stage volume checkpointing (survives Modal preemptions), dirty-flag cache
  invalidation (upstream rerun invalidates downstream cache automatically).

**Learned the hard way (design-relevant):**
- Aggressive/patch-wise mask carving before a global repair (MeshFix) is destructive:
  scattered micro-removals get rebuilt into distorted geometry with scrambled textures.
  Carves must be conservative and all-or-nothing guarded. Better masks (SAM2) are the
  path to more aggressive carving — not looser thresholds on blobby rembg masks.
- Color-statistics background removal fails on shadows (object shadow ≈ object color);
  parked pending an illumination-invariant model.
- Perceived quality is texture-dominated, confirming §1: same geometry scored 64
  (vertex colors) vs 91 (MRF projection).

**Remaining, in quality-impact order:**
1. Original-resolution texturing + xatlas re-bake + normal-map bake (§8/§9) — the
   largest untouched lever; textures currently project from working-res frames.
2. Full tier by default for deliverables (Poisson depth 10, res-level-1 dense) —
   geometry crispness is what untextured exports (STL) live on.
3. Dense-stage cost: COLMAP PatchMatch ≈ 34 min/100 frames on L4 (~5–10× the OpenMVS
   Densify estimate in §14). Levers: lower preview dense res, L40S (~2×), or restore
   OpenMVS Densify now that master builds.
4. SAM2 masks (replaces rembg) → unlocks accurate carving of background seen through
   object gaps; plane-cut offset tuning for soft support surfaces (carpet).
5. Splat branch (gsplat) — near-free on Modal, rescues glossy captures like the phoenix.
6. Base-capping print variant + scale estimation + coverage binning (unchanged from list).

### §19 update — hardening round shipped (2026-07-02 daytime)

Item 1's original-res half is **done**, plus the runtime-determinism work this doc's
stack-change section called for. All verified via manifest-resume reruns of both
reference jobs (texture stages only, scores held at 91/100 and 100/100):

- **Runtime pinned end-to-end**: base image by digest (`colmap/colmap@sha256:d00cb611…`),
  every pip dep, OpenMVS commit `4694dedd`, VCG commit `658ba36d` — probed from the last
  known-good image, then encoded. `quality.json` now records an `environment` provenance
  block per job.
- **Original-resolution texturing live** (§9 #1 rule): intrinsics rescaled to the
  originals' true size via pycolmap → `image_undistorter` on the originals → TextureMesh
  projects from those; guarded fallback to work-res. Measured +42% texels/surface on both
  1080p reference jobs (the full theoretical gain); 4K photo sets will gain ~6×.
- **`RenderTurntable` stage**: every job ships `preview/turntable.png` rendered from the
  file's own UVs/texture — viewer-independent ground truth (macOS Quick Look both dropped
  and scrambled GLB textures in preview this week; two false alarms).
- **`test_gates.py`**: free local regression tests for the §11 gates/score math (8 tests,
  including exact score reproduction of both reference jobs).
- fill_holes now targets the pinned pymeshfix API directly; 6h job timeout for full tier;
  atlas tiers no longer report sizes above the source.

Remaining quality order is unchanged: xatlas re-bake + normal maps (now also motivated by
the measured 15–19% atlas packing utilization), full tier default, dense cost levers,
SAM2 masks, splats, base-capping.

**Deployment note**: the repo now also targets the original §14 local box — a 5070 Ti
worker PC exists as of 2026-07-02. `WORKER-SETUP.md` in the repo is the bootstrap path
(CUDA 12.8+/sm_120 COLMAP source build per §0, pinned OpenMVS recipe mirrored from the
Modal image, pinned python deps in `requirements-worker.txt`).

### §19 update — STL geometry layer: adaptive decimation + detail transfer (2026-07-03)

`DecimateMesh` no longer deletes measured geometry for a file-size constant. Two changes,
both inside the stage (no new stages/deps; topology untouched, so the §8 STL gate holds
by construction):

- **Adaptive export budget**: `export_tris` scales off the source mesh's area-weighted
  fraction of >8° dihedrals (up to 3× tier base, capped at source tris). Reference jobs:
  300k → 517k (phoenix, detail 0.36) / 457k (sneaker, detail 0.26). Preview budget stays
  flat (viewer perf).
- **High-poly→export detail transfer**: export vertices displaced along their own normals
  to the nearest true surface of `object_highpoly` (pre-Taubin — measured to be where the
  recoverable detail lives; `filled_highpoly` was a no-op source since quadric keeps
  surviving vertices on-surface). Offsets capped at 0.005×bbox-diag, unreliable
  correspondences zeroed. Phoenix mean error to the true unsmoothed surface halved.
- The high-poly↔low-poly correspondence is isolated in `_nearest_on_mesh` — the pending
  xatlas/normal-map bake (item 1) consumes the same query per-texel; build once, use twice.

Verified: in-place manifest-resume of both reference jobs (scores held 91/100), STL gate
passing, `render_glb.py` texture check clean, `test_gates.py` 10/10.
Details in `SESSION-NOTES-2026-07-03.md`.
