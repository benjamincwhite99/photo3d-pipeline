# Porting to the RTX 5070 Ti Worker — 2026-07-03/04

> Historical setup log. For the 2026-07-15 Stage 2 DA3/CUMVS environment,
> Phoenix benchmarks, and current executable paths, use
> [`STAGE2-STATUS-2026-07-15.md`](../../colmap-trellis/docs/stage2/STAGE2-STATUS-2026-07-15.md)
> and [`STAGE2-RUNBOOK.md`](../../colmap-trellis/docs/stage2/STAGE2-RUNBOOK.md).

Bootstrap of the local 5070 Ti box per `WORKER-SETUP.md`, plus two bugs found and
fixed by actually running real captures through it. Local worker is now verified
at both `preview` and `full` tier, both scoring 91/100 (matching the Modal
reference run bit-for-bit on quality).

## Environment

This machine is Windows 11, not native Ubuntu, so the port target was
**WSL2 + Ubuntu 24.04** rather than bare metal. Actual hardware differs from
what the design spec assumed:

| | Spec assumed | Actual |
|---|---|---|
| CPU | Ryzen 7600X (6c/12t) | Ryzen 9 7900X (12c/24t) |
| RAM | 48GB | ~47GB physical; WSL2 defaults to 50% (~23GB) unless configured |
| GPU | RTX 5070 Ti | RTX 5070 Ti (matches) |

## Bootstrap steps (WORKER-SETUP.md, adapted for WSL2)

1. **WSL2 + Ubuntu 24.04** — `wsl --install -d Ubuntu-24.04` from an elevated
   PowerShell. No reboot needed on this Windows build. GPU passthrough
   (`nvidia-smi` inside WSL) confirmed immediately.
2. **Repo transfer** — cloning the private repo directly inside WSL hung
   indefinitely: WSL has its own separate git config with no GitHub
   credentials (the Windows-side `gh auth login` doesn't carry over). Worked
   around by `cp -r`-ing the already-cloned Windows copy into WSL's native
   ext4 filesystem (`~/photo3d-pipeline`) instead of re-cloning over the
   network. This left every file CRLF (Windows git's `autocrlf`); fixed with
   `git config core.autocrlf false && git checkout -- .` to restore LF.
3. **System packages** — the doc's apt line is missing packages that current
   upstream COLMAP now requires: `libopenimageio-dev`, `openimageio-tools`
   (its CMake config also references `/usr/include/opencv4` even though
   OpenImageIO's own OpenCV support isn't used), `libsqlite3-dev`,
   `libmetis-dev`, `libgoogle-glog-dev`, `libgtest-dev`/`libgmock-dev`,
   `libglew-dev`, `libceres-dev`, `libcurl4-openssl-dev`, `libssl-dev`. Cross-
   checked against COLMAP's own `docker/Dockerfile` in the cloned source,
   which is the authoritative dependency list. Skipped Qt6 (`GUI_ENABLED=OFF`
   — headless worker, no GUI needed) and Intel MKL (~1GB+ download, not
   needed for correctness; system BLAS/LAPACK is fine).
4. **CUDA toolkit** — added NVIDIA's `wsl-ubuntu` apt repo (not the regular
   Ubuntu repo — WSL-specific package set that excludes the GPU driver, which
   lives on the Windows host and passes through). Installed CUDA 13.3
   (`nvidia-smi` reported the driver supports up to that; well above the
   doc's ≥12.8 floor).
5. **COLMAP** — built from source with Ninja + ccache, `-DCMAKE_CUDA_ARCHITECTURES=120-real`
   (skips PTX generation for faster compile), `-DGUI_ENABLED=OFF`,
   `-DONNX_ENABLED=OFF`/`-DFETCH_ONNX=OFF` (unused — this pipeline never calls
   COLMAP's learned-feature matchers). COLMAP's own `CMakeLists.txt` already
   has a Blackwell-specific workaround (falls back the MVS CUDA target to
   90-virtual PTX + JIT compile, referencing upstream issue #3514) — worth
   knowing about if a future COLMAP release changes this. Full build:
   412/412 targets, clean.
6. **OpenMVS** — built per the pinned recipe in `pipeline_modal.py`
   (`OPENMVS_BUILD`), which already matches `WORKER-SETUP.md`'s recipe
   exactly. **Only COLMAP needs the CUDA/sm_120 build** — this pipeline's
   OpenMVS is compiled `-DOpenMVS_USE_CUDA=OFF` (dense reconstruction runs
   through COLMAP's `patch_match_stereo`, not OpenMVS Densify), so the
   "5070 Ti build tax" is really one CUDA source build, not two.
7. **Python 3.11 venv** — Ubuntu 24.04 ships 3.12 by default; 3.11 isn't in
   the default repos (open3d 0.18 has no 3.12+ wheels). Added the deadsnakes
   PPA. All pins from `requirements-worker.txt` installed at the exact
   versions specified.
8. **WSL resource config** — no `.wslconfig` existed, so WSL was silently
   capped at ~23GB RAM (its 50%-of-host default) against a 47GB host. Bumped
   to `memory=40GB, processors=24, swap=8GB` — needed headroom for full-tier
   Poisson/mesh-cleanup stages (see below).
9. **Windows sleep** — AC power was set to sleep after 15 minutes idle. This
   silently paused the whole WSL2 VM (and any running job) whenever nobody
   was actively touching the machine — first surfaced as wildly inconsistent
   stage-progress timing during a long dense-reconstruction run. Disabled
   sleep/hibernate on AC power (`powercfg -change -standby-timeout-ac 0`)
   since this machine's job is to run unattended background jobs.

## Verification

- `python test_gates.py` — 11/11 passing, no GPU needed.
- **Preview tier**, phoenix capture (`IMG_1901.MOV`, 33s orbit video): first
  run scored 64/100 ("Fair") — see Bug 1 below. After the fix, re-ran from the
  texture stage onward (dense reconstruction stayed cache-resumed) and got
  **91/100 "Excellent"**, matching the documented Modal/L4 reference score
  exactly. Dense reconstruction (the dominant stage, COLMAP PatchMatch with
  geometric-consistency, 2 passes) took **19.7 min for 100 frames** wall
  clock, vs. the session notes' own **~34 min/100 frames on Modal's L4** for
  the identical algorithm — a ~1.7x speedup from the 5070 Ti.
- **Full tier**, same capture (118 frames, 1600px dense, Poisson depth 10,
  4K texture atlas): first attempt OOM-crashed the whole WSL VM during mesh
  cleanup — see Bug 2 below. After the fix, resumed cleanly and also scored
  **91/100 "Excellent"**, 899,950-triangle export mesh, all exports (GLB/OBJ/
  STL/PLY) passing their gates.

## Bugs found and fixed

Both bugs are latent issues in `reconstruction_pipeline.py` that had never
been hit before because this is the first time anyone ran the local-runner
code path (relative `--job-dir`) or a full-tier job to actual completion —
the Modal MVP always uses an absolute job dir, and the docs' own roadmap
still lists full tier as an unvalidated "next step." Neither is specific to
this hardware; both would have broken on Modal's container too.

### Bug 1 — texturing silently degraded to vertex colors (score 64 vs 91)

`generate_textures()` invokes OpenMVS's `InterfaceCOLMAP` with both a
relative `-i <path>` and a relative `-w <workdir>`. OpenMVS concatenates
them, producing a duplicated, nonexistent path
(`jobs/x/dense/jobs/x/dense/texws/...`). The call failed, and the pipeline's
own fallback silently switched to vertex-color texturing instead of raising —
correct fail-safe behavior, but it meant a real capability regression showed
up only as a lower quality score, not an error.

This only triggers when `--job-dir` is a relative path — exactly how
`WORKER-SETUP.md`'s own examples invoke the local runner. On Modal,
`job_dir` is always the absolute `/data/jobs/{job_id}`, so an absolute `-i`
short-circuits OpenMVS's path-joining and the bug never surfaces there.

**Fix:** `Ctx.__init__` now does `self.job_dir = Path(job_dir).resolve()` —
one line, fixes every relative-path assumption in the file at the source
rather than patching each call site.

### Bug 2 — full-tier mesh cleanup OOM-crashed the WSL VM

`remove_artifacts()`'s floater-removal step called `trimesh`'s
`m.split(only_watertight=False)`. Instrumented line-by-line to find the
cause (see method note below): `split()` → `submesh()` builds **one Python
`Trimesh` object per disconnected mesh component**, and its default
`repair=True` calls `.fill_holes()` on every single one of them,
unconditionally, regardless of `only_watertight`.

On preview tier this is harmless (the reference job had 484 components). On
full tier's higher-depth Poisson mesh, this capture fragmented into **5,001
components** — mostly tiny noise islands. Materializing that many `Trimesh`
objects (each carrying its own cached adjacency/normals/AABB data once
touched) measured **40GB+ peak RSS and still hadn't finished after 10+
minutes**, which OOM-killed the process and, that time, took the whole WSL2
VM down with it (`Wsl/Service/E_UNEXPECTED`; recovered with `wsl --shutdown`
+ restart — WSL's disk is persistent across this, no data lost).

Two candidate fixes were tried and rejected first:
- *Guarding Poisson depth on total system RAM.* Wrong target — `GenerateMesh`
  (the Poisson call) had already completed cleanly in 24.9s per its own
  manifest before the crash. Reverted once the real culprit was found.
- *`repair=False`.* Removes the redundant `fill_holes()` calls but still
  materializes 5,001 separate `Trimesh` objects — still measured a slow climb
  to ~38GB RSS and another VM crash on retest.

**Fix:** replaced `split()`/`submesh()` with `trimesh.graph.connected_components()`
directly (the same scipy-backed algorithm `split()` uses internally) to get
per-component **face-index arrays** — never full mesh objects — then compute
per-component area via `np.bincount`-style summation and build the kept mesh
with a single `update_faces()` boolean mask. Identical output, same
area-based keep/discard thresholds, same over-removal guard. Verified on the
same real data: **5.7 seconds, 1.6GB peak RSS**, 5,002 components found (98%
of mesh area kept) — down from 10+ minutes and an OOM/VM crash.

**Method note:** found by writing a standalone script that loads the exact
cached intermediate files (`clean_highpoly.ply`, `fused.ply`) from the
crashed job directory and calls each line of `remove_artifacts()` individually
with an RSS printout after each, rather than guessing from stack traces or
adding speculative fixes. Two prior hypotheses (Poisson depth, `repair=True`)
were both directly falsified this way before finding the real one — worth
repeating as the default approach for this kind of not-obviously-reproducible
resource bug.

## Open items

- `GeneratePreviewGLB` failed non-fatally on the full-tier run (150K-tri
  preview mesh + texture landed at 26MB, 1MB over the 25MB web-viewer cap).
  Downloads (`model_hq.glb`, OBJ, STL, PLY) were unaffected. Not investigated
  further this session.
- GPU is nowhere near saturated during dense reconstruction (~1.6-2GB of
  16GB VRAM, low power draw despite high `nvidia-smi` utilization% —
  COLMAP's PatchMatch is latency/occupancy-bound at 1000-1600px working
  resolution, not VRAM-bound). Real throughput lever on this hardware is
  running multiple jobs concurrently to fill the idle GPU capacity, not
  raising per-job resolution. Not yet tested empirically.
- No local job queue/orchestrator exists yet (design doc §4's SQLite +
  lane-semaphore dispatcher is Modal-only territory today) — everything
  above was run as one-off manual CLI invocations.

## SAM2 mask refinement — 2026-07-04

Implemented the "SAM2 masks (replaces rembg)" item every session-notes file
had flagged since 2026-07-02, on the local worker only. Full detail of the
design reasoning is in code comments (`_sam2_refine` docstring in
`reconstruction_pipeline.py`); summary here.

**Stack:** PyTorch 2.12.1+cu132 + torchvision 0.27.1+cu132 (needed the cu132
wheel index specifically for sm_120/Blackwell — same build-tax pattern as
COLMAP), SAM2 installed from Meta's official `facebookresearch/sam2` repo
pinned to commit `2b90b9f` (Apache 2.0; rejected an unofficial third-party
PyPI mirror of the same name for provenance reasons), `sam2.1_hiera_tiny`
checkpoint (fastest variant, comfortably inside the design doc's own
20-60s/120-frame budget for this stage).

**Prompting strategy — the actual design decision, found empirically, not
assumed:**
1. *Single center-point prompt* (the naive first guess): failed badly —
   0.91% mask area, ~0 IoU against rembg on the test frame. A point is too
   ambiguous; SAM2 grabbed a sub-part, not the object.
2. *Fixed central box* (8-92% of frame, "keep the object centered" per the
   capture guidance already in the docs): looked good on frame 1 (0.69 IoU)
   but **mis-segmented 2 of 6 sampled frames** (IoU ~0.0003) with zero
   correlation between confidence score and correctness — the object doesn't
   stay perfectly centered through an orbit, and a fixed box has no way to
   know that.
3. *rembg's own mask bbox as the SAM2 box prompt* (rembg localizes per-frame,
   SAM2 refines the boundary): 0.55-0.97 IoU across all 8 sampled frames,
   confidence score cleanly tracking actual quality (the one weaker frame,
   0.55 IoU, also scored lowest). This is the shipped approach — matches the
   "rembg → SAM2" arrow notation already in `README.md`'s roadmap, which in
   hindsight was the intended reading all along (rembg feeds SAM2, not "swap
   one for the other").

`_sam2_refine` also gates on the result: score < 0.5 or area ratio outside
0.3-3.0× rembg's own area falls back to the raw rembg mask for that frame —
the same guard style that would have caught strategy #2's failures.

**Result on real data** (phoenix, preview tier, resumed from cached dense
reconstruction): `GenerateMasks` 28.0s for 100 frames (well inside budget),
median SAM2 confidence 0.96, final score held at 91/100 "Excellent" (no
regression), `RemoveArtifacts` 501 components vs. the pre-SAM2 baseline's 484
(expected small variance, not a regression signal by itself).

**Deliberately not done:** re-enabling face-level mask carving in
`RemoveArtifacts` (still disabled per the 2026-07-02 "ponytail" comment — that
was parked specifically pending SAM2-quality masks, which now exist, but the
docs' own instruction was "measure, don't assume" and this session didn't
measure that specific change). Also left `pipeline_modal.py` un-synced on
purpose (user's call): the local worker's `reconstruction_pipeline.py`
already degrades to rembg-only when SAM2/CUDA aren't present, so Modal
keeps working unchanged; adding ~3-4GB of torch/SAM2 to the Modal image is a
real image-size/build-cost tradeoff for that environment specifically, and
untestable from this session (no Modal access) — better done deliberately
later than guessed at now.

## Visual QA on the phoenix full-tier render, and a parked mesh-repair item — 2026-07-04

Ben opened `model_hq.glb` in a real glTF viewer (not Quick Look/Preview —
correct per this doc's own repeated warning) and flagged two visible issues:
a ragged/torn-looking base, and blotchy texture patches on the body.

**Blotchy texture — investigated, no fix identified.** `TextureMesh`'s
`--global-seam-leveling`/`--local-seam-leveling` already default to `1`
(on) — the current invocation not passing them explicitly isn't a gap.
Measured 14,438 texture patches for only 512,006 faces (~35 faces/patch,
heavily fragmented); tried `--cost-smoothness-ratio 0.02` (default 0.1,
lower = more compact patches per OpenMVS's own docs) and it barely moved
(14,209 patches) — ruled out as the lever. Most likely explanation left
unconfirmed: this level of fragmentation is intrinsic to the object's real
geometric complexity (wings/feathers create constant view-visibility
transitions across the surface), not a misconfigured setting. No further
investigation this session; would need per-patch coverage/view-quality data
(not currently tracked anywhere in the pipeline — see below) to actually
confirm.

**Ragged base — real root cause found, fix attempted and parked.**
`RemoveArtifacts`/`fill_holes()` has no plane-constrained "cap the base"
step; the exposed opening from `_cut_support_plane`'s cut gets sealed by
generic `pymeshfix` repair only, which produces an organic (non-flat)
closing surface rather than a clean cut — exactly matching what's visible.
The design doc calls this out as a real, never-built feature ("optional flat
base-closing for objects... makes STL possible and looks intentional").

Attempted a hand-rolled fix (trace the boundary loop lying on the RANSAC
support plane, cap it with a flat centroid-fan) and hit real complexity,
each diagnosed with real data before moving on rather than guessed at:
- `trimesh`'s `Path3D.outline().entities[i].points` do **not** reliably
  index into `mesh.vertices` despite `outline().vertices` matching its shape
  — building the boundary graph from those indices silently produced zero
  loops. Fixed by deriving boundary edges directly from mesh topology instead
  (`trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)`).
- Naively capping *every* coordinate-based loop from `Path3D.discrete`
  (creating new vertex copies for the cap ring, relying on `merge_vertices()`
  to weld them to the existing boundary) left the mesh non-watertight —
  paired duplicate boundary loops showed up post-cap, meaning the weld
  silently failed. Fixed by reusing the *original* mesh vertex indices for
  the cap ring (only the centroid is a new vertex) — guarantees an exact
  seam with no float-tolerance merge step at all.
- The raw boundary-edge graph on this mesh is messy: 160 vertices belong to
  isolated single-edge noise fragments (degenerate slivers, not real holes)
  alongside 1 genuine closed loop pre-cut. Connected-components-of-boundary-
  edges + "every vertex in the component has degree exactly 2" cleanly
  separates real loops from noise — validated: found exactly 1 real loop
  matching `Path3D.discrete`'s own count, ignored all 80 noise fragments.
- **Where it stayed stuck:** after the plane cut itself (not just the
  pre-existing pre-cut hole), the cut produces *multiple* small holes at
  separate ground-contact points (wings/feet), and where two of those holes'
  boundaries touch or share a vertex, the degree-2 filter rejects the whole
  merged component — correctly avoiding a bad cap, but under-capping real
  loops as a side effect. 7 of the resulting boundary loops (up to 284
  vertices) were left unaddressed at the point this was parked.

**Decision (Ben, 2026-07-04):** stop here. The existing MeshFix-based repair
is watertight and functional, just not flat at the base — not a regression,
not broken, only less clean than it could be. Properly handling the
junction-vertex case needs either much more boundary-topology bookkeeping or
a switch to a proper mesh-clipping/boolean approach (e.g. an actual plane
intersection via a mesh boolean library) instead of hand-rolled loop tracing
— real scope, not a quick tune. Revisit as a dedicated task, not a
side-quest off a viewer screenshot.

**Follow-up worth doing first, cheaper than either of the above:** neither
per-face texture coverage nor per-patch view-quality is tracked anywhere in
this pipeline, despite the design doc's own pseudocode calling for a
`coverage = textured_face_ratio()` check (§9, E501 gate). Adding that metric
would turn "the texture looks blotchy" from a screenshot-driven guess into
an actual measurement, and is far cheaper than either mesh-topology
investigation above.
