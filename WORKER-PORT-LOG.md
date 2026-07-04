# Porting to the RTX 5070 Ti Worker — 2026-07-03/04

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
