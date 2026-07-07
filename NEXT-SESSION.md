# Next Session — Start Here

Open this file in a new Claude Code session and say:
**"Read NEXT-SESSION.md and pick up where we left off."**
Everything below is the context needed to do that without re-deriving anything.

## Where things stand (as of 2026-07-04)

- **The RTX 5070 Ti worker is fully bootstrapped and verified.** WSL2 +
  Ubuntu 24.04, COLMAP 4.2.0 built from source (CUDA 13.3, `sm_120`), OpenMVS
  v2.4.0 built (CPU-only — dense reconstruction runs through COLMAP's
  PatchMatch, not OpenMVS Densify, so only COLMAP needed the CUDA build),
  Python 3.11 venv with all pins installed. `python test_gates.py` → 11/11.
  Full narrative + every gotcha hit getting here: `WORKER-PORT-LOG.md`.
- **Verified end-to-end at both tiers on a real capture** (phoenix,
  `IMG_1901.MOV`): preview tier 91/100 "Excellent", full tier also 91/100 —
  both match the documented Modal/L4 reference score exactly. Dense
  reconstruction (the dominant stage) measured ~1.7x faster than the L4
  baseline in the session notes.
- **SAM2 mask refinement is implemented** (rembg localizes the object per
  frame, SAM2 refines the boundary — see `_sam2_refine` in
  `reconstruction_pipeline.py`), tested against real data, working. Median
  confidence 0.96, no score regression, all tests still pass.
- **Code lives in `benjamincwhite99/photo3d-pipeline`** (private). This
  folder (`3d Model Pipeline Worker`) is the working clone on the worker PC
  itself, synced into WSL at `~/photo3d-pipeline`.

## Uncommitted work — do this first

```bash
git status   # modified: .gitignore README.md WORKER-PORT-LOG.md
             #           WORKER-SETUP.md reconstruction_pipeline.py
             #           requirements-worker.txt
```

This is the SAM2 implementation + doc updates, all tested and working (see
`WORKER-PORT-LOG.md`'s "SAM2 mask refinement" section for the full design
rationale). Review and commit it. There's also **one already-committed
commit not yet pushed**: `5934c8c` (the relative-path texturing bug fix +
the OOM-crash fix in `RemoveArtifacts`) — `git push` was never confirmed,
last known state was "ahead of origin/main by 1 commit." Check
`git log origin/main..HEAD` before assuming either is on GitHub.

Untracked `IMG_1901.MOV` / `IMG_1929.MOV` in the repo root are test capture
inputs (not source) — leave them untracked, don't `git add -A`.

## Environment quirks specific to this machine (don't re-discover these)

- **This is WSL2, not native Ubuntu.** Drive it via `wsl.exe -d Ubuntu-24.04
  -- bash -c '...'` from Windows. Cloning the private repo directly inside
  WSL hangs (no GitHub credentials in WSL's separate git config) — sync
  files from the Windows-side clone instead (`cp -r`), or set up WSL-side
  auth first if that's ever actually needed.
- **`/tmp` gets wiped between separate `wsl.exe` invocations** — WSL2's
  lightweight VM appears to auto-shut-down after a short idle period,
  recreating tmpfs `/tmp` on next start. Use `~/` (or a subdir under
  `~/photo3d-pipeline`) for anything that needs to survive across more than
  one tool call.
- **`.wslconfig`** (`C:\Users\Ben\.wslconfig`) is set to `memory=40GB,
  processors=24, swap=8GB` — was capped at ~23GB by default against a ~47GB
  host. Full-tier mesh cleanup has measured RSS spikes near 40GB before the
  `RemoveArtifacts` fix (see below); don't lower this without re-checking
  that fix is still in place.
- **Windows sleep is disabled on AC power** (`powercfg -change
  -standby-timeout-ac 0`) — it was silently pausing the whole WSL2 VM (and
  any running job) after 15 min idle, which looked like inexplicably slow
  job progress before the actual cause was found. Don't re-enable it.
- **For monitoring long-running jobs**, a blocking `sleep N` *inside* a
  single `wsl.exe` call is reliable; gaps between separate tool calls /
  `ScheduleWakeup` are not (the VM idles down between them, so elapsed time
  inside WSL doesn't track real wall-clock reliably). Pattern that worked
  well: `wsl.exe ... bash -c 'sleep 180; <status check>'`, repeated.
- **OpenMVS's `-i`/`-w` flags concatenate if both are relative** — this bit
  us once already (Bug 1 in `WORKER-PORT-LOG.md`) and again during manual
  ad-hoc `TextureMesh` testing this session. Always pass absolute paths when
  invoking OpenMVS binaries directly.
- **A cosmetic WSL clock glitch** occasionally garbles log timestamps
  (`OpenMVS` logs have shown things like `14h54m55s` durations, `quality.json`
  has shown a negative `timings_s` entry once) — real elapsed time was
  always fine when double-checked; don't chase this, it's not a real bug.

## Key files

| File | What |
|---|---|
| `reconstruction_pipeline.py` | All stages; runs on Modal AND the local worker |
| `pipeline_modal.py` | Modal app — **not synced with the SAM2 work**, see below |
| `WORKER-SETUP.md` | 5070 Ti bootstrap steps, now includes SAM2/torch install |
| `WORKER-PORT-LOG.md` | Full session narrative: every bug found, every fix, every dead end, with enough detail to not re-derive any of it |
| `requirements-worker.txt` | Pinned worker deps, now includes torch/torchvision/SAM2 |
| `test_gates.py` | Free local regression tests |
| `NEXT-SESSION.md` | This file |

## Parked / open items, in roughly the order they're worth picking up

1. **Texture coverage tracking** (cheap, do this before touching mesh
   geometry again). Neither per-face texture coverage nor per-patch view
   quality is tracked anywhere, despite the design doc's own pseudocode
   calling for it (§9, `coverage = textured_face_ratio()`, E501 gate).
   Adding this would turn "the texture looks blotchy" from a screenshot
   guess into an actual measurement — directly useful for item 2.
2. **Blotchy texture patches** on the phoenix full-tier render (Ben's visual
   QA, 2026-07-04). Ruled out: seam-leveling flags (already default-on),
   `--cost-smoothness-ratio` tuning (barely moved patch count: 14,438 →
   14,209 at 0.1 → 0.02). 14,438 patches for 512,006 faces is heavily
   fragmented; unconfirmed whether that's fixable or just intrinsic to this
   object's geometric complexity. Needs item 1's data before guessing further.
3. **Ragged/non-flat base on exports.** Real root cause found: no
   plane-constrained "cap the base" step exists; `pymeshfix` seals the
   support-plane cut with a generic organic fill instead of a flat cap.
   Attempted a hand-rolled fix (trace the boundary loop at the RANSAC plane,
   fan-triangulate a flat cap) and got most of the way there — full account
   of what worked and where it broke (mesh-topology edge cases: `Path3D`
   entity indices don't reliably match `mesh.vertices`, vertex-copy welding
   silently fails, boundary loops touch at junction vertices post-cut) is in
   `WORKER-PORT-LOG.md`'s "Ragged base" section. **Don't restart this from
   scratch** — read that section first; it either needs more boundary-
   topology bookkeeping to handle touching loops, or switching to a proper
   mesh-clipping/boolean library instead of hand-rolled tracing.
4. **Concurrent-job GPU throughput** — never actually tested. Measured VRAM
   usage during dense reconstruction is only ~1.6-2GB of 16GB with low power
   draw despite high `nvidia-smi` utilization% (COLMAP's PatchMatch is
   latency/occupancy-bound at 1000-1600px, not VRAM-bound) — real headroom
   to run multiple jobs' GPU stages concurrently and raise aggregate
   throughput, but this was only discussed, never measured. Would need two
   manual `reconstruction_pipeline.py` invocations run at the same time
   (no local job queue/orchestrator exists yet — design doc §4's SQLite +
   lane-semaphore dispatcher is Modal-only territory today).
5. **Sync SAM2 into `pipeline_modal.py`.** Deliberately skipped (Ben's call)
   — the local worker degrades gracefully to rembg-only when SAM2/CUDA
   aren't present, so Modal keeps working unchanged as-is. Adding ~3-4GB of
   torch/SAM2 to the Modal image is a real image-size/build-cost tradeoff
   for that environment, and wasn't testable from the worker session (no
   Modal access). If picked up: `torch==2.12.1+cu132` /
   `torchvision==0.27.1+cu132` (needs `extra_index_url` in Modal's
   `.pip_install()`, or a different CUDA tag more appropriate for Modal's
   L4/Ada GPUs — cu132 was chosen here specifically for local sm_120/Blackwell
   support and may not be the right pin for Modal), plus baking in the
   `sam2.1_hiera_tiny` checkpoint the same way rembg's u2net weights already
   are.
6. Everything already on the pre-existing roadmap in `README.md` /
   `photo-video-to-3d-pipeline-design.md` (xatlas re-bake + normal maps,
   gltfpack/KTX2, splats, GLOMAP, etc.) — unchanged by this session's work.

## Reference jobs on disk (WSL: `~/photo3d-pipeline/jobs/`)

- `phoenix01` — preview tier, 91/100, SAM2 masks (current).
- `phoenix01-full` — full tier, 91/100, SAM2 masks (current). This is the
  job the base-cap/texture visual QA was done against.
- Sneaker capture (`IMG_1929.MOV`) has **not** been run again since the SAM2
  change — worth doing if validating SAM2 across more than one object matters
  before trusting it broadly.

Outputs from both copied to `outputs/phoenix01/` and `outputs/phoenix01-full/`
in this folder for viewing — `preview/turntable.png` is the one to trust
(never Quick Look / Windows' built-in 3D preview, both have a documented
history of silently mangling GLB textures in this project).
