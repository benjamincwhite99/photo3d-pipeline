# Next Session — Start Here

Open this file in a new Claude Code session and say:
**"Read NEXT-SESSION.md and help me get the 5070 Ti worker running."**
Everything below is the context needed to do that without re-deriving anything.

## Where things stand (as of 2026-07-02)

- **Pipeline works end-to-end on Modal.** `modal run pipeline_modal.py --input <video|photos> [--tier full]`
  → textured GLB/OBJ/STL + quality report in `./outputs/{job_id}/`.
  Reference results: phoenix 91/100, sneaker (IMG_1929) 100/100 with passing STL.
- **Hardening round is shipped and verified** (details in `SESSION-NOTES-2026-07-02.md`):
  runtime fully pinned (base image digest + pip + OpenMVS/VCG commits), `environment`
  provenance block in every `quality.json`, `preview/turntable.png` texture-proof render
  ships with every job, original-resolution texturing live (+42% texels verified,
  `texture_source: fullres` in metrics), `test_gates.py` local regression tests (8/8).
- **Code lives in private GitHub: `benjamincwhite99/photo3d-pipeline`** (this folder is
  the working clone; `git push` after changes).
- **The 5070 Ti worker PC is built but NOT set up yet** — that's the next task.

## The next task: bootstrap the 5070 Ti worker

Follow **`WORKER-SETUP.md`** top to bottom. Summary of what it does:

1. Clone the repo on the worker: `git clone https://github.com/benjamincwhite99/photo3d-pipeline.git`
2. Ubuntu 24.04 (native or WSL2) system packages (one apt line in the doc).
3. **CUDA toolkit 12.8+** — the 5070 Ti is sm_120/Blackwell; prebuilt COLMAP binaries
   won't have kernels for it. `nvcc --version` must say ≥12.8.
4. **COLMAP source build** with `-DCMAKE_CUDA_ARCHITECTURES=120`.
   ⚠️ This is the step most likely to eat time — the spec (§0) budgets half a day for
   it going wrong once. If stuck: try `120-real`, or a release tag ≥4.1.
5. **OpenMVS build** (TextureMesh only) — pinned recipe in the doc, mirrored from
   `OPENMVS_BUILD` in `pipeline_modal.py` (that string is the tested source of truth).
   If it fails, the pipeline still runs with vertex-color fallback (worse textures) —
   don't let it block first light.
6. Python 3.11 venv + `pip install -r requirements-worker.txt` (3.11, not 3.12+ — open3d).
7. Verify: `python test_gates.py` (expect 8× ok, no GPU needed), then a real job:
   `python reconstruction_pipeline.py --input video.mp4 --job-dir jobs/test01 --tier preview`
8. Judge textures ONLY via `jobs/test01/preview/turntable.png` or
   `python render_glb.py <file>.glb` — **never macOS Quick Look / Preview**
   (it converts GLB→USDZ and has both dropped and scrambled textures; two false
   alarms already, both cost hours).

Success = turntable.png shows a coherent textured model and `reports/quality.json`
has a score with `texture_source: fullres`.

## Key files

| File | What |
|---|---|
| `reconstruction_pipeline.py` | All 21 stages; runs on Modal AND locally (worker) |
| `pipeline_modal.py` | Modal app: pinned image build + L4 function + CLI entrypoint |
| `WORKER-SETUP.md` | 5070 Ti bootstrap, step by step |
| `requirements-worker.txt` | Pinned python deps for the worker (keep in sync with pipeline_modal.py pins) |
| `test_gates.py` | Free local regression tests (needs python ≥3.10) |
| `render_glb.py` | Render any GLB/OBJ's real texture data to PNG |
| `photo-video-to-3d-pipeline-design.md` | Full design spec; §19 = implementation status |
| `SESSION-NOTES-2026-07-02.md` | Build/debug history + every lesson learned |

## Gotchas that already burned time (don't repeat)

- **Unpinned deps break rebuilds** — everything is pinned now; if you bump one, bump it
  in both `pipeline_modal.py` and `requirements-worker.txt`, and check
  `quality.json → environment` on the next run.
- **macOS Quick Look lies about GLB textures** (drops or scrambles). Turntable PNG is truth.
- **Resume is cheap** — rerun with the same `--job-id` (Modal) or `--job-dir` (worker) and
  only missing/invalidated stages run. Force a stage rerun by deleting its manifest:
  `jobs/{id}/metadata/manifests/{Stage}.json` (Modal: `modal volume rm photo3d-jobs jobs/...`).
- Aggressive mask/color carves scramble geometry+textures after MeshFix — they're
  disabled on purpose; don't re-enable without SAM2-quality masks.
- Reference inputs for regression reruns: `outputs/printbridge/vram-test/assets/phoenix_orbit.mov`
  (Mac) and `~/Downloads/IMG_1929.MOV` (Mac).

## After the worker runs (deferred roadmap, in impact order)

1. xatlas re-bake + normal-map baking (also fixes 15–19% atlas packing utilization)
2. gltfpack (meshopt+KTX2) preview compression
3. SAM2 masks → then (and only then) smarter carving
4. Gaussian splat branch (gsplat) as parallel Modal function + splat-only rescue
5. GLOMAP in image; `--gpu` L40S param; warm containers; stage fan-out
6. mvs-texturing swap (kills last AGPL dep); FBX/USDZ; base-capping print variant
