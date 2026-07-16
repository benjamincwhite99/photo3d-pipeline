# Detail Recovery from Source Photos — Experiment Proposal

> Historical July 3 experiment. This is not the current Stage 2 handoff and
> should not drive the next implementation session. DA-V2/Depth Pro residual
> findings remain useful background, but the active Phoenix pipeline now uses
> DA3, a VGGT low-frequency envelope, CUMVS crop witnesses, and a master SDF.
> Its current defect is a visibly grainy/blocky surface. Start with
> [`NEXT-SESSION.md`](../../NEXT-SESSION.md) and
> [`STAGE2-NEXT-STEPS.md`](../../colmap-trellis/docs/stage2/STAGE2-NEXT-STEPS.md).

Prepared 2026-07-03. Status: **Stage 0–2 run 2026-07-03. DA-V2-Small's depth residual
carries no recoverable detail (the Stage 1 verdict stands for that model), but the full
experiment rig — per-view residuals, conservative cross-view fusion, demo STL output —
is built and reusable in `experiments/detail-recovery/`. Parked pending stronger models;
see "Stage 2 demo + forward look" at the bottom for the candidate list and the go/no-go
numbers the next model has to beat.** This is deliberately kept
out of `reconstruction_pipeline.py` and out of the Fable 5 build brief
(`outputs/fable5_glb_to_stl_prompt.md`) until a small, cheap offline experiment (Stage
1 below) shows the core idea actually works on real captures. Track A and Track B in
that brief are safe, well-understood changes to ship now; this doc is the slower,
uncertain research track — call it Track C once it's proven, not before.

---

## The problem, restated precisely

`export.ply` (and therefore `exports/model.stl`) tops out at whatever COLMAP's dense
MVS + Poisson reconstruction (`generate_mesh`) actually resolved, which is coarser
than what's genuinely present in the ~100–200 source photos each job already has.
Fine surface detail — feather texture, fabric weave, small dents — exists in those
photos as real, physically-grounded shading and parallax information; it just doesn't
survive triangulation at that resolution. The question is how to get more of it into
the mesh.

## Why not a single image, and why not renders of the GLB

**Single image:** one photo under-constrains the problem — you can't tell a real bump
from a shadow or a paint change without a second, independently-lit view of the same
surface point to check against.

**Renders of the finished GLB, fed back into a model:** this was the first version of
the idea and it's a dead end. The GLB's geometry + texture is a specific, lossy
compression of the real object that the pipeline already produced. A model looking at
a render of it can only re-derive what's already implicit in that mesh+texture, or
invent new detail that looks plausible against the texture's shading but isn't
grounded in the real object. That's fine for a nicer-looking GLB preview; it's the
wrong tool when the goal is a physically accurate STL. No new information enters the
system that way — it's a closed loop.

**The actual source of new information is the original photos**, because a real
camera captured real light bouncing off the real surface at a resolution finer than
what SfM/MVS triangulation currently extracts from them. That's the only place genuine
extra detail can come from.

## Recommended approach: depth-residual recovery, anchored to the trusted mesh, fused across views

Two design choices matter more than which specific model gets used:

**1. Predict depth, not just normals, and treat the coarse mesh as the trusted low
frequency signal.** Single/few-image depth and normal models are usually scale- and
shift-ambiguous — they know relative shape, not absolute real-world scale. The
project's COLMAP reconstruction *does* know real-world scale (that's the entire point
of SfM). So don't ask the learned model to replace the mesh's shape — ask it only for
the **high-frequency residual** on top of it:

- For each selected real photo (known camera pose from `pycolmap.Reconstruction`,
  already solved and already used elsewhere in `reconstruction_pipeline.py`, e.g. in
  `_carve_fringe_faces` and `_fullres_texture_workspace`), render the *current*
  mesh's depth from that exact camera pose (`object_highpoly.ply` is the right
  candidate — see the source-mesh note in the Fable 5 brief).
- Run a monocular depth/normal model on the real photo to get a predicted depth map.
- Robustly fit the prediction to the mesh-rendered depth (an affine scale+shift fit,
  RANSAC or Huber-loss, over the pixels in that view) — this anchors the
  scale-ambiguous prediction to geometry you already trust.
- The residual (`predicted_aligned − mesh_rendered`) is the candidate new detail for
  that view. Everything low-frequency and structural stays governed by the real,
  triangulated mesh; the learned model is only ever allowed to contribute
  fine-grained texture on top of it. This bounds how much a bad prediction can hurt
  you — it can add a wrong bump, but it can't warp the object's actual shape.

**2. Fuse across many views with the same conservative-voting discipline the codebase
already uses for masking, not a single-view result.** This directly matches your
"feed half the ~100 views" instinct. `_carve_fringe_faces` and `_mask_carve` already
raycast a candidate against every posed photo and only trust it when enough
independent views agree (`seen >= N`, some agreement threshold, with an
over-removal guard). Detail recovery should use the identical pattern:

- Back-project each view's residual into a 3D offset at the corresponding surface
  point (only where that point is confidently visible and unoccluded in that view —
  reuse the existing raycasting/visibility test from `_carve_fringe_faces`).
- Accumulate offsets per surface point across all sampled views.
- Keep a point's recovered detail only if enough independent views agree on both the
  sign and rough magnitude of the offset (median or robust mean of the agreeing
  subset); discard points with too few views, or with high disagreement across views,
  as noise/lighting artifacts rather than real geometry.
- Cap the accepted displacement magnitude relative to the mesh's own bounding-box
  diagonal, same normalization style used throughout the file.

This is deliberately conservative: a bump only survives if it's corroborated by
several independently-lit, independently-angled real photographs of the same physical
point — the same standard of evidence the codebase already applies before trusting a
masking decision.

## Tools to evaluate (benchmark before committing to one)

None of these have been validated on this project's specific input (macro photography
of small figurines/objects, not the room-scale or portrait imagery a lot of these
models are benchmarked on) — that validation *is* the Stage 1 experiment below.

| Model | Output | Why it's a candidate | What to check |
|---|---|---|---|
| **DSINE** | Surface normals | Lightweight (not diffusion-based) — fast, cheap per-image inference; good first thing to try since it's the lowest-cost experiment | Accuracy on close-up, non-scene imagery; license |
| **Marigold** | Depth (has a normals variant) | Well-established, widely used affine-invariant depth diffusion model; lots of downstream tooling already built around it | Diffusion inference cost per image at ~100-image scale; base-model license terms |
| **GeoWizard** | Joint depth + normals | Single forward pass gets both signals, which the alignment step above needs anyway | Same diffusion-cost and licensing checks as Marigold |
| **StableNormal** | Surface normals | Built specifically for *stable, sharp* normals (reduced diffusion variance) — the sharpness matters for fine detail, not just smooth shape | Same |

**License note:** this project has already gone out of its way to avoid AGPL exposure
(see `pipeline_modal.py` — OpenMVS is kept to an isolated CLI subprocess specifically
for this reason, and there's a stated plan to drop `TextureMesh` for `mvs-texturing`
to remove the last AGPL dependency). Diffusion-based normal/depth models often build
on Stable Diffusion checkpoints, whose license terms vary by version and are not
automatically compatible with a commercial pipeline — **verify the exact checkpoint's
license before running anything beyond a private local experiment**, the same way the
project already tracks OpenMVS's commit-level license posture.

## Experiment plan (cheapest step first)

**Stage 0 — Tooling check.** Pick 1–2 candidates from the table (start with DSINE for
cost, add one diffusion-based model for quality comparison). Confirm the checkpoint
license. Get inference running on a single image, no pipeline involvement.

**Stage 1 — Does the signal even exist? (no fusion, no voting, no code changes to the
pipeline).** Using one existing reference job (`outputs/phoenix01` has real photos,
solved poses, and a reconstructed mesh already on disk), pick 5–10 frames, render the
current mesh's depth from each frame's known pose, run the candidate model on the
matching real photo, and visualize the residual as a heatmap over the rendered view.
The question this answers: does the residual correlate with real, visible surface
detail in the photo (feather texture, fabric weave), or is it dominated by noise/
hallucination unrelated to anything actually in the image? This is a few hours of
work and should kill the idea early if it doesn't hold up — don't build the fusion
machinery before this passes.

**Stage 2 — Fusion, offline, still not wired into the pipeline.** If Stage 1 looks
real, build the alignment + cross-view-voting fusion described above as a standalone
script against `outputs/phoenix01`'s existing data (mesh, poses, photos already on
disk — no new capture, no Modal run needed). Produce a candidate displaced mesh. Run
it through the same watertight/winding check `generate_exports` already does, and
inspect it with `render_glb.py` (not Finder/Preview — this project has already been
burned twice by macOS silently mangling GLB previews). Compare against the un-modified
mesh on the same reference job.

**Stage 3 — Only if Stage 2 is convincing on at least two reference captures.**
Promote this into an actual pipeline stage, wired the same way Track B is described in
the Fable 5 brief (feeding the same `export.ply` insertion point, before it splits
into the GLB and STL paths), with the model call feature-flagged and off by default.

## Cost, roughly

Dense stereo alone is already ~34 min/100 frames on an L4 per the session notes, so a
lightweight per-image model (DSINE-class) run over 30–50 sampled frames should add
low single-digit minutes — a small fraction of existing job cost. A diffusion-based
model (Marigold/GeoWizard/StableNormal-class) will cost meaningfully more per image;
get a real number during Stage 0 before assuming it's affordable at full scale.

## Known risks / open questions

- **Domain mismatch is unproven.** These models are mostly benchmarked on
  scenes, portraits, and household objects — not macro photography of small
  figurines/products under whatever lighting a customer's orbit video happens to
  have. Stage 1 exists specifically to test this, not assume it.
- **Garbage-in-garbage-out on structurally wrong regions.** The affine-alignment
  step assumes the coarse mesh is directionally correct in that area, and only
  fixes fine detail on top of it. If the coarse mesh has an actual structural
  defect in some region (not just missing fine detail — an actual wrong shape),
  the "residual" there is contaminated by that error, not clean detail signal. This
  approach recovers missing texture; it is not a general mesh-repair tool.
- **Cross-view voting reduces but doesn't eliminate hallucination risk** — it
  raises the bar to "several independently-lit views agree," which is a much
  stronger standard than single-view shading, but still not physical measurement
  in the way triangulated MVS points are.
- **License verification is a hard gate, not a nice-to-have**, given this
  project's existing AGPL-avoidance discipline — resolve before Stage 2, not after.

---

## Stage 0/1 results — 2026-07-03 (run same day as proposal)

**Stage 0.** Deviated from the candidate table on the doc's own logic: design choice #1
says *predict depth*, and DSINE outputs normals — so the first candidate tested was
**Depth-Anything-V2-Small** (Apache-2.0 confirmed on the HF checkpoint; the Base/Large
variants are CC-BY-NC — never swap them in). Runs on the Mac (MPS) in ~1s/frame.
Tooling note: torch and open3d cannot share a process on macOS (libomp clash) — the
experiment scripts in `experiments/detail-recovery/` are split accordingly
(`stage1_infer_depth.py` = torch half; `stage1_residual.py`, `stage1_crop_probe.py` =
geometry half).

**Stage 1.** 10 spread frames of phoenix01 (undistorted work-res images + solved poses
pulled from the Modal volume), mesh depth rendered from `object_highpoly.ply` per pose
via open3d raycasting, robust affine fit in inverse-depth space, high-passed residual
inspected. Run twice: full-frame, then **crop-to-object** (object fills DA's 518px
internal window — the fair test; full-frame makes object detail subpixel to the model).

**Verdict: no recoverable detail signal — killed at the doc's own Stage 1 gate.**

- The body-interior residual is a smooth ±25–50 per-mille-of-diag wash with no coherent
  correspondence to the feather rows clearly visible in the photos, even in crop mode.
- All strong residual structure is (a) occlusion-edge artifacts and (b) large lobes
  around the perch/stand — thin geometry where the coarse mesh is structurally wrong,
  i.e. exactly the GIGO contamination the proposal predicted. The residual-vs-photo-
  texture correlation (median 0.36) is driven entirely by these edges.
- The killing argument is quantitative, not aesthetic: feather relief on this object is
  ~0.3–0.5mm on ~20cm ≈ **1.5–3pm of diag of signal**; the cleanest frame's high-passed
  noise floor is **~37pm RMS** (worst ~167pm). The needed signal sits >10× below the
  single-view noise floor. Cross-view fusion over ~100 views buys at most √N ≈ 10× on
  *independent* noise — and monocular-model bias is view-correlated, so it buys less.
  No voting layer recovers signal from under that floor. Building Stage 2 would be
  building fusion machinery to average away a signal that was never measured.

**What stays live.** Normals-space is untested: fine relief lives in surface
*orientation*, where models like StableNormal are sharpest, even when absolute depth is
hopeless. But an orientation signal without trustworthy magnitude cannot safely displace
STL geometry — its natural consumer is the already-planned **xatlas re-bake + normal-map
bake** (perceived detail in the GLB), where a wrong bump costs a shading artifact, not a
physically wrong print. If detail recovery is revisited, revisit it there, with the
diffusion-checkpoint license gate from this doc applied first. For the STL itself, the
honest levers remain: full tier, dense resolution, and capture quality.

---

## Stage 2 demo + forward look — 2026-07-03, later the same night

Despite the Stage 1 kill, a standalone demo displacer was built out of curiosity
(`experiments/detail-recovery/stage2_demo_displace.py` — zero pipeline changes, delete
that one file to remove the capability). It implements this doc's conservative fusion:
per-view residuals sampled at each visible export-mesh vertex, ≥3 views must agree on
sign and rough magnitude (median + MAD gate), cap 0.005×diag, applied along vertex
normals. Ben's eyeball verdict on the resulting STL: **"pretty sick actually"** — the
output is a legitimate, watertight, printable STL and visually more interesting than the
statistics predicted. Worth keeping on the exploration list.

Measured facts to carry forward (they discipline the next attempt):

- 10 views: 25.7% of vertices displaced after the vote, offset RMS 3.9pm of diag.
- 50 views: 26.9%, 4.3pm. **5× more views bought ~nothing** — per-view model bias is
  view-correlated, so N-view voting doesn't converge toward agreed detail. A better
  *model*, not more views, is the lever.
- Watertight + winding survive displacement by construction (topology untouched), so the
  STL gate is never the obstacle.
- The vote rejects ~73% of well-observed vertices under DA-V2-Small; that rejection rate
  is effectively a model-quality meter. A model that actually sees surface geometry
  should push it way down.

**Next exploration = stronger models** (Ben's call, and consistent with the data — the
fusion machinery is now built and reusable; only the per-view prediction quality was the
bottleneck). Candidates beyond the original table, in rough order of promise:

| Model | Why | Check first |
|---|---|---|
| **Apple Depth Pro** | ~~Sharp metric depth with boundary-accurate output~~ **TESTED same night (parallel session) — same flatline as DA-V2: ~21% displaced, no convergence 10→50→100 views. See `DEPTH-PRO-BENCHMARK-2026-07-03.md`.** | — |
| **Marigold / Marigold-LCM** | Diffusion-grade fine detail, already in the original table; LCM variant cuts the diffusion cost | SD-checkpoint license lineage, per-image cost at 50-image scale |
| **StableNormal** | Normals are where fine relief actually lives; a normals→displacement integration step over the mesh graph would slot into the same fusion code | License + the integration step is new code |
| **GeoWizard** | Joint depth+normals in one pass | Same |
| **MoGe-class geometry models** | Direct point-map regression, newer generation than DA-V2 | License, domain fit |

Method note for the next run: keep everything else identical (same 10/50 phoenix frames,
same crop protocol, same vote) so the model swap is the only variable — the scripts
already take the prediction directory as an argument, so a new model only needs a new
`stage1_infer_depth.py` variant writing the same `.npy` format. The go/no-go numbers to
beat: vote rejection ≪ 73%, and 10→50 views should *increase* agreed coverage if the
signal is real. Regenerate everything with the commands at the top of each script; the
demo STLs and heatmaps live in the session scratchpad (ephemeral) — regenerate rather
than hunt for them.

**Update, later 2026-07-03:** a parallel session benchmarked **Apple Depth Pro** on
Modal against the same phoenix data (`DEPTH-PRO-BENCHMARK-2026-07-03.md`,
`depth_pro_benchmark_modal.py`). Same signature as DA-V2-Small: displaced fraction flat
(~21%) from 10 → 50 → 100 views with rejection worsening — correlated monocular bias,
not emerging detail. Two independent models from different families now show the same
non-convergence, which strengthens the conclusion that **per-view monocular depth is the
wrong signal class** for sub-MVS detail on this domain. If a third attempt happens, go
normals-space (StableNormal-class) or multi-view-aware models, not another monocular
depth network.
