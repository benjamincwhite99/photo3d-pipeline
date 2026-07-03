# Session Notes — 2026-07-03 (overnight): STL geometry layer + detail-recovery research

## TL;DR — everything accomplished this session

1. **Track A shipped** — adaptive export triangle budget (phoenix STL 300k → 517k tris,
   sneaker 300k → 457k), sized by measured mesh detail instead of a flat tier constant.
2. **Track B shipped** — high-poly→export detail transfer (recovers what Taubin smoothing
   blurred off the export mesh), with a 1-ring coherence gate so incoherent MVS noise
   never transfers. Correspondence helper `_nearest_on_mesh` is built to be reused by the
   future xatlas/normal-map bake.
3. **`--surface smooth|detailed|auto` shipped** (both entrypoints; default `auto` = old
   behavior). Ben's 3-way Bambu verdict: smooth marginally best, kept off by default.
4. **Both reference jobs re-run E2E on Modal** with the new code (in-place manifest
   resume): scores held (phoenix 91, sneaker 100), STL gate ok, `render_glb.py` texture
   check clean. `test_gates.py` grew 8 → 11 tests, all passing.
5. **Two measured dead-ends documented** so they never get rebuilt: (a) detail-vs-noise
   is not decidable from local geometry (shoe and phoenix have near-identical roughness
   stats); (b) Taubin iteration count can't reach cm-scale waviness — that's a data
   (full-tier/dense-res) problem.
6. **Detail-recovery-from-photos research track run to a verdict** (see
   `DETAIL-RECOVERY-EXPERIMENT.md`): DA-V2-Small depth residual carries no feather-scale
   signal (10× below noise floor); Stage-2 demo rig built anyway
   (`experiments/detail-recovery/`, zero pipeline changes) and produces watertight demo
   STLs; a parallel session's **Apple Depth Pro** benchmark hit the same non-convergence
   (`DEPTH-PRO-BENCHMARK-2026-07-03.md`). Two monocular depth models flatlining 10→50(→100)
   views = wrong signal class; parked with normals-space as the only live variant.
7. **Worker note**: no new pipeline dependencies were added — `requirements-worker.txt`
   is unchanged and the 5070 Ti bootstrap (`WORKER-SETUP.md` / `NEXT-SESSION.md`) is
   unaffected. The experiment stack (torch/transformers) is experiment-only, not pipeline.

---

# Part 1 — GLB→STL Manufacturing Layer (Tracks A+B)

One session: stopped the STL pipeline from discarding real measured geometry. Two changes,
both inside `decimate_mesh` — no new stages, no new deps, topology never touched, so the
`generate_exports` STL gate holds by construction.

## Track A — adaptive export budget (shipped)

`export_tris` was a flat tier constant (300k/500k) regardless of how much detail a capture
actually reconstructed. Now `_export_tri_target` sizes the budget off the source mesh
itself: area-weighted fraction of face-adjacency dihedrals > 8° scales the tier base up to
3×, always capped at the source triangle count. Quadric decimation already picks *where*
to cut well — this only sizes the budget it cuts to.

Measured on the reference jobs (preview tier, base 300k):

| Job | filled_highpoly | detail_frac | old export | new export |
|---|---|---|---|---|
| phoenix01 | 638,780 | 0.362 | 300,000 | 517,127 |
| img1929 | 566,576 | 0.261 | 300,000 | 456,573 |

## Track B — high-poly→export detail transfer (shipped)

After decimation, each export vertex is displaced along its own normal to the nearest true
surface of the high-poly source (`_nearest_on_mesh` + `_transfer_highpoly_detail`). Offsets
beyond 0.005×bbox-diag, or whose nearest point is mostly tangential, are zeroed, not
clamped — displacing along an unreliable correspondence invents geometry instead of
recovering it. Photos/colors never enter the computation, so albedo-vs-geometry ambiguity
is structurally impossible.

**Source-mesh decision (measured, not a priori):** `filled_highpoly` as source is a
near-no-op — quadric decimation keeps surviving vertices on its source surface (mean err
~1e-8 ×diag; the loss lives at *removed* vertices, which displacement can't resurrect).
`object_highpoly` (pre-Taubin) is where recoverable detail lives: phoenix mean error to the
true unsmoothed surface halved (1.1e-4 → 4.5e-5 ×diag, p99 4.3e-4 → 1.7e-4, 99.9% of
vertices moved). On img1929 the dist guard correctly refused the MeshFix-sealed base that
exists only in `filled` (no valid correspondence there → untouched). `DETAIL_SOURCE =
object_highpoly.ply` is the default; both jobs stayed watertight + winding-consistent.

**Relation to the planned "xatlas re-bake + normal-map bake, high-poly→export" item:**
built once, used twice — the bake needs exactly this high-poly↔low-poly nearest-surface
correspondence, per-texel instead of per-vertex. That query is isolated in
`_nearest_on_mesh(src_mesh, points)` (open3d RaycastingScene, already an in-image dep, no
AGPL surface). When the bake lands, it calls the same helper with texel positions; there is
deliberately no second correspondence system.

## Track C — not built

Photo-shading detail recovery skipped per the brief's own bar: only worth attempting if
Track B's ceiling proves insufficient on real captures. Track B just raised the STL's
detail ceiling to everything SfM/MVS actually measured; revisit only if that's still not
enough.

## Validation

- `test_gates.py` 10/10 (was 8): new `test_adaptive_export_target` (flat mesh stays at
  base, detailed mesh scales, never exceeds source) and `test_detail_transfer` (recovered
  offsets correlate >0.95 with the true source bump field, cap respected, error to true
  surface shrinks, watertight/winding preserved). Now needs open3d too (in the pins).
- Real meshes pulled from the Modal volume (`jobs/*/mesh/*.ply`), new path run locally on
  both reference jobs: numbers above, STL gate passing in every configuration tested.
  Local venv was python3.12 + open3d 0.19 (no 3.10/3.11 wheels on this mac) — authoritative
  E2E ran on the pinned 0.18 Modal image.
- E2E: in-place manifest-deletion resume of both reference jobs on Modal (the hardening
  round's own pattern; local outputs backed up first). Scores held — phoenix 91, img1929
  100. DecimateMesh incl. transfer: ~20s. Pinned-image (open3d 0.18) metrics matched the
  local run to 4 decimals. Shipped STLs: 300,000 → 517,126 / 456,572 tris, `stl: ok` in
  both export manifests, watertight + winding-consistent re-confirmed against the backups.
- Viewer check: `render_glb.py` renders of both new `model_hq.glb` — phoenix feather
  texture and sneaker swoosh/laces/stitching intact, no UV scramble. Quick Look/Preview
  stay banned for verification.

## Cost note

Export STL grows with the adaptive budget (phoenix ~517k tris ≈ 25MB binary STL vs 15MB
at 300k). That's the point — the budget was a file-size constant deleting measured
geometry. Preview tier stays flat (viewer perf, not quality).

## Follow-up (same night): surface mode + coherence gate

Bambu comparison of the two new STLs surfaced the real lesson: the shoe still looks rough
while the phoenix looks great — and it's **not** Tracks A/B (measured: the new shoe STL is
locally *smoother* than the old one, Laplacian residual/edge 0.34 → 0.25; the waviness is
dense-stage MVS noise on leather, baked in at Poisson time). The killer measurement: shoe
and phoenix have **near-identical roughness statistics** (0.253 vs 0.260). The mesh cannot
tell feather detail from leather noise — the discriminating information isn't in the
geometry. It lives in the user's head or in the photos. Consequences shipped:

- **`--surface smooth|detailed|auto`** (default auto = old behavior), threaded through
  both entrypoints into `params`. `smooth` = user declares a smooth-material object:
  `fill_holes` Taubin 8 → 20 iterations, and `decimate_mesh` skips the detail transfer
  (the pre-Taubin "detail" is noise by declaration; `detail_transfer: skipped` in
  metrics, `taubin_iters` recorded). Maps directly onto a future "smooth or textured?"
  UI toggle.
- **Coherence gate on Track B** (`_smooth_offsets`): the signed offset field is averaged
  over the 1-ring (2 passes, scipy.sparse) before displacing — spatially-correlated
  detail survives, per-vertex-incoherent MVS noise cancels toward zero. Free robustness
  for every non-smooth run. `test_coherence_gate` proves it: coherent bump survives
  (corr > 0.85), same-amplitude incoherent noise suppressed to < 0.35×.
- `test_gates.py` now 11/11.
- The photo-side path for doing this *automatically* (per-region material masks via
  SAM2-class segmentation, full tier to shrink true noise) stays on the §19 roadmap —
  don't add more geometric heuristics; the information genuinely isn't in the mesh.

Measured result of the shoe's `surface=smooth` rerun (in-place resume from FillHoles,
score held at 100, STL ok, 436,802 tris): micro-roughness improved slightly (0.253 →
0.246 Laplacian residual/edge), but **mid-scale wave amplitude was unchanged** (1.49 vs
1.52 per-mille of diag, 15-ring band-pass; original 300k STL was 1.96). Lesson: Taubin
iteration count only reaches wavelengths of a few edge lengths — the visible cm-scale
waves on a 566k-tri mesh are out of any practical filter's band, and a filter strong
enough to kill them would kill the object's real shape (worn-shoe creases are partly
*real*). Wave-scale surface quality is a **data** problem: full tier / higher dense res,
not more smoothing. `surface=smooth`'s real value is micro-texture + not transferring
pre-Taubin noise; keep it, but don't oversell it.

**Decision (Ben, 2026-07-03):** three-way Bambu comparison — smooth looked best to the
eye but only slightly; verdict "slight improvement, not amazing." Stays **off by
default** (`--surface` defaults to `auto` = old behavior). To enable per job:
`modal run pipeline_modal.py --input … --surface smooth` (same flag on the local
runner). Candidate for a user-facing "smooth or textured object?" toggle later.
