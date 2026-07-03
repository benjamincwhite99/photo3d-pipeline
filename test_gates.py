"""Gate-logic regression tests — the free, local slice of the spec §15 regression set.

Exercises the pure-Python decision logic that every paid GPU run depends on:
frame-selection gates (E201/E202, dedup, cap), the §11 composite score against
the two real reference jobs (phoenix 91, sneaker 100), and the small-patch
carve guard. No Modal, no GPU, no COLMAP.

Run: python test_gates.py   (needs numpy, pillow, imagehash, scipy, trimesh, open3d)
"""
import json
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from reconstruction_pipeline import (
    Ctx, StageError, _drop_small_patches, _export_tri_target, _transfer_highpoly_detail,
    generate_quality_report, select_best_frames,
)

REPO = Path(__file__).parent


def make_ctx(scores: dict) -> Ctx:
    """Job dir with synthetic frame files + a frame_scores.json we control."""
    job = Path(tempfile.mkdtemp(prefix="gates_"))
    ctx = Ctx(job, {"tier": "preview"})
    ctx.input_type = "video"
    frames = ctx.d("frames")
    for name in scores:
        Image.new("RGB", (8, 8), (128, 128, 128)).save(frames / name)
    (ctx.d("metadata") / "frame_scores.json").write_text(json.dumps(scores))
    return ctx


def frame(sharp, phash=None, clip_hi=0.0):
    rng = random.getrandbits(64)
    return {"sharpness": sharp, "phash": phash or f"{rng:016x}", "clip_hi": clip_hi}


def run_selection(scores):
    ctx = make_ctx(scores)
    try:
        return select_best_frames(ctx), ctx
    finally:
        shutil.rmtree(ctx.job_dir, ignore_errors=True)


def test_happy_path():
    scores = {f"f_{i:06d}.jpg": frame(sharp=300) for i in range(60)}
    result, _ = run_selection(scores)
    assert result["kept"] == 60, result
    assert result["blur_reject_pct"] == 0.0


def test_relative_floor_keeps_sharpest_65pct():
    # Section 6 design: the floor is percentile-35 — even uniformly-sharp captures
    # shed their (relatively) softest 35%.
    scores = {f"f_{i:06d}.jpg": frame(sharp=200 + i) for i in range(100)}
    result, _ = run_selection(scores)
    assert result["kept"] == 65, result


def test_e201_blur_reject():
    # 80% of frames below the 25.0 absolute floor -> E201 regardless of percentile
    scores = {f"f_{i:06d}.jpg": frame(sharp=5 if i < 80 else 500) for i in range(100)}
    try:
        run_selection(scores)
        raise AssertionError("E201 not raised")
    except StageError as e:
        assert e.code == "E201", e.code


def test_phash_dedup_and_e202():
    # 30 sharp frames, all the same phash -> dedup keeps 1 -> E202 (video min 20)
    scores = {f"f_{i:06d}.jpg": frame(sharp=300, phash="00ff00ff00ff00ff") for i in range(30)}
    try:
        run_selection(scores)
        raise AssertionError("E202 not raised")
    except StageError as e:
        assert e.code == "E202", e.code


def test_cap_thinning():
    scores = {f"f_{i:06d}.jpg": frame(sharp=300) for i in range(300)}
    result, _ = run_selection(scores)
    assert result["kept"] <= 100, result  # preview tier max_frames


def test_clip_hi_rejected():
    scores = {f"f_{i:06d}.jpg": frame(sharp=300, clip_hi=0.5 if i < 10 else 0.0)
              for i in range(60)}
    result, _ = run_selection(scores)
    assert result["kept"] == 50, result


def score_from_reference(job_id, texture_mode):
    """Recompute the §11 score from a real job's recorded metrics."""
    q = json.loads((REPO / "outputs" / job_id / "reports" / "quality.json").read_text())
    job = Path(tempfile.mkdtemp(prefix="score_"))
    try:
        ctx = Ctx(job, {"tier": q["tier"]})
        ctx.input_type = q["input_type"]
        ctx.metrics = q["metrics"]
        ctx.texture_mode = texture_mode
        return generate_quality_report(ctx, "complete", None)["score"], q["score"]
    finally:
        shutil.rmtree(job, ignore_errors=True)


def test_reference_scores():
    # The two known-good captures must keep scoring exactly what they shipped at.
    for job_id in ("phoenix01", "img1929"):
        if not (REPO / "outputs" / job_id / "reports" / "quality.json").exists():
            print(f"  (skipping {job_id}: reference outputs not present)")
            continue
        got, expected = score_from_reference(job_id, "mrf")
        assert got == expected, f"{job_id}: scored {got}, shipped {expected}"


def test_drop_small_patches():
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=3)  # 1280 faces, one component
    n = len(m.faces)

    # Small condemned patch (a face + its neighbors) -> removed
    drop = np.zeros(n, bool)
    seed = 0
    drop[seed] = True
    drop[m.face_adjacency[(m.face_adjacency == seed).any(1)].ravel()] = True
    small = m.copy()
    small = _drop_small_patches(small, drop.copy(), max_frac=0.10)
    assert len(small.faces) < n, "small patch should be dropped"

    # Huge *connected* condemned patch (a hemisphere, ~50% of area) -> guard keeps it
    drop = m.triangles_center[:, 0] > 0
    big = m.copy()
    big = _drop_small_patches(big, drop, max_frac=0.10)
    assert len(big.faces) == n, "large connected patch must survive the guard"


def _to_o3d(tm):
    import open3d as o3d
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tm.vertices),
                                     o3d.utility.Vector3iVector(tm.faces))


def _bump(v, amp):
    """Smooth radial detail field on the unit sphere — the 'real geometry'."""
    return amp * np.sin(5 * v[:, 0]) * np.sin(5 * v[:, 1]) * np.sin(5 * v[:, 2])


def test_adaptive_export_target():
    import trimesh
    smooth = trimesh.creation.icosphere(subdivisions=4)  # 5120 faces, dihedrals < 8 deg
    target, detail = _export_tri_target(smooth, base=2000)
    assert target == 2000 and detail == 0.0, (target, detail)

    bumpy = smooth.copy()  # radial jitter tilts adjacent faces past the threshold
    r = np.random.default_rng(0)
    bumpy.vertices += bumpy.vertices * r.uniform(-0.02, 0.02, (len(bumpy.vertices), 1))
    target, detail = _export_tri_target(bumpy, base=2000)
    assert detail > 0.3 and target > 2000, (target, detail)
    assert target <= len(bumpy.faces), "budget must never exceed the source"

    # Base above source tris: clamp to source (decimate_mesh then skips decimation)
    target, _ = _export_tri_target(smooth, base=1_000_000)
    assert target == len(smooth.faces), target


def test_detail_transfer():
    import trimesh
    # High-poly 'measured' surface: unit sphere + smooth bump field. Low-poly
    # 'export' mesh: the plain sphere — i.e. the bumps smoothed away, exactly
    # what Taubin + decimation does to filled/object_highpoly.
    hp = trimesh.creation.icosphere(subdivisions=5)
    hp.vertices *= (1.0 + _bump(hp.vertices, 0.012))[:, None]
    low = trimesh.creation.icosphere(subdivisions=4)

    mesh = _to_o3d(low)
    err_before = np.abs(_bump(low.vertices, 0.012))
    stats = _transfer_highpoly_detail(mesh, _to_o3d(hp))
    v_new = np.asarray(mesh.vertices)

    # Recovered displacement must track the *real* source geometry (Track B's
    # structural guarantee: photos/colors never enter the computation).
    applied = np.linalg.norm(v_new, axis=1) - 1.0  # radial offset actually applied
    truth = _bump(low.vertices, 0.012)
    corr = np.corrcoef(applied, truth)[0, 1]
    assert corr > 0.95, f"recovered detail must correlate with source geometry, corr={corr:.3f}"
    assert stats["detail_moved_frac"] > 0.5, stats

    # Error to the true surface must shrink, and the cap must hold.
    diag = float(np.linalg.norm(_to_o3d(low).get_max_bound() - _to_o3d(low).get_min_bound()))
    assert np.abs(applied - truth).mean() < 0.3 * err_before.mean()
    assert np.abs(applied).max() <= 0.005 * diag + 1e-9

    # Topology untouched -> the generate_exports STL gate still passes.
    out = trimesh.Trimesh(v_new, np.asarray(mesh.triangles), process=False)
    assert out.is_watertight and out.is_winding_consistent


def test_coherence_gate():
    import trimesh
    # High-poly source carries coherent detail + incoherent per-vertex noise of
    # the same amplitude. The gate must transfer the former and cancel the latter.
    hp = trimesh.creation.icosphere(subdivisions=5)
    rng = np.random.default_rng(1)
    noise_hp = rng.uniform(-0.012, 0.012, len(hp.vertices))
    hp.vertices *= (1.0 + _bump(hp.vertices, 0.012) + noise_hp)[:, None]
    low = trimesh.creation.icosphere(subdivisions=4)

    mesh = _to_o3d(low)
    _transfer_highpoly_detail(mesh, _to_o3d(hp))
    applied = np.linalg.norm(np.asarray(mesh.vertices), axis=1) - 1.0
    truth = _bump(low.vertices, 0.012)

    corr = np.corrcoef(applied, truth)[0, 1]
    assert corr > 0.85, f"coherent detail must survive the gate, corr={corr:.3f}"
    resid = applied - truth * (applied @ truth) / (truth @ truth)  # non-detail part
    assert resid.std() < 0.35 * 0.012, f"incoherent noise must be suppressed, {resid.std():.4f}"


if __name__ == "__main__":
    for fn in (test_happy_path, test_relative_floor_keeps_sharpest_65pct,
               test_e201_blur_reject, test_phash_dedup_and_e202,
               test_cap_thinning, test_clip_hi_rejected, test_reference_scores,
               test_drop_small_patches, test_adaptive_export_target,
               test_detail_transfer, test_coherence_gate):
        fn()
        print(f"ok  {fn.__name__}")
    print("all gate tests passed")
