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
    Ctx, DENSE_PROFILES, StageError, _drop_small_patches, _export_stl, _export_tri_target,
    _depth_map_stats, _poisson_depth_for, _print_transform, _transfer_highpoly_detail,
    _profile_flags, _validate_depth_maps,
    generate_quality_report, jwrite, select_best_frames,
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


def test_relative_floor_capped_at_absolute_sharp():
    # The percentile-35 floor is capped at LapVar 100: a uniformly sharp capture
    # keeps all its coverage instead of shedding a relative 35%.
    scores = {f"f_{i:06d}.jpg": frame(sharp=200 + i) for i in range(100)}
    result, _ = run_selection(scores)
    assert result["kept"] == 100, result

    # Soft-heavy captures (all below the cap) still shed their softest ~35%.
    scores = {f"f_{i:06d}.jpg": frame(sharp=30 + i * 0.5) for i in range(100)}
    result, _ = run_selection(scores)
    assert 60 <= result["kept"] <= 70, result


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
        return generate_quality_report(ctx, "complete", None)["score_v1"], q["score"]
    finally:
        shutil.rmtree(job, ignore_errors=True)


def test_reference_scores():
    # The two known-good captures must keep their legacy score exactly. Active
    # score_v2 is allowed to move once new mesh-facing metrics are present.
    for job_id in ("phoenix01", "img1929"):
        if not (REPO / "outputs" / job_id / "reports" / "quality.json").exists():
            print(f"  (skipping {job_id}: reference outputs not present)")
            continue
        got, expected = score_from_reference(job_id, "mrf")
        assert got == expected, f"{job_id}: scored {got}, shipped {expected}"


def test_score_v3_sees_mesh_and_texture_quality():
    job = Path(tempfile.mkdtemp(prefix="score_v2_"))
    try:
        ctx = Ctx(job, {"tier": "preview"})
        ctx.input_type = "video"
        ctx.texture_mode = "mrf"
        ctx.metrics = {
            "ScoreImages": {"median_sharpness": 150},
            "SelectBestFrames": {"kept": 100},
            "RunSfM": {"registration_rate": 1.0},
            "RunBundleAdjustment": {"mean_reprojection_error_px": 0.5},
            "FuseDepthMaps": {"points": 700_000},
            "GenerateMesh": {"point_spacing_frac": 0.001},
            "DecimateMesh": {
                "mesh_cloud_fidelity_p95_frac": 0.02,
                "mesh_quality": {
                    "watertight": False,
                    "winding_consistent": True,
                    "components": 1,
                    "boundary_edges": 120,
                    "nonmanifold_edges": 0,
                    "degenerate_faces": 0,
                    "self_intersecting_pairs": 0,
                    "edge_aspect_p95": 6,
                    "min_angle_deg_p05": 15,
                },
            },
            "GenerateTextures": {
                "coverage": {"textured_face_ratio": 0.50, "largest_patch_face_frac": 0.01}
            },
        }
        report = generate_quality_report(ctx, "complete", None)
        assert report["score_version"] == 3
        assert report["score_v1"] == 100, report
        assert report["score"] < report["score_v1"], report
        assert report["dimensions"]["geometry"] < 1.0, report["dimensions"]
        assert report["dimensions"]["texture"] < 1.0, report["dimensions"]
    finally:
        shutil.rmtree(job, ignore_errors=True)


def test_phase2_profiles_are_default_safe_and_recorded():
    default_job = Path(tempfile.mkdtemp(prefix="profile_default_"))
    try:
        assert Ctx(default_job, {"tier": "preview"}).params["dense_profile"] == \
            "fusion_strict"
    finally:
        shutil.rmtree(default_job, ignore_errors=True)
    assert _profile_flags(DENSE_PROFILES["default"], "patch_match") == ""
    assert _profile_flags(DENSE_PROFILES["default"], "fusion") == ""
    assert "--PatchMatchStereo.window_radius" in \
        _profile_flags(DENSE_PROFILES["patchmatch_detail"], "patch_match")

    job = Path(tempfile.mkdtemp(prefix="profiles_"))
    try:
        ctx = Ctx(job, {"tier": "preview", "dense_profile": "patchmatch_detail",
                        "sam2_carve_profile": "sam2_tight",
                        "base_cap": "auto", "coverage_selection": "flow_bins"})
        ctx.input_type = "video"
        ctx.texture_mode = "mrf"
        ctx.metrics = {
            "ScoreImages": {"median_sharpness": 150},
            "SelectBestFrames": {"kept": 100},
            "RunSfM": {"registration_rate": 1.0},
            "RunBundleAdjustment": {"mean_reprojection_error_px": 0.5},
            "FuseDepthMaps": {"points": 700_000},
        }
        report = generate_quality_report(ctx, "complete", None)
        assert report["profiles"]["dense_profile"] == "patchmatch_detail", report
        assert report["profiles"]["sam2_carve_profile"] == "sam2_tight", report
        assert report["profiles"]["base_cap"] == "auto", report
        assert report["profiles"]["coverage_selection"] == "flow_bins", report
    finally:
        shutil.rmtree(job, ignore_errors=True)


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


def test_post_mesh_background_region_selection():
    import trimesh
    from experiments.post_mesh_isolation import select_background_region

    # A long connected grid stands in for object + attached background sheet.
    # The right third has coherent background votes; the left third is protected
    # subject core. Selection must remove one region without nibbling the core.
    vertices = np.array([
        [x, y, 0.0] for y in range(3) for x in range(7)
    ], dtype=float)
    faces = []
    for y in range(2):
        for x in range(6):
            a = y * 7 + x
            b = a + 1
            c = a + 7
            d = c + 1
            faces.extend([[a, b, d], [a, d, c]])
    mesh = trimesh.Trimesh(vertices, np.asarray(faces), process=False)
    center_x = mesh.triangles_center[:, 0]
    seen = np.full(len(mesh.faces), 4, dtype=np.uint16)
    foreground = np.where(center_x < 2.5, 4, 0).astype(np.uint16)
    background = np.where(center_x > 4.0, 4, 0).astype(np.uint16)

    selected, _, stats = select_background_region(
        mesh, seen, foreground, background, max_removed_area=0.50)
    assert stats["accepted"], stats
    assert selected[center_x > 4.0].all(), "coherent background must be removed"
    assert not selected[center_x < 2.5].any(), "subject core must be protected"
    assert stats["subject_core_retention"] == 1.0, stats

    # A single noisy background vote cannot seed a deletion.
    background[:] = 0
    background[-1] = 1
    selected, _, stats = select_background_region(
        mesh, seen, foreground, background, max_removed_area=0.50)
    assert not selected.any(), stats
    assert not stats["accepted"], stats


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


def test_poisson_depth_chooser():
    # Coarse cloud -> shallow octree (floor 7); fine cloud -> deeper, capped at
    # tier+2 and the hard RAM cap 11; degenerate spacing -> tier default.
    assert _poisson_depth_for(1 / 100, 1.0, 9) == 7
    assert _poisson_depth_for(1 / 1000, 1.0, 9) == 10
    assert _poisson_depth_for(1 / 10000, 1.0, 9) == 11    # tier+2
    assert _poisson_depth_for(1 / 100000, 1.0, 10) == 11  # hard cap
    assert _poisson_depth_for(0.0, 1.0, 9) == 9
    assert _poisson_depth_for(float("nan"), 1.0, 9) == 9


def _write_colmap_depth(path, values):
    values = np.asarray(values, dtype=np.float32)
    h, w = values.shape
    path.write_bytes(f"{w}&{h}&1&".encode("ascii") + values.T.tobytes(order="F"))


def test_depth_map_validation():
    d = Path(tempfile.mkdtemp(prefix="depthbin_"))
    try:
        good = d / "good.jpg.geometric.bin"
        bad = d / "bad.jpg.geometric.bin"
        _write_colmap_depth(good, np.linspace(1.0, 2.0, 100, dtype=np.float32).reshape(10, 10))
        _write_colmap_depth(bad, np.zeros((10, 10), dtype=np.float32))

        g = _depth_map_stats(good)
        assert g["valid_pixel_ratio"] == 1.0 and not g["degenerate"], g
        b = _depth_map_stats(bad)
        assert b["valid_pixel_ratio"] == 0.0 and b["degenerate"], b

        panel = _validate_depth_maps([good, bad])
        assert panel["depth_maps_sampled"] == 2, panel
        assert panel["sampled_valid_depth_maps"] == 1, panel
        assert panel["sampled_degenerate_depth_maps"] == 1, panel
        assert panel["depth_valid_pixel_ratio_p50"] == 0.5, panel
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stl_normalization():
    import trimesh
    job = Path(tempfile.mkdtemp(prefix="stl_"))
    try:
        ctx = Ctx(job, {"tier": "preview", "target_size_mm": 100.0})
        # A box resting on a support plane tilted 30° about x, arbitrary units.
        m = trimesh.creation.box(extents=[2.0, 1.0, 0.5])
        R = trimesh.transformations.rotation_matrix(np.radians(30), [1, 0, 0])
        m.apply_transform(R)
        n = R[:3, :3] @ np.array([0.0, 0.0, 1.0])
        jwrite(job / "metadata" / "support_plane.json",
               {"plane": [*n, -1.23], "inlier_frac": 0.5})
        stats = _print_transform(ctx, m)
        assert stats["orientation"] == "support-plane"
        assert stats["output_frame"] == "OUTPUT_NORMALIZED"
        assert stats["units"] == "normalized"
        assert stats["physical_scale_known"] is False
        assert abs(max(m.extents) - 1.0) < 1e-6, m.extents
        assert abs(m.bounds[0][2]) < 1e-6, "base must rest at z=0"
        lo, hi = m.bounds  # centered in XY
        assert abs(lo[0] + hi[0]) < 1e-6 and abs(lo[1] + hi[1]) < 1e-6
        # Rotation undone: extents are the box's own proportions again.
        assert np.allclose(sorted(m.extents), [0.25, 0.5, 1.0], atol=1e-4), m.extents
        assert m.is_watertight

        # No plane recorded -> orientation preserved, scale/base still applied.
        ctx2 = Ctx(Path(tempfile.mkdtemp(prefix="stl2_")), {"tier": "preview"})
        m2 = trimesh.creation.box(extents=[2.0, 1.0, 0.5])
        stats2 = _print_transform(ctx2, m2)
        shutil.rmtree(ctx2.job_dir, ignore_errors=True)
        assert stats2["orientation"] == "as-scanned"
        assert abs(max(m2.extents) - 1.0) < 1e-6
    finally:
        shutil.rmtree(job, ignore_errors=True)


def test_stl_repair_ladder():
    import trimesh
    job = Path(tempfile.mkdtemp(prefix="ladder_"))
    try:
        ctx = Ctx(job, {"tier": "preview"})
        # Export mesh with a hole punched in it: the gate must seal, normalize,
        # and report that physical checks are disabled without known scale.
        m = trimesh.creation.icosphere(subdivisions=3)
        m.update_faces(~np.isin(np.arange(len(m.faces)), [0, 1, 2]))
        assert not m.is_watertight
        m.export(ctx.d("mesh") / "export.ply")
        exports = ctx.d("exports")
        sealed, report = _export_stl(ctx, exports)
        assert sealed is not None and (exports / "model_normalized.stl").exists(), report
        assert report["watertight"] and report["winding_consistent"], report
        assert report["components"] == 1
        assert report["self_intersecting"] is False, report
        assert report["stl_file"] == "model_normalized.stl"
        assert report["physical_scale_known"] is False
        assert "minimum_wall_mm" in report["disabled_physical_checks"]
        assert abs(max(sealed.extents) - 1.0) < 1e-6
    finally:
        shutil.rmtree(job, ignore_errors=True)


def test_mesh_quality_metrics():
    import trimesh
    from mesh_metrics import mesh_quality

    # Clean icosphere: watertight, one component, no defects of any kind.
    m = trimesh.creation.icosphere(subdivisions=3)
    q = mesh_quality(m, check_self_intersections=True)
    assert q["watertight"] and q["winding_consistent"], q
    assert q["components"] == 1 and q["boundary_loops"] == 0, q
    assert q["nonmanifold_edges"] == 0 and q["degenerate_faces"] == 0, q
    assert q["self_intersecting_pairs"] == 0 and q["self_intersect_check"] == "exact", q
    assert q["min_angle_deg_p05"] > 20, q  # icosphere triangles are near-equilateral

    # Punch two separated holes: two boundary loops, boundary edges, not watertight.
    holed = m.copy()
    far = np.argmin(m.triangles_center @ m.triangles_center[0])  # opposite side
    holed.update_faces(~np.isin(np.arange(len(m.faces)), [0, int(far)]))
    q = mesh_quality(holed)
    assert not q["watertight"] and q["boundary_loops"] == 2, q
    assert q["boundary_edges"] == 6, q  # two triangular holes

    # A fin sharing one edge with a surface face: a non-manifold edge (3 faces).
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 1.0]])
    f = np.array([[0, 1, 2], [1, 3, 2], [1, 2, 4]])  # edge (1,2) borne by all three
    q = mesh_quality(trimesh.Trimesh(v, f, process=False))
    assert q["nonmanifold_edges"] == 1, q

    # Two interpenetrating spheres in one mesh: self-intersections detected.
    a = trimesh.creation.icosphere(subdivisions=3)
    b = trimesh.creation.icosphere(subdivisions=3)
    b.apply_translation([1.0, 0, 0])  # radius 1 each -> deep overlap
    both = trimesh.util.concatenate([a, b])
    q = mesh_quality(both, check_self_intersections=True)
    assert q["self_intersecting_pairs"] > 0, q


def test_base_planarity():
    import trimesh
    from mesh_metrics import base_planarity

    # Box resting on z=0: the bottom band is perfectly planar.
    m = trimesh.creation.box(extents=[2.0, 1.0, 0.5])
    m.apply_translation([0, 0, 0.25])  # base at z=0
    flat = base_planarity(m, [0.0, 0.0, 1.0, 0.0])
    assert flat is not None and flat < 1e-6, flat

    # Ragged base: jitter the bottom vertices along z — planarity must read it.
    ragged = m.copy()
    v = ragged.vertices.copy()
    bottom = v[:, 2] < 1e-9
    v[bottom, 2] += np.random.default_rng(0).uniform(0, 0.02, bottom.sum())
    ragged.vertices = v
    rough = base_planarity(ragged, [0.0, 0.0, 1.0, 0.0])
    assert rough is not None and rough > flat + 0.5, (flat, rough)


def test_texture_coverage():
    from mesh_metrics import texture_coverage

    # Two UV-mapped quads with no shared vertices = two charts, full coverage.
    obj = "\n".join([
        "v 0 0 0", "v 1 0 0", "v 1 1 0", "v 0 1 0",
        "vt 0 0", "vt 0.5 0", "vt 0.5 0.5", "vt 0 0.5",
        "f 1/1 2/2 3/3", "f 1/1 3/3 4/4",
        "v 2 0 0", "v 3 0 0", "v 3 1 0", "v 2 1 0",
        "vt 0.6 0.6", "vt 1 0.6", "vt 1 1", "vt 0.6 1",
        "f 5/5 6/6 7/7", "f 5/5 7/7 8/8", ""])
    d = Path(tempfile.mkdtemp(prefix="texcov_"))
    try:
        p = d / "textured.obj"
        p.write_text(obj)
        cov = texture_coverage(p)
        assert cov["textured_face_ratio"] == 1.0, cov
        assert cov["patches"] == 2, cov
        assert 0 < cov["uv_area_fraction"] <= 1.5, cov
        assert cov["largest_patch_face_frac"] == 0.5, cov
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for fn in (test_happy_path, test_relative_floor_capped_at_absolute_sharp,
               test_e201_blur_reject, test_phash_dedup_and_e202,
               test_cap_thinning, test_clip_hi_rejected, test_reference_scores,
               test_score_v2_sees_mesh_and_texture_quality,
               test_phase2_profiles_are_default_safe_and_recorded,
               test_drop_small_patches, test_post_mesh_background_region_selection,
               test_adaptive_export_target,
               test_detail_transfer, test_coherence_gate, test_poisson_depth_chooser,
               test_depth_map_validation, test_stl_normalization, test_stl_repair_ladder,
               test_mesh_quality_metrics, test_base_planarity, test_texture_coverage):
        fn()
        print(f"ok  {fn.__name__}")
    print("all gate tests passed")
