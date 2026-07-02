"""Gate-logic regression tests — the free, local slice of the spec §15 regression set.

Exercises the pure-Python decision logic that every paid GPU run depends on:
frame-selection gates (E201/E202, dedup, cap), the §11 composite score against
the two real reference jobs (phoenix 91, sneaker 100), and the small-patch
carve guard. No Modal, no GPU, no COLMAP.

Run: python test_gates.py   (needs numpy, pillow, imagehash, scipy, trimesh)
"""
import json
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from reconstruction_pipeline import (
    Ctx, StageError, _drop_small_patches, generate_quality_report, select_best_frames,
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


if __name__ == "__main__":
    for fn in (test_happy_path, test_relative_floor_keeps_sharpest_65pct,
               test_e201_blur_reject, test_phash_dedup_and_e202,
               test_cap_thinning, test_clip_hi_rejected, test_reference_scores,
               test_drop_small_patches):
        fn()
        print(f"ok  {fn.__name__}")
    print("all gate tests passed")
