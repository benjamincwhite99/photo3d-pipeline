"""Shared helpers for the eval harness (2026-07-07 audit, Phase 0.3/0.4).

Runs under the pipeline venv (~/photo3d-pipeline/.venv) so trimesh/scipy/open3d
are available. Metric access is by flattened dot-key into quality.json's
"metrics" block, e.g. "RunSfM.sparse_points" or
"FillHoles.mesh_quality.wave_amp_permille_diag".
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def flatten(d, prefix=""):
    """quality.json metrics -> {dot.key: numeric-or-bool leaf}. Strings/lists
    are skipped: the harness compares numbers, humans compare the rest."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        elif isinstance(v, bool):
            out[key] = v
        elif isinstance(v, (int, float)) and np.isfinite(v):
            out[key] = float(v)
    return out


def load_job_metrics(job_dir: Path) -> dict:
    q = json.loads((Path(job_dir) / "reports" / "quality.json").read_text())
    out = flatten(q.get("metrics", {}))
    out["score"] = float(q["score"])
    return out


def _canonical(m):
    """Center + unit-diag: removes the per-run gauge scale/translation before
    alignment. Rotation is ICP's job."""
    m = m.copy()
    m.apply_translation(-m.centroid)
    m.apply_scale(1.0 / max(float(np.linalg.norm(m.extents)), 1e-12))
    return m


def chamfer_permille(mesh_a, mesh_b, n=60_000, seed=0):
    """Symmetric chamfer distance between two export meshes of the *same
    capture* from independent runs, in per-mille of unit bbox diag. COLMAP's
    gauge (scale/rotation/translation) is arbitrary per run, so meshes are
    canonicalized then ICP-aligned from the best of the four PCA sign
    hypotheses before sampling. Returns (mean, p95)."""
    import trimesh
    from scipy.spatial import cKDTree

    a, b = _canonical(mesh_a), _canonical(mesh_b)
    pa, _ = trimesh.sample.sample_surface(a, n, seed=seed)
    pb, _ = trimesh.sample.sample_surface(b, n, seed=seed)
    tree_b = cKDTree(pb)

    # PCA axes with the 4 proper-rotation sign combinations as ICP starts.
    def pca_rot(pts):
        _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        return vt

    ra, rb = pca_rot(pa), pca_rot(pb)
    best = None
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        s = np.diag([sx, sy, sx * sy])  # det=+1: rotation, never a reflection
        R = rb.T @ s @ ra
        cost = tree_b.query((pa @ R.T)[::20])[0].mean()
        if best is None or cost < best[0]:
            best = (cost, R)
    T = np.eye(4)
    T[:3, :3] = best[1]
    matrix, _, _ = trimesh.registration.icp(pa, pb, initial=T, max_iterations=30)
    pa_al = trimesh.transformations.transform_points(pa, matrix)

    d_ab = tree_b.query(pa_al)[0]
    d_ba = cKDTree(pa_al).query(pb)[0]
    d = np.concatenate([d_ab, d_ba])
    return float(d.mean() * 1000), float(np.quantile(d, 0.95) * 1000)


def run_pipeline(input_path: Path, job_dir: Path, tier: str, surface: str,
                 python_bin: Path, log_path: Path, dense_profile="fusion_strict",
                 sam2_carve_profile="off", base_cap="off",
                 coverage_selection="off") -> int:
    """Invoke the pipeline exactly the way gui/server.py does: fresh
    subprocess, script from this repo, jobs/env under ~/photo3d-pipeline."""
    import os
    import subprocess
    env = {**os.environ}
    openmvs = "/opt/openmvs/build/bin"
    if Path(openmvs).is_dir():
        env["PATH"] = f"{openmvs}:{env.get('PATH', '')}"
    cmd = [str(python_bin), str(REPO / "reconstruction_pipeline.py"),
           "--input", str(input_path), "--job-dir", str(job_dir),
           "--tier", tier, "--surface", surface,
           "--dense-profile", dense_profile,
           "--sam2-carve-profile", sam2_carve_profile,
           "--base-cap", base_cap,
           "--coverage-selection", coverage_selection]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as lf:
        return subprocess.run(cmd, cwd=str(Path.home() / "photo3d-pipeline"),
                              stdout=lf, stderr=subprocess.STDOUT, env=env).returncode


def default_python() -> Path:
    import sys
    venv = Path.home() / "photo3d-pipeline" / ".venv" / "bin" / "python"
    return venv if venv.exists() else Path(sys.executable)


def load_references() -> list:
    return json.loads((REPO / "eval" / "references.json").read_text())["references"]
