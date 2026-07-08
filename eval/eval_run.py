"""Variance characterization (audit Phase 0.3): run one reference input N times
and measure the run-to-run spread of every recorded metric plus inter-run
chamfer between export meshes. The resulting envelope defines what counts as
"significant" for every A/B comparison the roadmap makes — the same input has
already produced 15,610 vs 17,749 sparse points across runs, so a single A/B
run proves nothing without this.

Run inside WSL (needs colmap/ffmpeg/GPU + the pipeline venv), all runs in one
invocation so the VM can't idle-suspend between them:
  ~/photo3d-pipeline/.venv/bin/python eval/eval_run.py \
      --input IMG_1901.MOV --name phoenix-print --tier print -n 3

Writes eval/variance-{name}.json and leaves the job dirs in place for eval_compare.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from _common import REPO, chamfer_permille, default_python, load_job_metrics, run_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="reference capture (repo-relative or absolute)")
    ap.add_argument("--name", required=True, help="envelope name, e.g. phoenix-preview")
    ap.add_argument("--tier", default="preview")
    ap.add_argument("--surface", default="auto")
    ap.add_argument("--dense-profile", default="fusion_strict")
    ap.add_argument("--sam2-carve-profile", default="off")
    ap.add_argument("--base-cap", default="off")
    ap.add_argument("--coverage-selection", default="off")
    ap.add_argument("-n", "--runs", type=int, default=3)
    ap.add_argument("--jobs-root", default=str(Path.home() / "photo3d-pipeline" / "jobs" / "eval"))
    ap.add_argument("--python", default=str(default_python()))
    a = ap.parse_args()

    src = Path(a.input) if Path(a.input).is_absolute() else REPO / a.input
    if not src.exists():
        raise SystemExit(f"input not found: {src}")

    job_dirs = []
    for i in range(a.runs):
        jd = Path(a.jobs_root) / f"{a.name}-r{i}"
        t0 = time.time()
        print(f"== run {i + 1}/{a.runs} -> {jd}")
        rc = run_pipeline(src, jd, a.tier, a.surface, Path(a.python), jd / "eval_run.log",
                          dense_profile=a.dense_profile,
                          sam2_carve_profile=a.sam2_carve_profile,
                          base_cap=a.base_cap,
                          coverage_selection=a.coverage_selection)
        print(f"   rc={rc} in {time.time() - t0:.0f}s")
        if rc != 0:
            raise SystemExit(f"run {i} failed — see {jd / 'eval_run.log'}")
        job_dirs.append(jd)

    per_run = [load_job_metrics(jd) for jd in job_dirs]
    keys = sorted(set.intersection(*(set(m) for m in per_run)))
    spread = {}
    for k in keys:
        vals = [m[k] for m in per_run]
        if isinstance(vals[0], bool):
            spread[k] = {"values": vals, "stable": len(set(vals)) == 1}
        else:
            spread[k] = {"mean": float(np.mean(vals)), "min": min(vals), "max": max(vals),
                         "spread": float(max(vals) - min(vals)),
                         "spread_rel": float((max(vals) - min(vals)) / abs(np.mean(vals)))
                         if np.mean(vals) else 0.0}

    import trimesh
    chamfers = []
    for ia, ib in itertools.combinations(range(len(job_dirs)), 2):
        ma = trimesh.load(job_dirs[ia] / "mesh" / "export.ply", process=False)
        mb = trimesh.load(job_dirs[ib] / "mesh" / "export.ply", process=False)
        mean, p95 = chamfer_permille(ma, mb)
        chamfers.append({"pair": [ia, ib], "mean_permille": round(mean, 4),
                         "p95_permille": round(p95, 4)})
        print(f"   chamfer r{ia}<->r{ib}: mean {mean:.3f}, p95 {p95:.3f} (permille of diag)")

    out = {"name": a.name, "input": str(a.input), "tier": a.tier, "runs": a.runs,
           "profiles": {"dense_profile": a.dense_profile,
                        "sam2_carve_profile": a.sam2_carve_profile,
                        "base_cap": a.base_cap,
                        "coverage_selection": a.coverage_selection},
           "job_dirs": [str(j) for j in job_dirs], "metric_spread": spread,
           "inter_run_chamfer": chamfers,
           "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    dest = REPO / "eval" / f"variance-{a.name}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"== envelope written: {dest}")


if __name__ == "__main__":
    main()
