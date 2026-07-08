"""Run Phase 2 product-tier experiments unattended.

Designed for the WSL worker venv:

  ~/photo3d-pipeline/.venv/bin/python eval/phase2_batch.py

The runner uses product-quality references from eval/references.json, ensures
missing baselines first, then runs one experiment at a time. A failed or timed
out job is recorded and the batch continues. Results land in eval/results/.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from _common import REPO, chamfer_permille, default_python, load_job_metrics, load_references


DEFAULT_EXPERIMENTS = [
    {"name": "legacy_default", "dense_profile": "default"},
    {"name": "patchmatch_strict", "dense_profile": "patchmatch_strict"},
    {"name": "base_cap_auto", "base_cap": "auto"},
]

SLOW_EXPERIMENTS = [
    {"name": "patchmatch_detail", "dense_profile": "patchmatch_detail"},
]

KEY_METRICS = [
    "score",
    "RunSfM.registration_rate",
    "RunSfM.registered",
    "RunSfM.n_models",
    "RunSfM.chosen_model_share",
    "RunBundleAdjustment.mean_reprojection_error_px",
    "RunDenseReconstruction.depth_valid_pixel_ratio_p05",
    "FuseDepthMaps.points",
    "GenerateMesh.tris",
    "GenerateMesh.object_point_fraction",
    "RemoveArtifacts.tris",
    "RemoveArtifacts.support_plane_found",
    "FillHoles.mesh_quality.watertight",
    "FillHoles.mesh_quality.wave_amp_permille_diag",
    "DecimateMesh.mesh_cloud_fidelity_p95_frac",
    "DecimateMesh.mesh_quality.self_intersecting_pairs",
    "GenerateTextures.coverage.textured_face_ratio",
    "GenerateTextures.coverage.uv_area_fraction",
    "GenerateExports.printability.watertight",
    "GenerateExports.printability.winding_consistent",
    "GenerateExports.printability.mesh_quality.base_planarity_permille_diag",
    "GenerateExports.printability.mesh_quality.self_intersecting_pairs",
    "GenerateExports.printability.mesh_quality.wave_amp_permille_diag",
    "GenerateExports.printability.volume_mm3",
]


def slug(s):
    return "".join(c if c.isalnum() or c in "._-" else "-" for c in s).strip("-")


def command(input_path, job_dir, ref, profiles, python_bin):
    return [
        str(python_bin),
        str(REPO / "reconstruction_pipeline.py"),
        "--input", str(input_path),
        "--job-dir", str(job_dir),
        "--tier", ref["tier"],
        "--surface", ref.get("surface", "auto"),
        "--dense-profile", profiles.get("dense_profile", "fusion_strict"),
        "--sam2-carve-profile", profiles.get("sam2_carve_profile", "off"),
        "--base-cap", profiles.get("base_cap", "off"),
        "--coverage-selection", profiles.get("coverage_selection", "off"),
    ]


def run_pipeline_with_timeout(input_path, job_dir, ref, profiles, python_bin, timeout_s):
    env = {**os.environ}
    openmvs = "/opt/openmvs/build/bin"
    if Path(openmvs).is_dir():
        env["PATH"] = f"{openmvs}:{env.get('PATH', '')}"

    log_path = job_dir / "eval_run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = command(input_path, job_dir, ref, profiles, python_bin)
    with open(log_path, "w") as lf:
        lf.write("$ " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(Path.home() / "photo3d-pipeline"),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=os.setsid,
        )
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            lf.write(f"\nTIMEOUT after {timeout_s}s; killing process group.\n")
            lf.flush()
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return 124


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def pin_baseline(ref, job_dir, reason):
    metrics = load_job_metrics(job_dir)
    out = {
        "name": ref["name"],
        "pinned": time.strftime("%Y-%m-%d %H:%M:%S"),
        "reason": reason,
        "metrics": metrics,
    }
    dest = REPO / "eval" / "baselines" / f"{ref['name']}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    return dest


def baseline_paths(ref, jobs_root):
    return (
        REPO / "eval" / "baselines" / f"{ref['name']}.json",
        Path.home() / "photo3d-pipeline" / "jobs" / "eval" / f"regression-{ref['name']}",
    )


def ensure_baseline(ref, python_bin, timeout_s, summary):
    bpath, job_dir = baseline_paths(ref, None)
    if bpath.exists() and (job_dir / "reports" / "quality.json").exists():
        summary.append(f"- baseline `{ref['name']}`: reuse `{job_dir}`")
        return job_dir, True

    src = REPO / ref["input"]
    if not src.exists():
        summary.append(f"- baseline `{ref['name']}`: SKIP, missing input `{ref['input']}`")
        return job_dir, False

    t0 = time.time()
    rc = run_pipeline_with_timeout(src, job_dir, ref, {}, python_bin, timeout_s)
    elapsed = int(time.time() - t0)
    if rc == 0:
        pin_baseline(ref, job_dir, "phase2 batch initial pin")
        summary.append(f"- baseline `{ref['name']}`: pinned in {elapsed}s")
        return job_dir, True

    summary.append(f"- baseline `{ref['name']}`: FAIL rc={rc} after {elapsed}s")
    return job_dir, False


def load_spread(ref):
    env_path = REPO / "eval" / f"variance-{ref['name']}.json"
    env = read_json(env_path)
    if not env:
        return {}
    return {
        k: v.get("spread")
        for k, v in env.get("metric_spread", {}).items()
        if isinstance(v, dict) and "spread" in v
    }


def metric_rows(ref, baseline_job, experiment_job):
    base = load_job_metrics(baseline_job)
    got = load_job_metrics(experiment_job)
    spread = load_spread(ref)
    rows = []
    for key in KEY_METRICS:
        if key not in base and key not in got:
            continue
        a, b = base.get(key), got.get(key)
        flag = ""
        delta = None
        if isinstance(a, bool) or isinstance(b, bool):
            flag = "" if a == b else "CHANGED"
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            delta = b - a
            if key in spread and spread[key] is not None:
                flag = "SIGNIFICANT" if abs(delta) > 1.5 * max(spread[key], 1e-12) else "within-noise"
        rows.append({"metric": key, "baseline": a, "experiment": b, "delta": delta, "flag": flag})
    return rows


def format_value(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def write_compare(out_path, rows):
    width = max([len(r["metric"]) for r in rows] + [6])
    lines = [f"{'metric':<{width}}  {'baseline':>14}  {'experiment':>14}  {'delta':>12}  flag"]
    for row in rows:
        delta = "" if row["delta"] is None else f"{row['delta']:+.6g}"
        lines.append(
            f"{row['metric']:<{width}}  {format_value(row['baseline']):>14}  "
            f"{format_value(row['experiment']):>14}  {delta:>12}  {row['flag']}"
        )
    out_path.write_text("\n".join(lines) + "\n")


def copy_if_exists(src, dest):
    if src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def collect_artifacts(job_dir, dest_dir):
    copy_if_exists(job_dir / "eval_run.log", dest_dir / "run.log")
    copy_if_exists(job_dir / "reports" / "quality.json", dest_dir / "quality.json")
    copy_if_exists(job_dir / "reports" / "quality_user.json", dest_dir / "quality_user.json")
    copy_if_exists(job_dir / "reports" / "printability.json", dest_dir / "printability.json")
    copy_if_exists(job_dir / "preview" / "turntable.png", dest_dir / "turntable.png")


def save_progress(results_dir, records, summary):
    (results_dir / "results.json").write_text(json.dumps(records, indent=2))
    (results_dir / "summary.md").write_text("\n".join(summary) + "\n")


def write_chamfer(baseline_job, experiment_job, dest_dir):
    import trimesh

    mesh_a = trimesh.load(baseline_job / "mesh" / "export.ply", process=False)
    mesh_b = trimesh.load(experiment_job / "mesh" / "export.ply", process=False)
    mean, p95 = chamfer_permille(mesh_a, mesh_b)
    out = {"mean_permille": round(mean, 4), "p95_permille": round(p95, 4)}
    (dest_dir / "chamfer.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="*", help="reference names; default: product tiers only")
    ap.add_argument("--include-preview", action="store_true")
    ap.add_argument("--include-slow", action="store_true",
                    help="also run patchmatch_detail; usually too expensive for default sweeps")
    ap.add_argument("--skip-chamfer", action="store_true",
                    help="skip export mesh chamfer comparison after successful runs")
    ap.add_argument("--experiments", nargs="*", help="override experiment names")
    ap.add_argument("--timeout-hours", type=float, default=4.0)
    ap.add_argument("--python", default=str(default_python()))
    ap.add_argument("--results-root", default=str(REPO / "eval" / "results"))
    ap.add_argument("--jobs-root", default=str(Path.home() / "photo3d-pipeline" / "jobs" / "eval"))
    args = ap.parse_args()

    refs = load_references()
    if not args.include_preview:
        refs = [r for r in refs if r["tier"] != "preview"]
    if args.refs:
        wanted = set(args.refs)
        refs = [r for r in refs if r["name"] in wanted]
    if not refs:
        raise SystemExit("no references selected")

    experiments = list(DEFAULT_EXPERIMENTS)
    if args.include_slow:
        experiments += SLOW_EXPERIMENTS
    if args.experiments:
        by_name = {e["name"]: e for e in DEFAULT_EXPERIMENTS + SLOW_EXPERIMENTS}
        missing = [name for name in args.experiments if name not in by_name]
        if missing:
            raise SystemExit(f"unknown experiment(s): {', '.join(missing)}")
        experiments = [by_name[name] for name in args.experiments]

    timeout_s = int(args.timeout_hours * 3600)
    run_id = time.strftime("phase2-%Y%m%d-%H%M%S")
    results_dir = Path(args.results_root) / run_id
    jobs_root = Path(args.jobs_root) / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    jobs_root.mkdir(parents=True, exist_ok=True)

    summary = [
        f"# Phase 2 Batch {run_id}",
        "",
        f"- timeout per job: {timeout_s}s",
        f"- chamfer: {'off' if args.skip_chamfer else 'on'}",
        f"- jobs root: `{jobs_root}`",
        f"- results root: `{results_dir}`",
        "",
        "## Baselines",
    ]
    records = {"run_id": run_id, "results_dir": str(results_dir), "jobs_root": str(jobs_root), "runs": []}
    save_progress(results_dir, records, summary)

    baseline_jobs = {}
    for ref in refs:
        summary.append(f"- baseline `{ref['name']}`: CHECK/RUNNING")
        save_progress(results_dir, records, summary)
        job_dir, ok = ensure_baseline(ref, Path(args.python), timeout_s, summary)
        if ok:
            baseline_jobs[ref["name"]] = job_dir
        save_progress(results_dir, records, summary)

    summary += ["", "## Experiments"]
    for ref in refs:
        if ref["name"] not in baseline_jobs:
            summary.append(f"- `{ref['name']}`: SKIP experiments; baseline unavailable")
            continue
        src = REPO / ref["input"]
        if not src.exists():
            summary.append(f"- `{ref['name']}`: SKIP experiments; input missing")
            continue
        for exp in experiments:
            profiles = {
                "dense_profile": exp.get("dense_profile", "fusion_strict"),
                "sam2_carve_profile": exp.get("sam2_carve_profile", "off"),
                "base_cap": exp.get("base_cap", "off"),
                "coverage_selection": exp.get("coverage_selection", "off"),
            }
            label = f"{ref['name']}-{exp['name']}"
            job_dir = jobs_root / slug(label)
            result_dir = results_dir / slug(label)
            result = {
                "reference": ref["name"],
                "experiment": exp["name"],
                "profiles": profiles,
                "job_dir": str(job_dir),
                "result_dir": str(result_dir),
                "status": "running",
            }
            records["runs"].append(result)
            summary.append(f"- `{label}`: RUNNING -> `{job_dir}`")
            save_progress(results_dir, records, summary)

            t0 = time.time()
            rc = run_pipeline_with_timeout(src, job_dir, ref, profiles, Path(args.python), timeout_s)
            elapsed = int(time.time() - t0)
            result["returncode"] = rc
            result["elapsed_s"] = elapsed
            result_dir.mkdir(parents=True, exist_ok=True)
            collect_artifacts(job_dir, result_dir)
            if rc == 0:
                result["status"] = "passed"
                try:
                    rows = metric_rows(ref, baseline_jobs[ref["name"]], job_dir)
                    write_compare(result_dir / "compare_key_metrics.txt", rows)
                    result["key_metrics"] = rows
                    chamfer = None
                    if not args.skip_chamfer:
                        chamfer = write_chamfer(baseline_jobs[ref["name"]], job_dir, result_dir)
                        result["chamfer"] = chamfer
                    chamfer_txt = "" if chamfer is None else (
                        f", chamfer p95 {chamfer['p95_permille']}"
                    )
                    summary.append(f"- `{label}`: PASS in {elapsed}s{chamfer_txt} -> `{result_dir}`")
                except Exception as exc:  # keep batch moving; log analysis failure.
                    result["analysis_error"] = str(exc)
                    summary.append(f"- `{label}`: PASS in {elapsed}s, compare failed: {exc}")
            else:
                result["status"] = "failed"
                summary.append(f"- `{label}`: FAIL rc={rc} after {elapsed}s -> `{result_dir}`")
            save_progress(results_dir, records, summary)

    save_progress(results_dir, records, summary)
    print(f"results: {results_dir}")
    print(f"summary: {results_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
