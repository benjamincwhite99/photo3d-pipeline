"""End-to-end regression gate (audit Phase 0.4): run every reference capture in
eval/references.json, compare recorded metrics against the pinned baseline with
envelope-derived tolerances, exit non-zero on any regression. This is the outer
loop; test_gates.py stays the fast synthetic inner loop.

  ~/photo3d-pipeline/.venv/bin/python eval/eval_regression.py [--only NAME]
  ~/photo3d-pipeline/.venv/bin/python eval/eval_regression.py --only NAME \
      --pin-from-variance --reason "Initial baseline from 3-run envelope"
  ~/photo3d-pipeline/.venv/bin/python eval/eval_regression.py --rebaseline \
      --reason "PatchMatch profile v2 landed (eval_compare showed +X fidelity)"

Rebaselining requires --reason on purpose: a baseline moves only when a human
signs off that the change was intentional, never to make a red run green.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from _common import REPO, default_python, load_job_metrics, load_references, run_pipeline

BASELINES = REPO / "eval" / "baselines"

# Fallback relative tolerance when no variance envelope exists for a reference.
# Deliberately loose — the envelope from eval_run.py is the real authority.
DEFAULT_REL_TOL = 0.10
SCORE_ABS_TOL = 2  # section 11 score is integer-rounded; +-2 is one metric wobble
ENVELOPE_MULT = 1.5


def metrics_from_variance(env):
    metrics = {}
    for key, value in env["metric_spread"].items():
        if not isinstance(value, dict):
            continue
        if "mean" in value:
            metrics[key] = value["mean"]
        elif value.get("stable") and value.get("values"):
            first = value["values"][0]
            if isinstance(first, bool):
                metrics[key] = first
    return metrics


def tolerance_for(key, baseline_val, spread):
    if key == "score":
        return SCORE_ABS_TOL
    if key in spread and spread[key] is not None:
        return max(ENVELOPE_MULT * spread[key], 0.02 * abs(baseline_val))
    return DEFAULT_REL_TOL * abs(baseline_val) if baseline_val else 1e-9


def check(name, metrics, baseline, spread):
    failures = []
    for k, base_v in baseline["metrics"].items():
        got = metrics.get(k)
        if got is None:
            failures.append(f"{k}: missing (baseline {base_v})")
        elif isinstance(base_v, bool):
            if got != base_v:
                failures.append(f"{k}: {got} (baseline {base_v})")
        elif abs(got - base_v) > tolerance_for(k, base_v, spread):
            failures.append(f"{k}: {got:.6g} vs baseline {base_v:.6g} "
                            f"(tol {tolerance_for(k, base_v, spread):.4g})")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="run a single reference by name")
    ap.add_argument("--rebaseline", action="store_true")
    ap.add_argument("--pin-from-variance", action="store_true",
                    help="pin/rebaseline from eval/variance-NAME.json instead of running the pipeline")
    ap.add_argument("--reason", help="required with --rebaseline")
    ap.add_argument("--jobs-root", default=str(Path.home() / "photo3d-pipeline" / "jobs" / "eval"))
    ap.add_argument("--python", default=str(default_python()))
    ap.add_argument("--dense-profile", default="fusion_strict")
    ap.add_argument("--sam2-carve-profile", default="off")
    ap.add_argument("--base-cap", default="off")
    ap.add_argument("--coverage-selection", default="off")
    a = ap.parse_args()
    if a.rebaseline and not a.reason:
        ap.error("--rebaseline requires --reason (who/why the baseline moved)")

    refs = [r for r in load_references() if not a.only or r["name"] == a.only]
    if not refs:
        raise SystemExit(f"no reference named {a.only!r} in eval/references.json")

    failed = False
    for ref in refs:
        name = ref["name"]
        src = REPO / ref["input"]
        bpath = BASELINES / f"{name}.json"

        if a.pin_from_variance:
            env_path = REPO / "eval" / f"variance-{name}.json"
            if not env_path.exists():
                print(f"== {name}: FAIL (missing {env_path})")
                failed = True
                continue
            if bpath.exists() and not a.rebaseline:
                print(f"== {name}: SKIP (baseline exists; use --rebaseline --reason to replace)")
                continue
            env = json.loads(env_path.read_text())
            metrics = metrics_from_variance(env)
            if "score" not in metrics:
                print(f"== {name}: FAIL ({env_path} does not contain score mean)")
                failed = True
                continue
            action = "rebaselined" if bpath.exists() else "pinned (from variance)"
            bpath.parent.mkdir(parents=True, exist_ok=True)
            bpath.write_text(json.dumps(
                {"name": name, "pinned": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "reason": a.reason or "initial pin from variance envelope",
                 "metrics": metrics}, indent=2))
            print(f"== {name}: {action}: {bpath}")
            continue

        if not src.exists():
            print(f"== {name}: SKIP (input {ref['input']} not present)")
            continue
        jd = Path(a.jobs_root) / f"regression-{name}"
        print(f"== {name}: running {ref['input']} tier={ref['tier']} -> {jd}")
        t0 = time.time()
        rc = run_pipeline(src, jd, ref["tier"], ref.get("surface", "auto"),
                          Path(a.python), jd / "eval_run.log",
                          dense_profile=a.dense_profile,
                          sam2_carve_profile=a.sam2_carve_profile,
                          base_cap=a.base_cap,
                          coverage_selection=a.coverage_selection)
        print(f"   rc={rc} in {time.time() - t0:.0f}s")
        if rc != 0:
            print(f"   FAIL: pipeline exited {rc} — see {jd / 'eval_run.log'}")
            failed = True
            continue
        metrics = load_job_metrics(jd)

        if a.rebaseline or not bpath.exists():
            action = "rebaselined" if bpath.exists() else "pinned (first baseline)"
            bpath.parent.mkdir(parents=True, exist_ok=True)
            bpath.write_text(json.dumps(
                {"name": name, "pinned": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "reason": a.reason or "initial pin", "metrics": metrics}, indent=2))
            print(f"   {action}: {bpath}")
            continue

        baseline = json.loads(bpath.read_text())
        env_path = REPO / "eval" / f"variance-{name}.json"
        spread = {}
        if env_path.exists():
            env = json.loads(env_path.read_text())
            spread = {k: v.get("spread") for k, v in env["metric_spread"].items()
                      if isinstance(v, dict)}
        failures = check(name, metrics, baseline, spread)
        if failures:
            failed = True
            print(f"   FAIL ({len(failures)} metric(s) outside tolerance):")
            for f in failures:
                print(f"     {f}")
        else:
            print(f"   PASS ({len(baseline['metrics'])} metrics within tolerance, "
                  f"score {metrics['score']:.0f})")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
