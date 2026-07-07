"""A/B comparison (audit Phase 0.4): metric deltas between two finished job
dirs, flagged for significance against a variance envelope from eval_run.py.
This is the tool every roadmap change (PatchMatch tuning, carving re-measure,
RefineMesh, base capping) is judged with — a delta inside the envelope is
noise, not a win.

  ~/photo3d-pipeline/.venv/bin/python eval/eval_compare.py JOB_A JOB_B \
      [--envelope eval/variance-phoenix-preview.json] [--chamfer]
"""
import argparse
import json
from pathlib import Path

from _common import chamfer_permille, load_job_metrics

# |delta| must exceed this multiple of the observed run-to-run spread to count.
SIGNIFICANCE = 1.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_a")
    ap.add_argument("job_b")
    ap.add_argument("--envelope", help="variance-*.json from eval_run.py")
    ap.add_argument("--chamfer", action="store_true",
                    help="also align + chamfer the two export meshes")
    a = ap.parse_args()

    ma, mb = load_job_metrics(Path(a.job_a)), load_job_metrics(Path(a.job_b))
    spread = {}
    if a.envelope:
        env = json.loads(Path(a.envelope).read_text())
        spread = {k: v.get("spread") for k, v in env["metric_spread"].items()
                  if isinstance(v, dict) and "spread" in v}

    rows = []
    for k in sorted(set(ma) | set(mb)):
        va, vb = ma.get(k), mb.get(k)
        if va is None or vb is None:
            rows.append((k, va, vb, None, "one-sided"))
            continue
        if isinstance(va, bool) or isinstance(vb, bool):
            rows.append((k, va, vb, None, "" if va == vb else "CHANGED"))
            continue
        delta = vb - va
        flag = ""
        if k in spread and spread[k] is not None:
            flag = "SIGNIFICANT" if abs(delta) > SIGNIFICANCE * max(spread[k], 1e-12) \
                else "within-noise"
        rows.append((k, va, vb, delta, flag))

    w = max(len(r[0]) for r in rows)
    print(f"{'metric':<{w}}  {'A':>14}  {'B':>14}  {'delta':>12}  flag")
    for k, va, vb, delta, flag in rows:
        if delta is not None and delta == 0 and not flag:
            continue  # identical and unflagged: noise-free lines add nothing
        fmt = lambda v: f"{v:>14.6g}" if isinstance(v, float) else f"{str(v):>14}"
        d = f"{delta:>+12.6g}" if isinstance(delta, float) else f"{'':>12}"
        print(f"{k:<{w}}  {fmt(va)}  {fmt(vb)}  {d}  {flag}")

    if a.chamfer:
        import trimesh
        mesh_a = trimesh.load(Path(a.job_a) / "mesh" / "export.ply", process=False)
        mesh_b = trimesh.load(Path(a.job_b) / "mesh" / "export.ply", process=False)
        mean, p95 = chamfer_permille(mesh_a, mesh_b)
        print(f"\nexport-mesh chamfer A<->B: mean {mean:.3f}, p95 {p95:.3f} (permille of diag)")


if __name__ == "__main__":
    main()
