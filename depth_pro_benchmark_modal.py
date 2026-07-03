"""Modal runner for the Apple Depth Pro phoenix benchmark.

This keeps the Track-C Depth Pro experiment out of the production reconstruction
pipeline. It mounts the existing photo3d-jobs volume, runs
experiments/detail-recovery/bench_depth_pro_phoenix.py on an L4 GPU, and returns
only the small benchmark artifacts plus the displaced STLs.

Run:
  modal run depth_pro_benchmark_modal.py --job-id phoenix01

Optional:
  modal run depth_pro_benchmark_modal.py --job-id phoenix01 --counts 10,50,100 --precision fp16
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import modal


app = modal.App("depth-pro-phoenix-benchmark")
volume = modal.Volume.from_name("photo3d-jobs", create_if_missing=False)

DEPTH_PRO_CKPT_URL = "https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "numpy<2",
        "pillow",
        "pillow-heif",
        "scipy",
        "matplotlib",
        "trimesh",
        "open3d==0.18.0",
        "pycolmap",
        "torch",
        "torchvision",
        "timm",
        "git+https://github.com/apple/ml-depth-pro.git",
    )
    .add_local_file(
        "experiments/detail-recovery/bench_depth_pro_phoenix.py",
        "/root/bench_depth_pro_phoenix.py",
    )
)


def _ensure_checkpoint() -> Path:
    ckpt = Path("/data/depth_pro/checkpoints/depth_pro.pt")
    if ckpt.exists() and ckpt.stat().st_size > 1_000_000_000:
        return ckpt
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".pt.tmp")
    print(f"Downloading Depth Pro checkpoint to {ckpt} ...", flush=True)
    urllib.request.urlretrieve(DEPTH_PRO_CKPT_URL, tmp)
    tmp.replace(ckpt)
    volume.commit()
    return ckpt


@app.function(
    image=image,
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=4 * 3600,
    volumes={"/data": volume},
)
def run_depthpro_benchmark(job_id: str, counts: list[int], precision: str, plots: int) -> dict:
    job_dir = Path("/data/jobs") / job_id
    if not job_dir.exists():
        raise FileNotFoundError(f"Missing Modal job dir: {job_dir}")
    for rel in (
        "dense/workspace/images",
        "dense/workspace/sparse",
        "mesh/object_highpoly.ply",
        "mesh/export.ply",
    ):
        p = job_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    ckpt = _ensure_checkpoint()
    out_dir = job_dir / "depth-pro-benchmark"
    cmd = [
        sys.executable,
        "/root/bench_depth_pro_phoenix.py",
        "run",
        "--job-dir",
        str(job_dir),
        "--checkpoint",
        str(ckpt),
        "--out-dir",
        str(out_dir),
        "--counts",
        *[str(c) for c in counts],
        "--device",
        "cuda",
        "--precision",
        precision,
        "--plots",
        str(plots),
    ]
    print("$ " + " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(cmd, check=True, env=env)
    volume.commit()

    files: dict[str, bytes] = {}
    keep_suffixes = {".json", ".csv", ".stl", ".png"}
    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.suffix.lower() in keep_suffixes:
            # Skip crops/prediction internals; keep summaries, benchmark JSONs,
            # residual plots, and displaced STL outputs.
            rel = f.relative_to(out_dir)
            if "crops" in rel.parts or "pred_depthpro" in rel.parts:
                continue
            files[str(rel)] = f.read_bytes()
    summary = json.loads((out_dir / "summary.json").read_text())
    return {
        "job_id": job_id,
        "remote_out_dir": str(out_dir),
        "summary": summary,
        "files": files,
    }


def _parse_counts(counts: str) -> list[int]:
    vals = []
    for part in counts.replace(" ", ",").split(","):
        part = part.strip()
        if part:
            vals.append(int(part))
    if not vals:
        raise ValueError("counts cannot be empty")
    return vals


@app.local_entrypoint()
def main(job_id: str = "phoenix01", counts: str = "10,50,100",
         precision: str = "fp16", plots: int = 3):
    counts_list = _parse_counts(counts)
    result = run_depthpro_benchmark.remote(job_id, counts_list, precision, plots)

    out_dir = Path("outputs") / f"{job_id}-depth-pro-benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel, blob in result["files"].items():
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)

    print("\nDepth Pro benchmark complete")
    print(f"Remote output: {result['remote_out_dir']}")
    print(f"Local output:  {out_dir}")
    for row in result["summary"]:
        print(
            f"  {row['requested_frames']:>3} frames: "
            f"analyzed={row.get('frames_analyzed')} "
            f"displaced={row.get('displaced_frac', 0):.1%} "
            f"reject={row.get('vote_reject_frac', 0):.1%} "
            f"offset_rms={row.get('offset_rms_permille_diag', 0):.2f}pm "
            f"watertight={row.get('watertight')}"
        )
