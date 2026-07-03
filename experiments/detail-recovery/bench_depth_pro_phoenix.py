"""Benchmark Apple Depth Pro on the phoenix detail-recovery rig.

This is an offline Track-C experiment, not a production pipeline stage. It keeps
the same discipline as DETAIL-RECOVERY-EXPERIMENT.md:

  1. Crop posed phoenix frames to the object.
  2. Run Apple Depth Pro on those crops and save inverse-depth .npy predictions.
  3. Align each prediction to the trusted mesh depth, high-pass the residual, and
     fuse per-vertex offsets with the same conservative multi-view vote used by
     stage2_demo_displace.py.

The default run benchmarks 10, 50, and 100 evenly-spaced frames.

Setup, once:

  git clone https://github.com/apple/ml-depth-pro.git ../ml-depth-pro
  python -m pip install -e ../ml-depth-pro
  (cd ../ml-depth-pro && source get_pretrained_models.sh)

Run:

  python experiments/detail-recovery/bench_depth_pro_phoenix.py run \
    --job-dir jobs/phoenix01 \
    --depth-pro-repo ../ml-depth-pro \
    --out-dir experiments/detail-recovery/out/depth-pro-phoenix

Expected job layout:
  dense/workspace/{images,sparse}
  mesh/object_highpoly.ply
  mesh/export.ply

Outputs:
  n010|n050|n100/benchmark.json
  n010|n050|n100/depthpro_displaced.stl
  summary.json and summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class JobPaths:
    job_dir: Path
    sparse_dir: Path
    images_dir: Path
    highpoly_mesh: Path
    export_mesh: Path


def _log(msg: str) -> None:
    print(msg, flush=True)


def _existing(label: str, path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"Missing {label}: {path}")
    return path


def _default_job_paths(args: argparse.Namespace) -> JobPaths:
    job_dir = _existing("job dir", Path(args.job_dir).expanduser())
    sparse_dir = Path(args.sparse_dir).expanduser() if args.sparse_dir else job_dir / "dense" / "workspace" / "sparse"
    images_dir = Path(args.images_dir).expanduser() if args.images_dir else job_dir / "dense" / "workspace" / "images"
    highpoly = Path(args.highpoly_mesh).expanduser() if args.highpoly_mesh else job_dir / "mesh" / "object_highpoly.ply"
    export = Path(args.export_mesh).expanduser() if args.export_mesh else job_dir / "mesh" / "export.ply"
    return JobPaths(
        job_dir=job_dir,
        sparse_dir=_existing("sparse model", sparse_dir),
        images_dir=_existing("workspace images", images_dir),
        highpoly_mesh=_existing("highpoly mesh", highpoly),
        export_mesh=_existing("export mesh", export),
    )


def _select_evenly(items: list[Path], count: int) -> list[Path]:
    if count >= len(items):
        return items
    if count <= 1:
        return [items[len(items) // 2]]
    selected: list[Path] = []
    used: set[int] = set()
    for i in range(count):
        pos = i * (len(items) - 1) / (count - 1)
        base = int(round(pos))
        # Resolve rare rounding collisions by walking outward from the target.
        best = None
        for radius in range(len(items)):
            for cand in (base - radius, base + radius):
                if 0 <= cand < len(items) and cand not in used:
                    best = cand
                    break
            if best is not None:
                break
        if best is None:
            break
        used.add(best)
        selected.append(items[best])
    return selected


def _write_frame_names(path: Path, images: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"frames": [p.name for p in images]}, indent=2))


def _run_subcommand(args: list[str]) -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    _log("$ " + " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True)


def run_benchmark(args: argparse.Namespace) -> None:
    paths = _default_job_paths(args)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_images = sorted(
        p for p in paths.images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not all_images:
        raise SystemExit(f"No images found in {paths.images_dir}")

    summary = []
    for count in args.counts:
        run_dir = out_dir / f"n{count:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        selected = _select_evenly(all_images, count)
        names_file = run_dir / "selected_frames.json"
        _write_frame_names(names_file, selected)
        _log(f"\n=== Depth Pro phoenix benchmark: requested {count}, selected {len(selected)} frames ===")

        crops_dir = run_dir / "crops"
        frames_json = run_dir / "frames.json"
        pred_dir = run_dir / "pred_depthpro"
        analysis_dir = run_dir / "analysis"

        _run_subcommand([
            "prep",
            "--sparse-dir", str(paths.sparse_dir),
            "--images-dir", str(paths.images_dir),
            "--mesh", str(paths.highpoly_mesh),
            "--frame-names", str(names_file),
            "--crop-dir", str(crops_dir),
            "--frames-json", str(frames_json),
        ])

        if not args.reuse_predictions:
            infer_args = [
                "infer",
                "--frames-json", str(frames_json),
                "--pred-dir", str(pred_dir),
                "--device", args.device,
                "--precision", args.precision,
            ]
            if args.depth_pro_repo:
                infer_args += ["--depth-pro-repo", str(Path(args.depth_pro_repo).expanduser())]
            if args.checkpoint:
                infer_args += ["--checkpoint", str(Path(args.checkpoint).expanduser())]
            if not args.no_colmap_focal:
                infer_args += ["--use-colmap-focal"]
            _run_subcommand(infer_args)
        else:
            _log(f"Reusing existing predictions in {pred_dir}")

        _run_subcommand([
            "analyze",
            "--sparse-dir", str(paths.sparse_dir),
            "--images-dir", str(paths.images_dir),
            "--crop-dir", str(crops_dir),
            "--frames-json", str(frames_json),
            "--pred-dir", str(pred_dir),
            "--highpoly-mesh", str(paths.highpoly_mesh),
            "--export-mesh", str(paths.export_mesh),
            "--out-dir", str(analysis_dir),
            "--plots", str(args.plots),
        ])

        bench = json.loads((analysis_dir / "benchmark.json").read_text())
        bench["requested_frames"] = count
        bench["selected_frames"] = len(selected)
        (run_dir / "benchmark.json").write_text(json.dumps(bench, indent=2))
        summary.append(bench)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    csv_fields = [
        "requested_frames", "frames_analyzed", "inference_s_per_frame",
        "hp_rms_permille_diag_median", "texture_corr_median",
        "vertices_seen_ge3_frac", "displaced_frac", "vote_reject_frac",
        "offset_rms_permille_diag", "offset_p95_permille_diag",
        "watertight", "winding_consistent",
    ]
    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({k: row.get(k) for k in csv_fields})
    _log(f"\nWrote summary: {out_dir / 'summary.json'}")
    _log(f"Wrote CSV:     {out_dir / 'summary.csv'}")


def prep_crops(args: argparse.Namespace) -> None:
    import numpy as np
    import open3d as o3d
    import pycolmap
    from PIL import Image

    sparse_dir = Path(args.sparse_dir).expanduser()
    images_dir = Path(args.images_dir).expanduser()
    mesh_path = Path(args.mesh).expanduser()
    crop_dir = Path(args.crop_dir).expanduser()
    frames_json = Path(args.frames_json).expanduser()
    crop_dir.mkdir(parents=True, exist_ok=True)

    wanted = set(json.loads(Path(args.frame_names).read_text())["frames"])
    rec = pycolmap.Reconstruction(str(sparse_dir))
    rec_by_name = {img.name: img for img in rec.images.values()}
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices)

    frames = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.name not in wanted or img_path.name not in rec_by_name:
            continue
        img_meta = rec_by_name[img_path.name]
        cam = rec.cameras[img_meta.camera_id]
        K = cam.calibration_matrix()
        cfw = img_meta.cam_from_world() if callable(img_meta.cam_from_world) else img_meta.cam_from_world
        M = cfw.matrix()
        Xc = vertices @ M[:, :3].T + M[:, 3]
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
            v = K[1, 1] * Xc[:, 1] / z + K[1, 2]

        with Image.open(img_path) as im:
            w, h = im.size
            inb = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if inb.sum() < 50:
                print(f"skip {img_path.name}: mesh projects poorly")
                continue
            xs, ys = u[inb], v[inb]
            bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
            pad_x, pad_y = int(0.08 * bw), int(0.08 * bh)
            x0 = max(0, int(math.floor(xs.min())) - pad_x)
            x1 = min(w, int(math.ceil(xs.max())) + pad_x)
            y0 = max(0, int(math.floor(ys.min())) - pad_y)
            y1 = min(h, int(math.ceil(ys.max())) + pad_y)
            if x1 - x0 < 64 or y1 - y0 < 64:
                print(f"skip {img_path.name}: crop too small")
                continue
            crop_path = crop_dir / img_path.name
            im.convert("RGB").crop((x0, y0, x1, y1)).save(crop_path, quality=97)

        frames.append({
            "name": img_path.name,
            "image_path": str(img_path.resolve()),
            "crop_path": str(crop_path.resolve()),
            "box": [x0, y0, x1, y1],
            "f_px": float(K[0, 0]),
        })
        print(f"{img_path.name}: crop {x1 - x0}x{y1 - y0}, f_px {K[0, 0]:.1f}")

    if not frames:
        raise SystemExit("No registered frames survived crop prep")
    frames_json.write_text(json.dumps({"frames": frames}, indent=2))
    print(f"wrote {frames_json} ({len(frames)} frames)")


def infer_depth_pro(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from PIL import Image

    if args.depth_pro_repo:
        repo = Path(args.depth_pro_repo).expanduser().resolve()
        sys.path.insert(0, str(repo / "src"))
    import depth_pro
    from dataclasses import replace
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

    frames = json.loads(Path(args.frames_json).read_text())["frames"]
    pred_dir = Path(args.pred_dir).expanduser()
    pred_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(args.checkpoint).expanduser() if args.checkpoint else None
    if checkpoint is None and args.depth_pro_repo:
        checkpoint = Path(args.depth_pro_repo).expanduser() / "checkpoints" / "depth_pro.pt"
    if checkpoint is not None and not checkpoint.exists():
        raise SystemExit(
            f"Missing Depth Pro checkpoint: {checkpoint}\n"
            "Run `(cd <ml-depth-pro> && source get_pretrained_models.sh)` first."
        )

    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)
    precision = torch.float16 if args.precision == "fp16" else torch.float32
    if precision == torch.float16 and device_name == "cpu":
        raise SystemExit("fp16 requested on CPU; use --precision fp32")

    config = DEFAULT_MONODEPTH_CONFIG_DICT
    if checkpoint is not None:
        config = replace(config, checkpoint_uri=str(checkpoint))
    model, transform = depth_pro.create_model_and_transforms(
        config=config,
        device=device,
        precision=precision,
    )
    model.eval()

    timings = []
    meta = {
        "device": device_name,
        "precision": args.precision,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "use_colmap_focal": bool(args.use_colmap_focal),
        "frames": [],
    }
    for frame in frames:
        image = Image.open(frame["crop_path"]).convert("RGB")
        x = transform(image)
        if device_name == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            f_px = torch.tensor(float(frame["f_px"]), device=device) if args.use_colmap_focal else None
            pred = model.infer(x, f_px=f_px)
            depth_m = pred["depth"].detach().float().cpu().numpy()
        if device_name == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)

        inv_depth = 1.0 / np.clip(depth_m, 1e-6, None)
        out = pred_dir / f"{Path(frame['name']).stem}.npy"
        np.save(out, inv_depth.astype(np.float32))
        focal_out = pred.get("focallength_px")
        focal_value = float(focal_out.detach().float().cpu()) if focal_out is not None else None
        meta["frames"].append({
            "name": frame["name"],
            "elapsed_s": elapsed,
            "prediction": str(out),
            "depth_m_min": float(np.nanmin(depth_m)),
            "depth_m_max": float(np.nanmax(depth_m)),
            "focallength_px_out": focal_value,
        })
        print(
            f"{frame['name']}: {elapsed:.3f}s, inv-depth "
            f"[{inv_depth.min():.4f}, {inv_depth.max():.4f}]"
        )

    meta["total_s"] = float(sum(timings))
    meta["s_per_frame"] = float(sum(timings) / max(len(timings), 1))
    (pred_dir / "infer_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"inference done: {meta['s_per_frame']:.3f}s/frame")


def analyze_predictions(args: argparse.Namespace) -> None:
    import numpy as np
    import open3d as o3d
    import pycolmap
    import trimesh
    from PIL import Image
    from scipy.ndimage import binary_erosion, gaussian_filter

    sparse_dir = Path(args.sparse_dir).expanduser()
    images_dir = Path(args.images_dir).expanduser()
    crop_dir = Path(args.crop_dir).expanduser()
    pred_dir = Path(args.pred_dir).expanduser()
    highpoly_path = Path(args.highpoly_mesh).expanduser()
    export_path = Path(args.export_mesh).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = json.loads(Path(args.frames_json).read_text())["frames"]
    boxes = {f["name"]: f["box"] for f in frames}
    rec = pycolmap.Reconstruction(str(sparse_dir))
    rec_by_name = {img.name: img for img in rec.images.values()}

    hp_mesh = o3d.io.read_triangle_mesh(str(highpoly_path))
    hp_scene = o3d.t.geometry.RaycastingScene()
    hp_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(hp_mesh))

    export = o3d.io.read_triangle_mesh(str(export_path))
    export.compute_vertex_normals()
    V = np.asarray(export.vertices)
    N = np.asarray(export.vertex_normals)
    tris = np.asarray(export.triangles)
    diag = float(np.linalg.norm(export.get_max_bound() - export.get_min_bound()))
    cap = 0.005 * diag
    per_vertex = [[] for _ in range(len(V))]

    def render_crop_depth(img_meta, cam, box):
        x0, y0, x1, y1 = box
        h, w = y1 - y0, x1 - x0
        K = cam.calibration_matrix()
        cfw = img_meta.cam_from_world() if callable(img_meta.cam_from_world) else img_meta.cam_from_world
        M = cfw.matrix()
        R, t = M[:, :3], M[:, 3]
        C = -R.T @ t
        u, v = np.meshgrid(np.arange(w) + x0 + 0.5, np.arange(h) + y0 + 0.5)
        d_cam = np.stack(
            [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)],
            -1,
        )
        rays = np.hstack([
            np.broadcast_to(C, (h * w, 3)),
            d_cam.reshape(-1, 3) @ R,
        ]).astype(np.float32)
        z = hp_scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(h, w)
        return np.where(np.isfinite(z), z, np.nan), K, M, C

    def aligned_highpass(img_meta, cam, frame):
        box = boxes[frame["name"]]
        z_mesh, K, M, C = render_crop_depth(img_meta, cam, box)
        hit = np.isfinite(z_mesh)
        mask = binary_erosion(hit, iterations=8)
        if mask.sum() < 2000:
            return None
        pred = np.load(pred_dir / f"{Path(frame['name']).stem}.npy")
        inv_mesh = np.where(hit, 1.0 / z_mesh, 0.0)
        fit_mask = mask.copy()
        for _ in range(3):
            A = np.stack([inv_mesh[fit_mask], np.ones(fit_mask.sum())], -1)
            a, b = np.linalg.lstsq(A, pred[fit_mask], rcond=None)[0]
            r = pred - (a * inv_mesh + b)
            s = max(float(r[mask].std()), 1e-8)
            fit_mask = mask & (np.abs(r) < 2.5 * s)
        inv_pred = (pred - b) / a
        valid = (
            mask
            & (inv_pred > 0.5 * np.nanmin(inv_mesh[mask]))
            & (inv_pred < 2.0 * np.nanmax(inv_mesh[mask]))
        )
        z_pred = np.where(valid, 1.0 / np.where(valid, inv_pred, 1), np.nan)
        resid = np.where(valid, z_pred - z_mesh, np.nan)
        r0 = np.nan_to_num(resid) * valid
        blur = gaussian_filter(r0, 15) / np.maximum(
            gaussian_filter(valid.astype(float), 15), 1e-6
        )
        hp = np.where(valid, resid - blur, np.nan)
        return hp, z_mesh, valid, K, M, C

    frame_stats = {}
    plots_left = int(args.plots)
    for frame in frames:
        name = frame["name"]
        if name not in rec_by_name:
            continue
        pred_path = pred_dir / f"{Path(name).stem}.npy"
        if not pred_path.exists():
            print(f"skip {name}: missing prediction")
            continue

        img_meta = rec_by_name[name]
        cam = rec.cameras[img_meta.camera_id]
        result = aligned_highpass(img_meta, cam, frame)
        if result is None:
            print(f"skip {name}: insufficient mesh hit mask")
            continue
        hp, z_mesh, valid, K, M, C = result
        x0, y0, x1, y1 = boxes[name]
        h, w = y1 - y0, x1 - x0

        crop = np.asarray(Image.open(crop_dir / name).convert("RGB"))
        gray = crop.mean(2)
        gray_hp = np.abs(gray - gaussian_filter(gray, 15))
        bv = valid & np.isfinite(hp)
        tex_corr = float(np.corrcoef(np.abs(hp[bv]), gray_hp[bv])[0, 1]) if bv.sum() > 100 else 0.0
        hp_rms = float(np.sqrt(np.nanmean(hp ** 2)) / diag * 1000)
        frame_stats[name] = {
            "hp_rms_permille_diag": hp_rms,
            "abs_hp_vs_photo_texture_corr": tex_corr,
            "valid_frac": float(valid.mean()),
        }

        Xc = V @ M[:, :3].T + M[:, 3]
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * Xc[:, 0] / z + K[0, 2] - x0
            v = K[1, 1] * Xc[:, 1] / z + K[1, 2] - y0
        inb = (z > 1e-6) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        d = V - C
        dist = np.linalg.norm(d, axis=1)
        rays = o3d.core.Tensor(np.hstack([
            np.broadcast_to(C, V.shape),
            d / np.maximum(dist[:, None], 1e-12),
        ]).astype(np.float32))
        t_hit = hp_scene.cast_rays(rays)["t_hit"].numpy()
        vis = inb & (np.abs(t_hit - dist) < 0.01 * dist)
        ui, vi = u[vis].astype(int), v[vis].astype(int)
        dz = hp[vi, ui]
        ok = np.isfinite(dz)
        ray_w = V[vis][ok] - C
        denom = ray_w @ M[2, :3]
        ray_w = ray_w / np.maximum(np.abs(denom[:, None]), 1e-12) * np.sign(denom[:, None])
        s = dz[ok] * np.einsum("ij,ij->i", ray_w, N[vis][ok])
        for idx, val in zip(np.where(vis)[0][ok], s):
            per_vertex[idx].append(float(val))
        print(f"{name}: hp_rms {hp_rms:.2f}pm, tex_corr {tex_corr:.3f}, samples {ok.sum()}")

        if plots_left > 0:
            plots_left -= 1
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            lim = 3 * np.nanstd(hp) / diag * 1000
            fig, ax = plt.subplots(1, 3, figsize=(16, 6))
            ax[0].imshow(crop)
            ax[0].set_title(name)
            ax[1].imshow(z_mesh, cmap="viridis")
            ax[1].set_title("mesh depth")
            im = ax[2].imshow(hp / diag * 1000, cmap="RdBu", vmin=-lim, vmax=lim)
            ax[2].set_title("Depth Pro HP residual (pm)")
            fig.colorbar(im, ax=ax[2], shrink=0.8)
            for a_ in ax:
                a_.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"{Path(name).stem}_depthpro_residual.png", dpi=110)
            plt.close(fig)

    counts = np.array([len(p) for p in per_vertex])
    offset = np.zeros(len(V), dtype=np.float64)
    for i, samples in enumerate(per_vertex):
        if len(samples) < 3:
            continue
        arr = np.asarray(samples, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        if mad < max(0.5 * abs(med), 3e-4 * diag):
            offset[i] = med
    offset = np.clip(offset, -cap, cap)
    applied = offset != 0

    displaced = trimesh.Trimesh(V + offset[:, None] * N, tris, process=False)
    baseline = trimesh.Trimesh(V, tris, process=False)
    displaced.export(out_dir / "depthpro_displaced.stl")
    baseline.export(out_dir / "unmodified_export.stl")

    hp_vals = [s["hp_rms_permille_diag"] for s in frame_stats.values()]
    corr_vals = [s["abs_hp_vs_photo_texture_corr"] for s in frame_stats.values()]
    valid_vals = [s["valid_frac"] for s in frame_stats.values()]
    seen_ge3 = counts >= 3
    seen_ge3_count = int(seen_ge3.sum())
    applied_count = int(applied.sum())
    benchmark = {
        "frames_analyzed": len(frame_stats),
        "hp_rms_permille_diag_median": float(np.median(hp_vals)) if hp_vals else None,
        "hp_rms_permille_diag_p90": float(np.quantile(hp_vals, 0.90)) if hp_vals else None,
        "texture_corr_median": float(np.median(corr_vals)) if corr_vals else None,
        "valid_frac_median": float(np.median(valid_vals)) if valid_vals else None,
        "vertex_count": int(len(V)),
        "vertices_seen_ge3": seen_ge3_count,
        "vertices_seen_ge3_frac": float(seen_ge3.mean()),
        "displaced_vertices": applied_count,
        "displaced_frac": float(applied.mean()),
        "vote_reject_frac": float(1.0 - applied_count / max(seen_ge3_count, 1)),
        "offset_rms_permille_diag": float(np.sqrt(np.mean(offset[applied] ** 2)) / diag * 1000) if applied.any() else 0.0,
        "offset_p95_permille_diag": float(np.quantile(np.abs(offset[applied]), 0.95) / diag * 1000) if applied.any() else 0.0,
        "watertight": bool(displaced.is_watertight),
        "winding_consistent": bool(displaced.is_winding_consistent),
        "stl": str((out_dir / "depthpro_displaced.stl").resolve()),
        "frame_stats": frame_stats,
    }
    infer_meta = pred_dir / "infer_meta.json"
    if infer_meta.exists():
        meta = json.loads(infer_meta.read_text())
        benchmark["inference_total_s"] = meta.get("total_s")
        benchmark["inference_s_per_frame"] = meta.get("s_per_frame")

    (out_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
    print(
        f"\nframes {benchmark['frames_analyzed']}; displaced {benchmark['displaced_frac']:.1%}; "
        f"vote reject {benchmark['vote_reject_frac']:.1%}; "
        f"offset rms {benchmark['offset_rms_permille_diag']:.2f}pm; "
        f"watertight {benchmark['watertight']}"
    )
    print(f"wrote {out_dir / 'benchmark.json'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run 10/50/100 Depth Pro phoenix benchmarks")
    run.add_argument("--job-dir", required=True, help="Phoenix job directory")
    run.add_argument("--sparse-dir", help="Override COLMAP sparse dir")
    run.add_argument("--images-dir", help="Override dense workspace images dir")
    run.add_argument("--highpoly-mesh", help="Override high-poly mesh path")
    run.add_argument("--export-mesh", help="Override export mesh path")
    run.add_argument("--depth-pro-repo", help="Path to cloned apple/ml-depth-pro repo")
    run.add_argument("--checkpoint", help="Path to checkpoints/depth_pro.pt")
    run.add_argument("--out-dir", default="experiments/detail-recovery/out/depth-pro-phoenix")
    run.add_argument("--counts", nargs="+", type=int, default=[10, 50, 100])
    run.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    run.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    run.add_argument("--plots", type=int, default=4, help="Residual PNGs per count")
    run.add_argument("--reuse-predictions", action="store_true")
    run.add_argument("--no-colmap-focal", action="store_true",
                     help="Let Depth Pro estimate focal length instead of using COLMAP fx")
    run.set_defaults(func=run_benchmark)

    prep = sub.add_parser("prep", help="Prepare object crops for selected frames")
    prep.add_argument("--sparse-dir", required=True)
    prep.add_argument("--images-dir", required=True)
    prep.add_argument("--mesh", required=True)
    prep.add_argument("--frame-names", required=True)
    prep.add_argument("--crop-dir", required=True)
    prep.add_argument("--frames-json", required=True)
    prep.set_defaults(func=prep_crops)

    infer = sub.add_parser("infer", help="Run Apple Depth Pro on prepared crops")
    infer.add_argument("--frames-json", required=True)
    infer.add_argument("--pred-dir", required=True)
    infer.add_argument("--depth-pro-repo")
    infer.add_argument("--checkpoint")
    infer.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    infer.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    infer.add_argument("--use-colmap-focal", action="store_true")
    infer.set_defaults(func=infer_depth_pro)

    analyze = sub.add_parser("analyze", help="Fuse residuals and write benchmark metrics")
    analyze.add_argument("--sparse-dir", required=True)
    analyze.add_argument("--images-dir", required=True)
    analyze.add_argument("--crop-dir", required=True)
    analyze.add_argument("--frames-json", required=True)
    analyze.add_argument("--pred-dir", required=True)
    analyze.add_argument("--highpoly-mesh", required=True)
    analyze.add_argument("--export-mesh", required=True)
    analyze.add_argument("--out-dir", required=True)
    analyze.add_argument("--plots", type=int, default=4)
    analyze.set_defaults(func=analyze_predictions)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
