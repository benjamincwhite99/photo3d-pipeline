"""Stage 1 crop probe: same residual test, but the model sees a tight object
crop instead of the full frame — DA-V2's 518px internal resolution makes
object-scale detail subpixel in full-frame mode, which would kill the idea
unfairly. Two subcommands so torch and open3d never share a process:

  python stage1_crop_probe.py prep <sparse> <images> <mesh.ply> <crop_dir>
  python stage1_infer_depth.py <crop_dir> <pred_dir>          # torch half
  python stage1_crop_probe.py analyze <sparse> <images> <mesh.ply> <crop_dir> <pred_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pycolmap
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

cmd = sys.argv[1]
sparse_dir, images_dir, mesh_path = map(Path, sys.argv[2:5])

mesh = o3d.io.read_triangle_mesh(str(mesh_path))
diag = float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound()))
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
rec = pycolmap.Reconstruction(str(sparse_dir))


def render_depth(img_meta, cam, h, w, x0=0, y0=0):
    K = cam.calibration_matrix()
    cfw = img_meta.cam_from_world() if callable(img_meta.cam_from_world) else img_meta.cam_from_world
    M = cfw.matrix()
    R, t = M[:, :3], M[:, 3]
    C = -R.T @ t
    u, v = np.meshgrid(np.arange(w) + x0 + 0.5, np.arange(h) + y0 + 0.5)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1],
                      np.ones_like(u)], -1)
    d_world = d_cam.reshape(-1, 3) @ R
    rays = np.hstack([np.broadcast_to(C, d_world.shape), d_world]).astype(np.float32)
    t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(h, w)
    return np.where(np.isfinite(t_hit), t_hit, np.nan)


def frames():
    for f in sorted(images_dir.glob("*.jpg")):
        m = next((i for i in rec.images.values() if i.name == f.name), None)
        if m is not None:
            yield f, m, rec.cameras[m.camera_id]


if cmd == "prep":
    crop_dir = Path(sys.argv[5])
    crop_dir.mkdir(parents=True, exist_ok=True)
    boxes = {}
    for f, img_meta, cam in frames():
        img = Image.open(f)
        z = render_depth(img_meta, cam, img.height, img.width)
        ys, xs = np.where(np.isfinite(z))
        mx, my = int(0.08 * (xs.max() - xs.min())), int(0.08 * (ys.max() - ys.min()))
        x0, x1 = max(0, xs.min() - mx), min(img.width, xs.max() + mx)
        y0, y1 = max(0, ys.min() - my), min(img.height, ys.max() + my)
        img.crop((x0, y0, x1, y1)).save(crop_dir / f.name, quality=97)
        boxes[f.name] = [int(x0), int(y0), int(x1), int(y1)]
        print(f"{f.name}: crop {x1-x0}x{y1-y0}")
    (crop_dir / "boxes.json").write_text(json.dumps(boxes))

elif cmd == "analyze":
    crop_dir, pred_dir, out_dir = map(Path, sys.argv[5:8])
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes = json.loads((crop_dir / "boxes.json").read_text())
    stats = {}
    for f, img_meta, cam in frames():
        x0, y0, x1, y1 = boxes[f.name]
        h, w = y1 - y0, x1 - x0
        photo = np.asarray(Image.open(crop_dir / f.name).convert("RGB"))
        z_mesh = render_depth(img_meta, cam, h, w, x0, y0)
        pred = np.load(pred_dir / f"{f.stem}.npy")

        hit = np.isfinite(z_mesh)
        mask = binary_erosion(hit, iterations=8)
        inv_mesh = np.where(hit, 1.0 / z_mesh, 0.0)
        m = mask.copy()
        for _ in range(3):
            A = np.stack([inv_mesh[m], np.ones(m.sum())], -1)
            a, b = np.linalg.lstsq(A, pred[m], rcond=None)[0]
            r = pred - (a * inv_mesh + b)
            m = mask & (np.abs(r) < 2.5 * r[mask].std())
        inv_pred = (pred - b) / a
        # Reject unstable inversions (background bleed): far-out-of-band depths.
        valid = mask & (inv_pred > 0.5 * np.nanmin(inv_mesh[mask])) \
                     & (inv_pred < 2.0 * np.nanmax(inv_mesh[mask]))
        z_pred = np.where(valid, 1.0 / np.where(valid, inv_pred, 1), np.nan)
        resid = np.where(valid, z_pred - z_mesh, np.nan)
        r0 = np.nan_to_num(resid) * valid
        blur = gaussian_filter(r0, 15) / np.maximum(
            gaussian_filter(valid.astype(float), 15), 1e-6)
        hp = np.where(valid, resid - blur, np.nan)

        # Does candidate detail track *visible* image texture? (albedo-contaminated
        # upper bound — but if even this is ~0, there is no signal at all)
        gray = photo.mean(2)
        gray_hp = np.abs(gray - gaussian_filter(gray, 15))
        bv = valid & np.isfinite(hp)
        tex_corr = float(np.corrcoef(np.abs(hp[bv]), gray_hp[bv])[0, 1])
        stats[f.name] = {"hp_rms_permille_diag": float(np.sqrt(np.nanmean(hp**2)) / diag * 1000),
                         "abs_hp_vs_photo_texture_corr": tex_corr,
                         "valid_frac": float(valid.mean())}
        print(f"{f.name}: hp_rms {stats[f.name]['hp_rms_permille_diag']:.2f}pm "
              f"tex_corr {tex_corr:.3f}")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lim = 3 * np.nanstd(hp) / diag * 1000
        fig, ax = plt.subplots(1, 3, figsize=(16, 6))
        ax[0].imshow(photo); ax[0].set_title(f"{f.name} (crop)")
        ax[1].imshow(z_mesh, cmap="viridis"); ax[1].set_title("mesh depth")
        im = ax[2].imshow(hp / diag * 1000, cmap="RdBu", vmin=-lim, vmax=lim)
        ax[2].set_title("high-passed residual (pm)")
        fig.colorbar(im, ax=ax[2], shrink=0.8)
        for a_ in ax:
            a_.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"{f.stem}_crop_residual.png", dpi=110)
        plt.close(fig)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"\nmedian tex_corr "
          f"{np.median([s['abs_hp_vs_photo_texture_corr'] for s in stats.values()]):.3f}")
