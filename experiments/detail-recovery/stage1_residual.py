"""Stage 1 (geometry half) of DETAIL-RECOVERY-EXPERIMENT.md.

For each sampled frame: render the trusted mesh's depth from the frame's solved
pose, robustly affine-align the Depth-Anything prediction to it (in inverse-
depth space, where the prediction lives), and visualize the residual. The
Stage 1 question: does the residual's fine structure track real surface detail
visible in the photo, or is it noise/hallucination?

Panels per frame: photo | mesh depth | full residual | high-passed residual
(low frequencies belong to the trusted mesh by design — only the high-passed
part is candidate detail).

Stats per frame: lag-1 spatial autocorrelation of the high-passed residual
inside the (eroded) object mask — incoherent noise scores ~0, spatially
structured signal scores high. This is the go/no-go number.

Usage: python stage1_residual.py <sparse_dir> <images_dir> <pred_dir> <mesh.ply> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pycolmap
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

sparse_dir, images_dir, pred_dir, mesh_path, out_dir = map(Path, sys.argv[1:6])
out_dir.mkdir(parents=True, exist_ok=True)

mesh = o3d.io.read_triangle_mesh(str(mesh_path))
diag = float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound()))
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
rec = pycolmap.Reconstruction(str(sparse_dir))


def render_depth(img_meta, cam, h, w):
    """z-depth of the mesh from this view; NaN where the mesh isn't hit."""
    K = cam.calibration_matrix()
    cfw = img_meta.cam_from_world() if callable(img_meta.cam_from_world) else img_meta.cam_from_world
    M = cfw.matrix()
    R, t = M[:, :3], M[:, 3]
    C = -R.T @ t
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1],
                      np.ones_like(u)], -1)          # cam-z component = 1
    d_world = d_cam.reshape(-1, 3) @ R               # R^T applied row-wise
    rays = np.hstack([np.broadcast_to(C, d_world.shape), d_world]).astype(np.float32)
    t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(h, w)
    return np.where(np.isfinite(t_hit), t_hit, np.nan)  # t_hit == z (dir z-norm 1)


def robust_affine(pred, target, mask, rounds=3, clip=2.5):
    """Fit pred ≈ a*target + b over mask, trimming outliers each round."""
    m = mask.copy()
    a = b = None
    for _ in range(rounds):
        A = np.stack([target[m], np.ones(m.sum())], -1)
        a, b = np.linalg.lstsq(A, pred[m], rcond=None)[0]
        r = pred - (a * target + b)
        s = r[m].std()
        m = mask & (np.abs(r) < clip * s)
    return a, b, m


stats = {}
for f in sorted(images_dir.glob("*.jpg")):
    img_meta = next((i for i in rec.images.values() if i.name == f.name), None)
    if img_meta is None:
        print(f"skip {f.name}: not in reconstruction")
        continue
    photo = np.asarray(Image.open(f).convert("RGB"))
    h, w = photo.shape[:2]
    z_mesh = render_depth(img_meta, rec.cameras[img_meta.camera_id], h, w)
    pred = np.load(pred_dir / f"{f.stem}.npy")

    hit = np.isfinite(z_mesh)
    # Erode: silhouette pixels mix grazing mesh depth with the prediction's
    # object/background edge blur — huge, meaningless residuals.
    mask = binary_erosion(hit, iterations=6)
    if mask.sum() < 5000:
        print(f"skip {f.name}: object too small in view")
        continue

    inv_mesh = 1.0 / z_mesh
    a, b, inl = robust_affine(pred, np.nan_to_num(inv_mesh), mask)
    inv_pred = (pred - b) / a
    valid = mask & (inv_pred > 0)
    z_pred = np.where(valid, 1.0 / np.where(valid, inv_pred, 1), np.nan)
    resid = np.where(valid, z_pred - z_mesh, np.nan)

    # Low frequencies are the trusted mesh's job; high-pass what's left.
    r0 = np.nan_to_num(resid) * valid
    blur = gaussian_filter(r0, 15) / np.maximum(gaussian_filter(valid.astype(float), 15), 1e-6)
    hp = np.where(valid, resid - blur, np.nan)

    # Structure metric: lag-1 autocorrelation of the high-passed residual.
    both = valid[:, :-1] & valid[:, 1:]
    x, y = hp[:, :-1][both], hp[:, 1:][both]
    ac = float(np.corrcoef(x, y)[0, 1])
    stats[f.name] = {
        "resid_rms_permille_diag": float(np.sqrt(np.nanmean(resid**2)) / diag * 1000),
        "hp_rms_permille_diag": float(np.sqrt(np.nanmean(hp**2)) / diag * 1000),
        "hp_lag1_autocorr": ac,
        "fit_inlier_frac": float(inl.sum() / mask.sum()),
    }
    print(f"{f.name}: hp_rms {stats[f.name]['hp_rms_permille_diag']:.2f}pm "
          f"autocorr {ac:.3f} inliers {stats[f.name]['fit_inlier_frac']:.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lim = 3 * np.nanstd(hp)
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    ax[0].imshow(photo); ax[0].set_title(f.name)
    ax[1].imshow(z_mesh, cmap="viridis"); ax[1].set_title("mesh depth (trusted)")
    im2 = ax[2].imshow(resid / diag * 1000, cmap="RdBu", vmin=-3*np.nanstd(resid)/diag*1000,
                       vmax=3*np.nanstd(resid)/diag*1000)
    ax[2].set_title("residual (pm of diag)"); fig.colorbar(im2, ax=ax[2], shrink=0.8)
    im3 = ax[3].imshow(hp / diag * 1000, cmap="RdBu", vmin=-lim/diag*1000, vmax=lim/diag*1000)
    ax[3].set_title("high-passed residual = candidate detail")
    fig.colorbar(im3, ax=ax[3], shrink=0.8)
    for a_ in ax:
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / f"{f.stem}_residual.png", dpi=110)
    plt.close(fig)

(out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
vals = [s["hp_lag1_autocorr"] for s in stats.values()]
print(f"\n{len(stats)} frames; hp autocorr median {np.median(vals):.3f} "
      f"(noise ≈ 0, structured signal high)")
