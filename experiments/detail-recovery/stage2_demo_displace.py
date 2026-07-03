"""Stage-2 DEMO, built after the Stage 1 kill verdict, purely to *see* what the
depth-residual path would do to a real STL. Not wired into the pipeline and not
a reversal of the verdict — expectation from Stage 1 is noise sculpting, not
detail. Zero changes to reconstruction_pipeline.py; delete this file and its
outputs to remove every trace.

Per-view: recompute the aligned high-passed depth residual (same math as
stage1_crop_probe.py). Per export-mesh vertex: project into each view, keep
views where the vertex is actually the visible surface (raycast check), sample
the residual, convert to a world offset along the vertex normal. Fuse with the
proposal doc's conservative vote: >=3 agreeing views, median offset, dropped on
high disagreement, capped at 0.005*diag (same cap as Track B).

Usage: python stage2_demo_displace.py <sparse> <images> <crops> <pred_crop> \
           <highpoly.ply> <export.ply> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pycolmap
import trimesh
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

sparse_dir, images_dir, crop_dir, pred_dir, hp_path, export_path, out_dir = \
    map(Path, sys.argv[1:8])
out_dir.mkdir(parents=True, exist_ok=True)
boxes = json.loads((crop_dir / "boxes.json").read_text())

export = o3d.io.read_triangle_mesh(str(export_path))
export.compute_vertex_normals()
V = np.asarray(export.vertices)
N = np.asarray(export.vertex_normals)
diag = float(np.linalg.norm(export.get_max_bound() - export.get_min_bound()))
CAP = 0.005 * diag

# Raycast visibility against the high-poly mesh (what the residuals were built on).
hp_mesh = o3d.io.read_triangle_mesh(str(hp_path))
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(hp_mesh))
rec = pycolmap.Reconstruction(str(sparse_dir))


def view_residual(img_meta, cam, name):
    """Aligned, high-passed, masked depth residual for one crop view."""
    x0, y0, x1, y1 = boxes[name]
    h, w = y1 - y0, x1 - x0
    K = cam.calibration_matrix()
    cfw = img_meta.cam_from_world() if callable(img_meta.cam_from_world) else img_meta.cam_from_world
    M = cfw.matrix()
    R, t = M[:, :3], M[:, 3]
    C = -R.T @ t
    u, v = np.meshgrid(np.arange(w) + x0 + 0.5, np.arange(h) + y0 + 0.5)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    rays = np.hstack([np.broadcast_to(C, (h * w, 3)),
                      (d_cam.reshape(-1, 3) @ R)]).astype(np.float32)
    z = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(h, w)
    z = np.where(np.isfinite(z), z, np.nan)
    hit = np.isfinite(z)
    mask = binary_erosion(hit, iterations=8)
    pred = np.load(pred_dir / f"{Path(name).stem}.npy")
    inv = np.where(hit, 1.0 / z, 0.0)
    m = mask.copy()
    for _ in range(3):
        A = np.stack([inv[m], np.ones(m.sum())], -1)
        a, b = np.linalg.lstsq(A, pred[m], rcond=None)[0]
        m = mask & (np.abs(pred - (a * inv + b)) < 2.5 * (pred - (a * inv + b))[mask].std())
    inv_pred = (pred - b) / a
    valid = mask & (inv_pred > 0.5 * np.nanmin(inv[mask])) & (inv_pred < 2.0 * np.nanmax(inv[mask]))
    resid = np.where(valid, 1.0 / np.where(valid, inv_pred, 1) - z, np.nan)
    r0 = np.nan_to_num(resid) * valid
    blur = gaussian_filter(r0, 15) / np.maximum(gaussian_filter(valid.astype(float), 15), 1e-6)
    return np.where(valid, resid - blur, np.nan), (K, M, C, x0, y0, h, w)


per_vertex = [[] for _ in range(len(V))]
for f in sorted(images_dir.glob("*.jpg")):
    img_meta = next((i for i in rec.images.values() if i.name == f.name), None)
    if img_meta is None:
        continue
    hp, (K, M, C, x0, y0, h, w) = view_residual(img_meta, rec.cameras[img_meta.camera_id], f.name)
    Xc = V @ M[:, :3].T + M[:, 3]
    z = Xc[:, 2]
    u = K[0, 0] * Xc[:, 0] / z + K[0, 2] - x0
    v = K[1, 1] * Xc[:, 1] / z + K[1, 2] - y0
    inb = (z > 1e-6) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    # Occlusion: first hit from the camera must be (near) this vertex.
    d = V - C
    dist = np.linalg.norm(d, axis=1)
    rays = o3d.core.Tensor(np.hstack([np.broadcast_to(C, V.shape),
                                      d / dist[:, None]]).astype(np.float32))
    t_hit = scene.cast_rays(rays)["t_hit"].numpy()
    vis = inb & (np.abs(t_hit - dist) < 0.01 * dist)
    ui, vi = u[vis].astype(int), v[vis].astype(int)
    dz = hp[vi, ui]                       # camera-z depth residual at the pixel
    ok = np.isfinite(dz)
    # World offset: dz along the pixel's viewing ray (unit cam-z), onto the normal.
    ray_w = (V[vis] - C)
    ray_w = ray_w / (ray_w @ M[2, :3])[:, None]   # normalize to unit camera-z
    s = dz * np.einsum("ij,ij->i", ray_w, N[vis])
    for idx, val in zip(np.where(vis)[0][ok], s[ok]):
        per_vertex[idx].append(val)
    print(f"{f.name}: {ok.sum()} vertex samples")

counts = np.array([len(p) for p in per_vertex])
offset = np.zeros(len(V))
for i, p in enumerate(per_vertex):
    if len(p) >= 3:
        arr = np.array(p)
        med = np.median(arr)
        mad = np.median(np.abs(arr - med))
        if mad < max(0.5 * abs(med), 3e-4 * diag):  # views must roughly agree
            offset[i] = med
offset = np.clip(offset, -CAP, CAP)
applied = offset != 0
print(f"\nvertices: {len(V)}, seen>=3: {(counts>=3).sum()}, "
      f"displaced after vote: {applied.sum()} ({applied.mean():.1%}), "
      f"offset rms {np.sqrt((offset[applied]**2).mean())/diag*1000 if applied.any() else 0:.1f}pm")

out = trimesh.Trimesh(V + offset[:, None] * N, np.asarray(export.triangles), process=False)
out.export(out_dir / "phoenix_stage2_demo.stl")
trimesh.Trimesh(V, np.asarray(export.triangles), process=False).export(
    out_dir / "phoenix_unmodified.stl")
print(f"watertight {out.is_watertight} winding {out.is_winding_consistent}")
print(f"wrote {out_dir}/phoenix_stage2_demo.stl and phoenix_unmodified.stl")
