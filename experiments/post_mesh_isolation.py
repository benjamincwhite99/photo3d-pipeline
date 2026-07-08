"""Offline visibility-aware background isolation for completed pipeline jobs.

This intentionally operates on mesh/export.ply after reconstruction and repair.
It never edits the source job. Camera/mask observations are cached so region
selection can be tuned without repeating ray casts.

Example:
  python experiments/post_mesh_isolation.py \
    --job-dir ~/photo3d-pipeline/jobs/eval/regression-phoenix-print \
    --out-dir eval/results/post-mesh/phoenix
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _evenly_spaced(items, limit):
    items = list(items)
    if len(items) <= limit:
        return items
    idx = np.linspace(0, len(items) - 1, limit, dtype=int)
    return [items[i] for i in np.unique(idx)]


def _legacy_o3d_mesh(mesh):
    import open3d as o3d

    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
    )


def collect_visibility_votes(job_dir, mesh, max_views=24):
    """Return first-surface foreground/background votes for every mesh face."""
    import cv2
    import open3d as o3d
    import pycolmap
    from PIL import Image

    sparse = job_dir / "dense" / "workspace" / "sparse"
    rec = pycolmap.Reconstruction(str(sparse))
    images = sorted(rec.images.values(), key=lambda image: image.name)
    images = _evenly_spaced(images, max_views)

    centers = np.asarray(mesh.triangles_center, dtype=np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        _legacy_o3d_mesh(mesh)))

    seen = np.zeros(len(centers), dtype=np.uint16)
    foreground = np.zeros(len(centers), dtype=np.uint16)
    background = np.zeros(len(centers), dtype=np.uint16)
    used_names = []

    for view_no, image in enumerate(images, 1):
        mask_path = job_dir / "masks" / f"{Path(image.name).stem}.png"
        if not mask_path.exists():
            continue
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        h, w = mask.shape
        # A protected silhouette band absorbs mask jitter and thin structures.
        erode_px = max(3, (max(h, w) // 180) | 1)
        dilate_px = max(5, (max(h, w) // 90) | 1)
        fg_mask = cv2.erode(
            mask.astype(np.uint8),
            np.ones((erode_px, erode_px), np.uint8),
        ) > 0
        bg_mask = ~(
            cv2.dilate(
                mask.astype(np.uint8),
                np.ones((dilate_px, dilate_px), np.uint8),
            ) > 0
        )

        cfw = image.cam_from_world() if callable(image.cam_from_world) \
            else image.cam_from_world
        world_to_camera = cfw.matrix()
        camera_points = centers @ world_to_camera[:, :3].T + world_to_camera[:, 3]
        z = camera_points[:, 2]
        calibration = rec.cameras[image.camera_id].calibration_matrix()
        with np.errstate(divide="ignore", invalid="ignore"):
            u = calibration[0, 0] * camera_points[:, 0] / z + calibration[0, 2]
            v = calibration[1, 1] * camera_points[:, 1] / z + calibration[1, 2]
        in_bounds = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        candidate = np.flatnonzero(in_bounds)
        if not len(candidate):
            continue

        camera_center = -world_to_camera[:, :3].T @ world_to_camera[:, 3]
        direction = centers[candidate] - camera_center.astype(np.float32)
        distance = np.linalg.norm(direction, axis=1)
        valid = distance > 1e-8
        candidate = candidate[valid]
        direction = direction[valid] / distance[valid, None]
        origins = np.broadcast_to(camera_center, direction.shape)
        rays = o3d.core.Tensor(
            np.hstack([origins, direction]).astype(np.float32))
        hit = scene.cast_rays(rays)
        # Primitive identity is stricter and more stable than a relative
        # distance tolerance at thin or nearly coplanar surfaces.
        visible = hit["primitive_ids"].numpy().astype(np.int64) == candidate
        visible_faces = candidate[visible]
        if not len(visible_faces):
            continue

        px = u[visible_faces].astype(np.int64)
        py = v[visible_faces].astype(np.int64)
        seen[visible_faces] += 1
        foreground[visible_faces] += fg_mask[py, px]
        background[visible_faces] += bg_mask[py, px]
        used_names.append(image.name)
        print(
            f"  view {view_no:02d}/{len(images)} {image.name}: "
            f"{len(visible_faces):,} visible faces",
            flush=True,
        )

    return {
        "seen": seen,
        "foreground": foreground,
        "background": background,
        "view_names": np.asarray(used_names),
    }


def _smooth_evidence(mesh, raw, passes=4, unary_weight=3.0):
    """Diffuse evidence over smooth neighbors while respecting sharp joins."""
    adjacency = np.asarray(mesh.face_adjacency)
    if not len(adjacency):
        return raw.copy()
    angles = np.asarray(mesh.face_adjacency_angles)
    weights = 0.05 + np.exp(-angles / np.radians(20.0))
    degree = np.bincount(
        adjacency.ravel(),
        weights=np.repeat(weights, 2),
        minlength=len(raw),
    )
    score = raw.copy()
    for _ in range(passes):
        neighbor_sum = (
            np.bincount(
                adjacency[:, 0],
                weights=weights * score[adjacency[:, 1]],
                minlength=len(raw),
            )
            + np.bincount(
                adjacency[:, 1],
                weights=weights * score[adjacency[:, 0]],
                minlength=len(raw),
            )
        )
        score = (unary_weight * raw + neighbor_sum) / (unary_weight + degree)
    return score


def _seeded_candidate_components(mesh, candidate, seeds, min_area_frac):
    """Keep candidate regions containing a strong background seed."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    candidate_ids = np.flatnonzero(candidate)
    if not len(candidate_ids):
        return np.zeros(len(candidate), dtype=bool), 0
    compact = np.full(len(candidate), -1, dtype=np.int64)
    compact[candidate_ids] = np.arange(len(candidate_ids))
    adjacency = np.asarray(mesh.face_adjacency)
    active_edges = candidate[adjacency[:, 0]] & candidate[adjacency[:, 1]]
    edges = compact[adjacency[active_edges]]
    graph = sp.coo_matrix(
        (np.ones(2 * len(edges), dtype=np.uint8),
         (np.r_[edges[:, 0], edges[:, 1]],
          np.r_[edges[:, 1], edges[:, 0]])),
        shape=(len(candidate_ids), len(candidate_ids)),
    ).tocsr()
    component_count, labels = connected_components(graph, directed=False)
    area = np.asarray(mesh.area_faces)[candidate_ids]
    component_area = np.bincount(labels, weights=area, minlength=component_count)
    seeded = np.bincount(
        labels,
        weights=seeds[candidate_ids].astype(np.uint8),
        minlength=component_count,
    ) > 0
    substantial = component_area >= min_area_frac * float(mesh.area)
    selected_components = seeded & substantial
    selected = np.zeros(len(candidate), dtype=bool)
    selected[candidate_ids] = selected_components[labels]
    return selected, int(selected_components.sum())


def select_background_region(
    mesh,
    seen,
    foreground,
    background,
    candidate_score=0.14,
    seed_score=0.42,
    max_removed_area=0.35,
):
    """Convert camera votes into a coherent, guarded background face region."""
    seen_safe = np.maximum(seen.astype(np.float64), 1.0)
    raw = (background.astype(np.float64) - foreground.astype(np.float64)) \
        / seen_safe
    raw[seen == 0] = 0.0
    smooth = _smooth_evidence(mesh, raw)

    core = (seen >= 2) & (foreground >= 2) & (raw <= -0.34)
    seeds = (seen >= 2) & (background >= 2) & (raw >= seed_score) & ~core
    candidate = (seen >= 1) & (smooth >= candidate_score) & ~core
    selected, patch_count = _seeded_candidate_components(
        mesh, candidate, seeds, min_area_frac=0.001)

    area = np.asarray(mesh.area_faces)
    total_area = float(area.sum())
    removed_area_frac = float(area[selected].sum() / total_area) if total_area else 0.0
    core_area = float(area[core].sum())
    core_retention = 1.0 if core_area == 0 else \
        float(area[core & ~selected].sum() / core_area)
    largest_remaining_frac = 0.0
    keep = ~selected
    if keep.any():
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components

        adjacency = np.asarray(mesh.face_adjacency)
        active = keep[adjacency[:, 0]] & keep[adjacency[:, 1]]
        graph = sp.coo_matrix(
            (np.ones(2 * int(active.sum()), dtype=np.uint8),
             (np.r_[adjacency[active, 0], adjacency[active, 1]],
              np.r_[adjacency[active, 1], adjacency[active, 0]])),
            shape=(len(keep), len(keep)),
        ).tocsr()
        _, labels = connected_components(graph, directed=False)
        remaining_area = np.bincount(
            labels, weights=np.where(keep, area, 0.0))
        largest_remaining_frac = float(remaining_area.max() / area[keep].sum())

    reasons = []
    if removed_area_frac < 0.003:
        reasons.append("too-little-removed")
    if removed_area_frac > max_removed_area:
        reasons.append("over-removal")
    if core_retention < 0.995:
        reasons.append("subject-core-loss")
    if largest_remaining_frac < 0.60:
        reasons.append("fragmented-result")
    accepted = not reasons
    if not accepted:
        selected[:] = False

    stats = {
        "accepted": accepted,
        "guard_reasons": reasons,
        "faces": int(len(mesh.faces)),
        "faces_seen": int((seen > 0).sum()),
        "faces_seen_fraction": float((seen > 0).mean()),
        "strong_foreground_faces": int(core.sum()),
        "strong_background_seeds": int(seeds.sum()),
        "background_patches": patch_count,
        "removed_faces": int(selected.sum()),
        "removed_face_fraction": float(selected.mean()),
        "removed_area_fraction": removed_area_frac if accepted else 0.0,
        "proposed_removed_area_fraction": removed_area_frac,
        "subject_core_retention": core_retention,
        "largest_remaining_component_fraction": largest_remaining_frac,
        "candidate_score": candidate_score,
        "seed_score": seed_score,
    }
    return selected, smooth, stats


def _colored_mesh(mesh, fused_path):
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree

    result = mesh.copy()
    cloud = o3d.io.read_point_cloud(str(fused_path))
    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    if len(points) and len(colors) == len(points):
        _, nearest = cKDTree(points).query(np.asarray(result.vertices), workers=-1)
        rgba = np.full((len(result.vertices), 4), 255, dtype=np.uint8)
        rgba[:, :3] = np.clip(colors[nearest] * 255.0, 0, 255).astype(np.uint8)
        result.visual = trimesh.visual.ColorVisuals(
            result, vertex_colors=rgba)
    return result


def _preview(mesh, target=150_000):
    if len(mesh.faces) <= target:
        return mesh.copy()
    simplified = _legacy_o3d_mesh(mesh).simplify_quadric_decimation(target)
    import trimesh

    return trimesh.Trimesh(
        np.asarray(simplified.vertices),
        np.asarray(simplified.triangles),
        process=False,
    )


def _write_outputs(job_dir, out_dir, mesh, selected, score, stats):
    import shutil
    import trimesh
    from render_glb import render_views

    out_dir.mkdir(parents=True, exist_ok=True)
    isolated = mesh.copy()
    isolated.update_faces(~selected)
    isolated.remove_unreferenced_vertices()
    removed = mesh.submesh([np.flatnonzero(selected)], append=True, repair=False) \
        if selected.any() else trimesh.Trimesh()

    isolated.export(out_dir / "isolated.ply")
    np.save(out_dir / "face_background_score.npy", score)

    before_preview = _preview(mesh)
    isolated_preview = _preview(isolated)
    before_colored = _colored_mesh(
        before_preview, job_dir / "dense" / "fused.ply")
    isolated_colored = _colored_mesh(
        isolated_preview, job_dir / "dense" / "fused.ply")
    before_colored.export(out_dir / "before.glb")
    isolated_colored.export(out_dir / "isolated.glb")
    render_views(before_colored, out_dir / "before.png", title="before")
    render_views(isolated_colored, out_dir / "isolated.png", title="isolated")

    textured_path = job_dir / "mesh" / "textured.obj"
    source_glb = job_dir / "exports" / "model_hq.glb"
    if textured_path.exists():
        textured = trimesh.load(
            textured_path, force="mesh", process=False)
        if len(textured.faces) == len(selected):
            if source_glb.exists():
                shutil.copy2(source_glb, out_dir / "before_textured.glb")
            textured_isolated = textured.copy()
            textured_isolated.update_faces(~selected)
            textured_isolated.remove_unreferenced_vertices()
            textured_isolated.export(out_dir / "isolated_textured.glb")
            render_views(
                textured_isolated,
                out_dir / "isolated_textured.png",
                title="isolated textured",
            )
            stats["textured_output"] = "isolated_textured.glb"
        else:
            stats["textured_output"] = (
                f"skipped: face count {len(textured.faces)} != {len(selected)}"
            )

    if len(removed.faces):
        removed_preview = _preview(removed)
        removed_preview.visual = trimesh.visual.ColorVisuals(
            removed_preview,
            face_colors=np.tile([220, 45, 45, 255], (len(removed_preview.faces), 1)),
        )
        removed_preview.export(out_dir / "removed.glb")
        render_views(removed_preview, out_dir / "removed.png", title="removed")

    stats.update({
        "output_faces": int(len(isolated.faces)),
        "output_vertices": int(len(isolated.vertices)),
        "output_watertight": bool(isolated.is_watertight),
        "output_winding_consistent": bool(isolated.is_winding_consistent),
        "source_job": str(job_dir),
    })
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8")


def run(
    job_dir,
    out_dir,
    max_views=24,
    reuse_votes=True,
    votes_path=None,
    candidate_score=0.14,
    seed_score=0.42,
):
    import trimesh

    job_dir = Path(job_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(
        job_dir / "mesh" / "export.ply", force="mesh", process=False)
    cache = Path(votes_path).expanduser().resolve() if votes_path \
        else out_dir / "visibility_votes.npz"

    started = time.time()
    if reuse_votes and cache.exists():
        saved = np.load(cache)
        votes = {key: saved[key] for key in saved.files}
        print(f"reused {cache}", flush=True)
    else:
        votes = collect_visibility_votes(job_dir, mesh, max_views=max_views)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **votes)
    selected, score, stats = select_background_region(
        mesh,
        votes["seen"],
        votes["foreground"],
        votes["background"],
        candidate_score=candidate_score,
        seed_score=seed_score,
    )
    stats["views_used"] = int(len(votes["view_names"]))
    stats["elapsed_seconds"] = round(time.time() - started, 1)
    _write_outputs(job_dir, out_dir, mesh, selected, score, stats)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-views", type=int, default=24)
    parser.add_argument("--no-reuse-votes", action="store_true")
    parser.add_argument("--votes", help="reuse a visibility_votes.npz from another result")
    parser.add_argument("--candidate-score", type=float, default=0.14)
    parser.add_argument("--seed-score", type=float, default=0.42)
    args = parser.parse_args()
    run(
        args.job_dir,
        args.out_dir,
        max_views=args.max_views,
        reuse_votes=not args.no_reuse_votes,
        votes_path=args.votes,
        candidate_score=args.candidate_score,
        seed_score=args.seed_score,
    )


if __name__ == "__main__":
    main()
