"""Mesh-quality metrics: record-only instrumentation (2026-07-07 audit, Phase 0.1).

The section 11 score's geometry dimension is fused-point count, which saturates
on any decent capture — none of the mesh-facing roadmap work (carving changes,
base capping, RefineMesh, PatchMatch tuning) could move it in either direction.
These metrics make that work measurable: recorded per mesh stage into the stage
manifest / quality.json and compared offline by eval/. They feed no gate and
change no behavior; every call site wraps them in try/except so a metric
failure can never fail a stage.

Size-dependent numbers are bbox-diagonal-relative so they compare across
scales and print normalizations (same convention as probe_mesh.py).
"""
import numpy as np

# _printability's exact open3d self-intersection test is O(n^2); above this it
# runs on a quadric-decimated proxy instead (labelled as such — a proxy can
# hide or invent intersections near the decimation error, but it turns "we
# never look above 150k tris" into a trend that eval/ can still compare).
SELF_INTERSECT_EXACT_CAP = 150_000


def _edge_stats(m) -> dict:
    """Boundary/non-manifold structure from edge multiplicity: an interior
    manifold edge is shared by exactly 2 faces, a boundary edge by 1, a
    non-manifold edge by 3+."""
    import scipy.sparse as sp
    edges, counts = np.unique(m.edges_sorted, axis=0, return_counts=True)
    boundary = edges[counts == 1]
    n_loops = 0
    if len(boundary):
        # Boundary loops = connected components of the boundary-edge graph.
        # (Loops touching at a shared vertex merge into one — fine for a trend
        # metric; the exact loop walk is what the base-cap work will need.)
        n = int(boundary.max()) + 1
        g = sp.coo_matrix((np.ones(len(boundary)), (boundary[:, 0], boundary[:, 1])),
                          shape=(n, n))
        ncomp, lab = sp.csgraph.connected_components(g + g.T, directed=False)
        n_loops = int(len(np.unique(lab[np.unique(boundary)])))
    return {"boundary_edges": int((counts == 1).sum()),
            "boundary_loops": n_loops,
            "nonmanifold_edges": int((counts > 2).sum())}


def _triangle_quality(m) -> dict:
    """Sliver statistics: min interior angle (radians via law of cosines) and
    edge aspect. Slivers are what decimation/repair trade away silently."""
    tri = m.triangles  # (F, 3, 3)
    e = np.stack([tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]])
    L = np.linalg.norm(e, axis=2)  # (3, F) edge lengths
    a, b, c = L[0], L[1], L[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        cosines = np.stack([(b**2 + c**2 - a**2) / (2 * b * c),
                            (a**2 + c**2 - b**2) / (2 * a * c),
                            (a**2 + b**2 - c**2) / (2 * a * b)])
    angles = np.arccos(np.clip(cosines, -1.0, 1.0))
    min_angle = np.degrees(np.nanmin(angles, axis=0))
    aspect = L.max(axis=0) / np.maximum(L.min(axis=0), 1e-30)
    return {"min_angle_deg_p05": round(float(np.nanpercentile(min_angle, 5)), 3),
            "min_angle_deg_p50": round(float(np.nanpercentile(min_angle, 50)), 3),
            "edge_aspect_p95": round(float(np.percentile(aspect, 95)), 2)}


def _roughness(m, diag: float) -> dict:
    """probe_mesh.py's two roughness bands, recorded per run instead of by
    hand: 1-ring Laplacian residual (micro) and the 5-vs-45-pass band-pass
    amplitude (mid-scale MVS waviness, the cm-scale STL defect)."""
    from reconstruction_pipeline import _smooth_offsets  # loaded by then; no cycle
    v = np.asarray(m.vertices)
    f = np.asarray(m.faces)

    def smooth_field(n_pass):
        return np.column_stack([_smooth_offsets(v[:, i], f, n_pass) for i in range(3)])

    edge = float(m.edges_unique_length.mean())
    lap = float(np.linalg.norm(v - smooth_field(1), axis=1).mean() / edge)
    band = np.einsum("ij,ij->i", smooth_field(5) - smooth_field(45),
                     np.asarray(m.vertex_normals))
    wave = float(np.sqrt((band ** 2).mean()) / diag * 1000)
    return {"lap_residual_per_edge": round(lap, 5),
            "wave_amp_permille_diag": round(wave, 4)}


def _self_intersections(m) -> dict:
    import open3d as o3d

    def count(verts, faces):
        o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),
                                      o3d.utility.Vector3iVector(faces))
        return len(np.asarray(o.get_self_intersecting_triangles()))

    if len(m.faces) <= SELF_INTERSECT_EXACT_CAP:
        return {"self_intersecting_pairs": count(m.vertices, m.faces),
                "self_intersect_check": "exact"}
    o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),
                                  o3d.utility.Vector3iVector(m.faces))
    o = o.simplify_quadric_decimation(SELF_INTERSECT_EXACT_CAP)
    return {"self_intersecting_pairs": count(np.asarray(o.vertices),
                                             np.asarray(o.triangles)),
            "self_intersect_check": f"proxy_{SELF_INTERSECT_EXACT_CAP // 1000}k"}


def base_planarity(m, plane) -> float | None:
    """Raggedness of the base region in per-mille of bbox diag: RMS spread of
    along-plane-normal distance within the bottom band (1% of diag above the
    lowest point). ~0 for a flat cap; the current MeshFix organic seal reads
    well above it. Median-centred so it measures raggedness, not the offset
    between the seal and the RANSAC plane."""
    n = np.asarray(plane[:3], dtype=float)
    norm = np.linalg.norm(n)
    if norm == 0:
        return None
    n = n / norm
    diag = float(np.linalg.norm(m.extents))
    if diag <= 0:
        return None
    s = np.asarray(m.vertices) @ n + float(plane[3]) / norm
    band = s <= s.min() + 0.01 * diag
    if band.sum() < 3:
        return None
    sb = s[band]
    return round(float(np.sqrt(((sb - np.median(sb)) ** 2).mean()) / diag * 1000), 4)


def mesh_quality(m, plane=None, check_self_intersections=False) -> dict:
    """Full record-only panel for a trimesh.Trimesh. Self-intersection is
    opt-in: it's the expensive one, only worth paying on the export/STL mesh."""
    diag = float(np.linalg.norm(m.extents))
    out = {"tris": len(m.faces), "verts": len(m.vertices),
           "watertight": bool(m.is_watertight),
           "winding_consistent": bool(m.is_winding_consistent),
           "components": int(m.body_count),
           "degenerate_faces": int(len(m.faces) - m.nondegenerate_faces().sum())}
    out.update(_edge_stats(m))
    out.update(_triangle_quality(m))
    if diag > 0:
        out.update(_roughness(m, diag))
    if check_self_intersections:
        out.update(_self_intersections(m))
    if plane is not None:
        out["base_planarity_permille_diag"] = base_planarity(m, plane)
    return out


def texture_coverage(obj_path) -> dict:
    """Section 9 coverage telemetry (design doc's E501 inputs, gate off):
    measured from the textured OBJ itself, not TextureMesh logs — version-proof.
    Chart count works because OBJ loading splits vertices along UV seams, so
    face connectivity breaks exactly at chart boundaries."""
    import trimesh
    m = trimesh.load(obj_path, process=False, force="mesh")
    uv = getattr(m.visual, "uv", None)
    if uv is None or len(uv) != len(m.vertices):
        return {"textured_face_ratio": 0.0, "patches": 0}
    tri_uv = np.asarray(uv)[m.faces]  # (F, 3, 2)
    e1 = tri_uv[:, 1] - tri_uv[:, 0]
    e2 = tri_uv[:, 2] - tri_uv[:, 0]
    uv_area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    parts = trimesh.graph.connected_components(
        m.face_adjacency, min_len=1, nodes=np.arange(len(m.faces)))
    sizes = np.array([len(p) for p in parts]) if len(parts) else np.array([0])
    return {"textured_face_ratio": round(float((uv_area > 0).mean()), 4),
            "patches": int(len(parts)),
            "patch_faces_p50": int(np.percentile(sizes, 50)),
            "patch_faces_p95": int(np.percentile(sizes, 95)),
            "largest_patch_face_frac": round(float(sizes.max() / max(len(m.faces), 1)), 4),
            "uv_area_fraction": round(float(uv_area.sum()), 4)}
