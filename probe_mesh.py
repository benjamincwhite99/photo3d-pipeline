"""Print/geometry instrument: printability + roughness metrics for any mesh file.

Usage: python probe_mesh.py mesh_a.stl [mesh_b.ply ...]

The before/after tool for geometry changes. Metrics are size-relative so they
compare across scales/normalizations:
  lap_residual_per_edge   mean |v - mean(1-ring)| / mean edge length — the
                          micro-roughness number from SESSION-NOTES-2026-07-03.
  wave_amp_permille_diag  RMS along-normal amplitude of the band between light
                          (5-pass) and heavy (45-pass) 1-ring smoothing, in
                          per-mille of bbox diag — the mid-scale MVS waviness.
"""
import sys

import numpy as np
import trimesh

from reconstruction_pipeline import _printability, _smooth_offsets


def _smooth_field(v, tris, n_pass):
    return np.column_stack([_smooth_offsets(v[:, i], tris, n_pass) for i in range(3)])


def probe(path: str):
    m = trimesh.load(path, force="mesh")  # process=True: merges STL triangle soup
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    diag = float(np.linalg.norm(m.extents))
    edge = float(m.edges_unique_length.mean())
    lap = float(np.linalg.norm(v - _smooth_field(v, f, 1), axis=1).mean() / edge)
    band = np.einsum("ij,ij->i", _smooth_field(v, f, 5) - _smooth_field(v, f, 45),
                     np.asarray(m.vertex_normals))
    wave = float(np.sqrt((band ** 2).mean()) / diag * 1000)

    print(f"== {path}")
    print(f"  tris={len(f):,}  verts={len(v):,}  dims={np.round(m.extents, 2).tolist()}")
    for k, val in _printability(m).items():
        print(f"  {k}: {val}")
    print(f"  lap_residual_per_edge: {lap:.4f}")
    print(f"  wave_amp_permille_diag: {wave:.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        probe(p)
