"""Render a textured GLB/OBJ to PNG for texture verification.

macOS Quick Look converts GLBs to USDZ and can drop OR scramble their textures
(both observed on real outputs) — never judge a model there. This renders the
actual UV/texture data in the file, flat-shaded, from 4 angles. The pipeline
imports render_views() as its RenderTurntable stage; the CLI form verifies any
local file.

Usage: python render_glb.py model.glb [out.png]
Needs: numpy pillow matplotlib trimesh   (pip install, no GPU/browser needed)
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def _face_colors(m):
    """Flat color per face: texture sampled at the UV centroid, else vertex colors."""
    if getattr(m.visual, "uv", None) is not None:
        mat = m.visual.material
        tex = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
        if tex is not None:
            arr = np.asarray(tex.convert("RGB"))
            th, tw = arr.shape[:2]
            uv = np.asarray(m.visual.uv)[np.asarray(m.faces)].mean(axis=1)
            x = np.clip((uv[:, 0] * tw).astype(int), 0, tw - 1)
            y = np.clip(((1 - uv[:, 1]) * th).astype(int), 0, th - 1)
            return arr[y, x] / 255.0
    if getattr(m.visual, "vertex_colors", None) is not None and len(m.visual.vertex_colors):
        return np.asarray(m.visual.vertex_colors)[np.asarray(m.faces)[:, 0], :3] / 255.0
    return np.full((len(m.faces), 3), 0.7)


def render_views(m, out, title=None):
    """Painter's-algorithm orthographic views of a trimesh mesh — enough to tell
    'coherent texture' from 'camo scramble' without trusting any 3D viewer."""
    colors = _face_colors(m)
    verts, faces = np.asarray(m.vertices), np.asarray(m.faces)
    views = [((0, 1), 2, "front"), ((0, 2), 1, "top"),
             ((1, 2), 0, "side"), ((2, 0), 1, "side 2")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for ax, (axpair, depth_axis, label) in zip(axes.flat, views):
        tri = verts[faces]
        order = np.argsort(-tri[:, :, depth_axis].mean(1))
        pts = tri[order][:, :, list(axpair)]
        ax.add_collection(PolyCollection(pts, facecolors=colors[order], edgecolors="none"))
        ax.set_xlim(pts[..., 0].min(), pts[..., 0].max())
        ax.set_ylim(pts[..., 1].min(), pts[..., 1].max())
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{title or ''} {label}".strip())
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    import trimesh
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".render.png")
    m = trimesh.load(src, force="mesh")
    render_views(m, out, title=src.name)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
