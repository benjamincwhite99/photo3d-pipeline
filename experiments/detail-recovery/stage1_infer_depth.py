"""Stage 1 (inference half) of DETAIL-RECOVERY-EXPERIMENT.md.

Runs Depth-Anything-V2-Small (Apache-2.0 — the Base/Large checkpoints are
CC-BY-NC, do not swap them in) on each photo and saves the raw relative-depth
prediction as .npy. Torch-only process: open3d and torch both bundle libomp on
macOS and abort if imported together, so geometry lives in stage1_residual.py.

Usage: python stage1_infer_depth.py <images_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import pipeline

images_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"
pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf",
                device=device)

for f in sorted(images_dir.glob("*.jpg")):
    img = Image.open(f)
    pred = pipe(img)["predicted_depth"]  # relative, disparity-like (bigger = closer)
    pred = torch.nn.functional.interpolate(
        pred[None, None].float(), size=(img.height, img.width),
        mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
    np.save(out_dir / f"{f.stem}.npy", pred.astype(np.float32))
    print(f"{f.name}: pred {pred.shape} range [{pred.min():.2f}, {pred.max():.2f}]")
print("inference done")
