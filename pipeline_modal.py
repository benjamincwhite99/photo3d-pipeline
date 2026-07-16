"""
Modal app for the photo/video -> 3D reconstruction pipeline.

Runs the stage graph from photo-video-to-3d-pipeline-design.md remotely on a
Modal GPU (L4 24GB — same class the spec's pipeline was tuned for, section 14).
The container replaces the spec's local 5070 Ti box; the pipeline code and
artifact layout are identical, so it also runs locally (see README).

Usage:
    modal run pipeline_modal.py --input ./test_video.mp4
    modal run pipeline_modal.py --input ./test_photos.zip --tier full
    modal run pipeline_modal.py --input ./video.mp4 --tier print --stage2-run-id baseline-a
    modal run pipeline_modal.py --input ./photo_folder/
"""

import io
import json
import uuid
import zipfile
from pathlib import Path

import modal

app = modal.App("photo3d-pipeline")

# All job artifacts persist here in the section 12 layout: jobs/{job_id}/...
volume = modal.Volume.from_name("photo3d-jobs", create_if_missing=True)

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

# OpenMVS is built CPU-only (TextureMesh/InterfaceCOLMAP are CPU-dominant; dense MVS
# runs on COLMAP's CUDA PatchMatch instead — spec section 2 stage 20 allows either).
# Build failure is tolerated: the pipeline falls back to vertex-color texturing.
# Everything below is pinned to the exact state of the last known-good image
# (probed 2026-07-02): unpinned clones/tags already broke builds twice overnight.
OPENMVS_COMMIT = "4694dedd9cc09852b6194bf425c45c5a91d4ba1c"
VCG_COMMIT = "658ba36d0a5666650da6e066b4794efc5a463407"
OPENMVS_BUILD = (
    'bash -c "set -x; ('
    # CGAL 6 (header-only): master uses CGAL-6 header names; Ubuntu 24.04 has 5.6
    "wget -q https://github.com/CGAL/cgal/releases/download/v6.0.1/CGAL-6.0.1.tar.xz "
    "  -O /opt/cgal.tar.xz && tar -xf /opt/cgal.tar.xz -C /opt && "
    "cmake -S /opt/CGAL-6.0.1 -B /opt/CGAL-6.0.1/build && "
    "cmake --install /opt/CGAL-6.0.1/build && "
    "git clone https://github.com/cdcseacave/VCG.git /opt/vcglib && "
    f"git -C /opt/vcglib checkout {VCG_COMMIT} && "
    # master-era commit, not v2.3.0: the 2.3.0 tag buffer-overflows under Ubuntu
    # 24.04's fortified glibc (seen in both InterfaceCOLMAP and TextureMesh)
    "git clone --recursive "
    "  https://github.com/cdcseacave/openMVS.git /opt/openmvs && "
    f"git -C /opt/openmvs checkout {OPENMVS_COMMIT} && "
    "git -C /opt/openmvs submodule update --init --recursive && "
    # We need InterfaceCOLMAP + TextureMesh + RefineMesh: drop the SFM lib (pulls
    # TinyEXIF/TinyNPY/PoseLib/Ceres) and the two apps that link it.
    "sed -i '/ADD_SUBDIRECTORY(SFM)/d' /opt/openmvs/libs/CMakeLists.txt && "
    "sed -i '/CreateStructure/d;/ExtractKeyframes/d' /opt/openmvs/apps/CMakeLists.txt && "
    # Ubuntu 24.04 has OpenCV 4.6; master uses the 4.7+ JPEG-XL constant in a
    # .jxl write path we never exercise.
    "sed -i 's/IMWRITE_JPEGXL_QUALITY/IMWRITE_JPEG_QUALITY/' /opt/openmvs/libs/Common/Types.inl && "
    "cmake -S /opt/openmvs -B /opt/openmvs/build -DCMAKE_BUILD_TYPE=Release "
    "  -DVCG_ROOT=/opt/vcglib -DCGAL_DIR=/usr/local/lib/cmake/CGAL "
    "  -DOpenMVS_USE_CUDA=OFF -DOpenMVS_BUILD_VIEWER=OFF "
    "  -DOpenMVS_USE_PYTHON=OFF -DOpenMVS_ENABLE_TESTS=OFF && "
    "cmake --build /opt/openmvs/build -j$(nproc) && "
    "test -x /opt/openmvs/build/bin/RefineMesh"
    ') || touch /opt/OPENMVS_BUILD_FAILED"'
)

image = (
    # Official COLMAP image: CUDA-enabled colmap, pinned by digest ('latest'
    # silently rebased to Ubuntu 24.04 once already and broke the OpenMVS build).
    # Digest = colmap/colmap:latest as of 2026-07-02.
    modal.Image.from_registry(
        "colmap/colmap@sha256:d00cb6114892b9cdd3c3e01d6028eab8fdf4d0c762d6046f1673183ab99e65d2",
        add_python="3.11")
    .apt_install(
        "ffmpeg", "git", "cmake", "build-essential", "zip", "wget",
        # OpenMVS build deps (all-dev: master's cmake wants boost_exception et al.)
        "libboost-all-dev", "libnanoflann-dev", "libtinyxml2-dev",
        "libeigen3-dev", "libopencv-dev", "libcgal-dev",
        "libpng-dev", "libjpeg-dev", "libtiff-dev", "libglu1-mesa-dev",
    )
    .run_commands(OPENMVS_BUILD)
    .pip_install(
        # All pinned to the probed versions of the last known-good image
        # (2026-07-02); unpinned pymeshfix changing across rebuilds cost a night.
        "numpy==1.26.4", "opencv-python-headless==4.10.0.84",
        "pillow==12.3.0", "pillow-heif==1.4.0", "imagehash==4.3.2",
        "trimesh==4.12.2", "scipy==1.17.1", "networkx==3.6.1", "open3d==0.18.0",
        "rembg==2.0.69", "onnxruntime==1.27.0", "pycolmap==4.1.0",
        "pymeshfix==0.18.1", "matplotlib==3.9.4",
        "scikit-image==0.24.0",
    )
    # Bake the rembg isnet weights into the image (avoids a ~180MB download per container)
    .run_commands('python -c "from rembg import new_session; new_session(\'isnet-general-use\')"')
    .env({"PATH": "/opt/openmvs/build/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"})
    .add_local_python_source("reconstruction_pipeline")
    .add_local_python_source("render_glb")
    .add_local_dir("colmap-trellis/stage2", remote_path="/root/stage2")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=6 * 3600,  # full tier (200 frames, dense 1600px) can pass 3h on L4
    volumes={"/data": volume},
)
def process_job(job_id: str, filename: str, data: bytes, params: dict) -> dict:
    """Run the full pipeline for one upload; artifacts persist on the volume."""
    from reconstruction_pipeline import run_job

    job_dir = Path("/data/jobs") / job_id
    raw = job_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / filename).write_bytes(data)

    try:
        report = run_job(job_dir, params, checkpoint=volume.commit)
    finally:
        volume.commit()  # persist logs/partial artifacts even on crash

    # Return the deliverables (preview, exports, reports, metadata, logs) for local
    # download; heavy intermediates (frames/, dense/, mesh/) stay on the volume.
    files, total = {}, 0
    for sub in ("preview", "exports", "reports", "metadata", "logs", "stage2"):
        d = job_dir / sub
        if not d.exists():
            continue
        for f in sorted(d.rglob("*")):
            if f.is_file() and total + f.stat().st_size < 800 * 2**20:
                files[str(f.relative_to(job_dir))] = f.read_bytes()
                total += f.stat().st_size
    return {"report": report, "files": files}


def _pack_folder(folder: Path) -> bytes:
    """Zip a local photo folder in memory for upload."""
    buf = io.BytesIO()
    photos = sorted(f for f in folder.rglob("*")
                    if f.suffix.lower() in PHOTO_EXTS and not f.name.startswith("._"))
    if not photos:
        raise SystemExit(f"No photos found in {folder} (looked for {sorted(PHOTO_EXTS)})")
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for f in photos:
            z.write(f, f.name)
    return buf.getvalue()


@app.local_entrypoint()
def main(input: str, tier: str = "preview", job_id: str = "", surface: str = "auto",
         target_size_mm: float = 100.0, dense_profile: str = "fusion_strict",
         sam2_carve_profile: str = "off", base_cap: str = "off",
         coverage_selection: str = "off", stage2_lossless_frames: bool = False,
         stage2_run_id: str = "", stage2_profile: str = "baseline",
         stage2_execute: bool = False, stage2_native_max: str = "2400",
         stage2_base_triangles: int = 80_000, stage2_target_triangles: int = 120_000,
         stage2_evidence_per_view: int = 12_000, stage2_sdf_resolution: int = 256,
         stage2_evaluation_max_size: int = 512,
         stage2_known_distance_mm: float | None = None,
         stage2_scale_point_a: str = "", stage2_scale_point_b: str = "",
         stage2_scale_uncertainty_mm: float | None = None):
    src = Path(input).expanduser()
    if not src.exists():
        raise SystemExit(f"Input not found: {src}")

    if src.is_dir():
        filename, data = "photos.zip", _pack_folder(src)
    elif src.suffix.lower() in VIDEO_EXTS or src.suffix.lower() == ".zip" \
            or src.suffix.lower() in PHOTO_EXTS:
        filename, data = src.name, src.read_bytes()
    else:
        raise SystemExit(f"Unsupported input type: {src.suffix} "
                         f"(use a video, a photo ZIP, or a photo folder)")

    job_id = job_id or uuid.uuid4().hex[:8]
    if stage2_execute and not stage2_run_id:
        stage2_run_id = "stage2-core"
    native_limit = stage2_native_max if stage2_native_max == "native" else int(stage2_native_max)
    print(f"Job {job_id}: uploading {filename} ({len(data)/2**20:.1f} MB), tier={tier}")
    result = process_job.remote(job_id, filename, data,
                                {"tier": tier, "surface": surface,
                                 "target_size_mm": target_size_mm,
                                 "dense_profile": dense_profile,
                                 "sam2_carve_profile": sam2_carve_profile,
                                 "base_cap": base_cap,
                                 "coverage_selection": coverage_selection,
                                 "stage2_lossless_frames": stage2_lossless_frames,
                                 "stage2_run_id": stage2_run_id,
                                 "stage2_profile": stage2_profile,
                                 "stage2_execute": stage2_execute,
                                 "stage2_native_max": native_limit,
                                 "stage2_base_triangles": stage2_base_triangles,
                                 "stage2_target_triangles": stage2_target_triangles,
                                 "stage2_evidence_per_view": stage2_evidence_per_view,
                                 "stage2_sdf_resolution": stage2_sdf_resolution,
                                 "stage2_evaluation_max_size": stage2_evaluation_max_size,
                                 "stage2_known_distance_mm": stage2_known_distance_mm,
                                 "stage2_scale_point_a": stage2_scale_point_a or None,
                                 "stage2_scale_point_b": stage2_scale_point_b or None,
                                 "stage2_scale_uncertainty_mm": stage2_scale_uncertainty_mm})

    out_dir = Path("outputs") / job_id
    for rel, blob in result["files"].items():
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)

    r = result["report"]
    print("\n" + "=" * 60)
    print(f"Job {job_id}: {r['status'].upper()}  —  quality {r['score']}/100 ({r['badge']})")
    if r.get("error"):
        print(f"Failed at {r['error']['stage']} [{r['error']['code']}]: "
              f"{r['error']['user_message']}")
    for w in r.get("warnings", []):
        print(f"  warning: {w}")
    print(f"Outputs written to {out_dir}/")
    for key in ("preview/model.glb", "exports/model_hq.glb", "exports/zips/all_formats.zip",
                "reports/quality.json"):
        if (out_dir / key).exists():
            print(f"  - {key} ({(out_dir / key).stat().st_size/2**20:.1f} MB)")
    print(f"Full intermediates (frames, depth maps, meshes) remain on the Modal volume:")
    print(f"  modal volume get photo3d-jobs jobs/{job_id} ./outputs/{job_id}-full")
