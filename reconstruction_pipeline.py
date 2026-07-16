"""
Photo/video -> 3D reconstruction pipeline core.

Implements the stage graph from photo-video-to-3d-pipeline-design.md (sections 2/5),
run sequentially in one process: the spec's lanes serialize anyway on a single GPU
(section 4), and stage boundaries are preserved 1:1 so each function can become a
separate worker later.

Stack per section 18, with the spec's own permissive substitutions (section 2 stage 20,
section 3 path 2) where noted:
  COLMAP (SIFT-GPU + sequential/exhaustive matching + incremental mapper)
  -> COLMAP PatchMatch + stereo_fusion (dense; spec allows COLMAP or OpenMVS here)
  -> Open3D screened Poisson + density trim (spec default meshing path)
  -> trimesh cleanup / artifact removal / hole fill / Taubin smooth / decimation
  -> OpenMVS TextureMesh (MRF texturing; vertex-color fallback if unavailable)
  -> GLB preview + OBJ/STL/PLY exports + section 11 quality report.

Artifact layout is exactly section 12. Error codes are section 15.
"""

import json
import re
import shutil
import subprocess
import time
import traceback
import zipfile
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".webp", ".bmp"}

# Section 4 "Quality modes". dense_max maps the spec's MVS resolution levels onto
# COLMAP PatchMatch max_image_size.
TIERS = {
    "preview": dict(work_res=1600, max_frames=100, dense_max=1000, poisson_depth=9,
                    export_tris=300_000, preview_tris=100_000, atlas=2048),
    "full": dict(work_res=1920, max_frames=200, dense_max=1600, poisson_depth=10,
                 export_tris=500_000, preview_tris=150_000, atlas=4096),
    # STL-quality geometry at preview-intake cost: 100 frames, but dense/meshing
    # at full-tier settings. Measured 2026-07-03: cm-scale STL waviness is dense
    # resolution starvation (a data problem), so this is the tier that fixes it.
    "print": dict(work_res=1920, max_frames=100, dense_max=1600, poisson_depth=10,
                  export_tris=500_000, preview_tris=150_000, atlas=4096),
}

DENSE_PROFILES = {
    # Legacy production behavior retained as the one-switch rollback profile.
    "default": {"patch_match": {}, "fusion": {}},
    "patchmatch_detail": {
        "patch_match": {
            "PatchMatchStereo.window_radius": 7,
            "PatchMatchStereo.num_samples": 25,
            "PatchMatchStereo.num_iterations": 7,
        },
        "fusion": {},
    },
    "patchmatch_strict": {
        "patch_match": {
            "PatchMatchStereo.geom_consistency_regularizer": 0.5,
            "PatchMatchStereo.filter_min_ncc": 0.1,
            "PatchMatchStereo.filter_min_num_consistent": 3,
        },
        "fusion": {},
    },
    "fusion_strict": {
        "patch_match": {},
        "fusion": {
            "StereoFusion.max_reproj_error": 1.5,
            "StereoFusion.max_depth_error": 0.005,
            "StereoFusion.max_normal_error": 5,
        },
    },
    # Stage 2 composed experiment: preserve the accepted strict-fusion limits
    # while also using the larger PatchMatch window/sample/iteration budget.
    "detail_strict": {
        "patch_match": {
            "PatchMatchStereo.window_radius": 7,
            "PatchMatchStereo.num_samples": 25,
            "PatchMatchStereo.num_iterations": 7,
        },
        "fusion": {
            "StereoFusion.max_reproj_error": 1.5,
            "StereoFusion.max_depth_error": 0.005,
            "StereoFusion.max_normal_error": 5,
        },
    },
}

DEFAULT_DENSE_PROFILE = "fusion_strict"

SAM2_CARVE_PROFILES = {
    # "off" means no Phase 2 SAM2 experiment: preserve the legacy conservative
    # mask carve that already exists in the pipeline.
    "off": {"requires_sam2": False, "seen_min": 3, "inside_frac": 0.50,
            "dilation_divisor": 50},
    "sam2_tight": {"requires_sam2": True, "seen_min": 3, "inside_frac": 0.60,
                   "dilation_divisor": 67},
    "sam2_aggressive": {"requires_sam2": True, "seen_min": 2, "inside_frac": 0.60,
                        "dilation_divisor": 100},
}

BASE_CAP_MODES = {"off", "auto"}
COVERAGE_SELECTION_MODES = {"off", "flow_bins"}


def _profile_flags(profile: dict, section: str) -> str:
    return " ".join(f"--{k} {v}" for k, v in profile.get(section, {}).items())


def _active_profiles(params: dict) -> dict:
    return {
        "dense_profile": params.get("dense_profile", DEFAULT_DENSE_PROFILE),
        "sam2_carve_profile": params.get("sam2_carve_profile", "off"),
        "base_cap": params.get("base_cap", "off"),
        "coverage_selection": params.get("coverage_selection", "off"),
        "stage2_lossless_frames": bool(params.get("stage2_lossless_frames", False)),
        "stage2_run_id": params.get("stage2_run_id") or None,
        "stage2_execute": bool(params.get("stage2_execute", False)),
        "stage2_native_max": params.get("stage2_native_max", 2400),
    }


def _image_files(directory: Path):
    """All image files in deterministic order (Stage 2 geometry may use PNG)."""
    return sorted(p for p in Path(directory).iterdir()
                  if p.is_file() and p.suffix.lower() in PHOTO_EXTS)


# Section 5 progress contributions (mask/splat stages not implemented in MVP).
PROGRESS = {
    "ValidateInput": 2, "ExtractVideoFrames": 4, "ScoreImages": 3, "SelectBestFrames": 3,
    "NormalizeImages": 2, "RunSfM": 15, "RunBundleAdjustment": 4, "GenerateSparseCloud": 2,
    "RunDenseReconstruction": 18, "GenerateMasks": 4, "FuseDepthMaps": 6, "GenerateMesh": 8, "CleanMesh": 3,
    "RemoveArtifacts": 3, "FillHoles": 2, "DecimateMesh": 3, "GenerateTextures": 10,
    "GenerateTextureAtlas": 4, "GeneratePreviewGLB": 3, "RenderTurntable": 1,
    "GenerateExports": 3, "PackageResults": 1, "GenerateQualityReport": 1,
    "RunStage2Core": 1,
}

USER_LABELS = {
    "ValidateInput": "Checking your upload", "ExtractVideoFrames": "Analyzing video",
    "ScoreImages": "Analyzing video", "SelectBestFrames": "Analyzing video",
    "NormalizeImages": "Analyzing video", "RunSfM": "Solving camera positions",
    "RunBundleAdjustment": "Solving camera positions", "GenerateSparseCloud": "Solving camera positions",
    "RunDenseReconstruction": "Building geometry", "GenerateMasks": "Isolating the object",
    "FuseDepthMaps": "Building geometry",
    "GenerateMesh": "Building geometry", "CleanMesh": "Building geometry",
    "RemoveArtifacts": "Building geometry", "FillHoles": "Building geometry",
    "DecimateMesh": "Building geometry", "GenerateTextures": "Painting textures",
    "GenerateTextureAtlas": "Painting textures", "GeneratePreviewGLB": "Packaging files",
    "RenderTurntable": "Packaging files",
    "GenerateExports": "Packaging files", "PackageResults": "Packaging files",
    "GenerateQualityReport": "Packaging files",
    "RunStage2Core": "Building the evidence-accounted candidate",
}


class StageError(Exception):
    """Section 15 error: code + capture-language user message."""

    def __init__(self, code, user_message, dev="", transient=False):
        super().__init__(f"{code}: {user_message}")
        self.code = code
        self.user_message = user_message
        self.dev = dev
        self.transient = transient


class Ctx:
    def __init__(self, job_dir: Path, params: dict):
        self.job_dir = Path(job_dir).resolve()
        self.params = {
            "dense_profile": DEFAULT_DENSE_PROFILE,
            "sam2_carve_profile": "off",
            "base_cap": "off",
            "coverage_selection": "off",
            **params,
        }
        if self.params["dense_profile"] not in DENSE_PROFILES:
            raise ValueError(f"unknown dense_profile: {self.params['dense_profile']}")
        if self.params["sam2_carve_profile"] not in SAM2_CARVE_PROFILES:
            raise ValueError(f"unknown sam2_carve_profile: {self.params['sam2_carve_profile']}")
        if self.params["base_cap"] not in BASE_CAP_MODES:
            raise ValueError(f"unknown base_cap: {self.params['base_cap']}")
        if self.params["coverage_selection"] not in COVERAGE_SELECTION_MODES:
            raise ValueError(f"unknown coverage_selection: {self.params['coverage_selection']}")
        if self.params.get("stage2_execute") and not self.params.get("stage2_run_id"):
            raise ValueError("stage2_execute requires a stage2_run_id")
        self.tier = dict(TIERS[self.params.get("tier", "preview")])
        self.input_type = None          # "video" | "photos"
        self.video_path = None
        self.metrics = {}               # stage -> metrics dict
        self.timings = {}               # stage -> seconds
        self.stage_status = {}          # stage -> succeeded|failed|skipped|cached
        self.warnings = []              # user-facing warning strings
        self.errors = []                # {stage, code, user_message, dev}
        self.texture_mode = None        # "mrf" | "vertex" | None
        self.done_pct = 0.0             # set by run_job before each stage; lets a
                                         # stage print its own intra-stage progress

    def d(self, *parts) -> Path:
        p = self.job_dir.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def warn(self, msg):
        if msg not in self.warnings:
            self.warnings.append(msg)
            print(f"    warning: {msg}")


def _stage2_import_path() -> None:
    """Expose the nested experiment package to the parent pipeline locally.

    Modal copies it directly to /root/stage2, while a source checkout keeps it
    under colmap-trellis/stage2.
    """
    nested = Path(__file__).resolve().parent / "colmap-trellis"
    if nested.is_dir() and str(nested) not in sys.path:
        sys.path.insert(0, str(nested))


def _parse_stage2_point(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = [float(part) for part in value.split(",")]
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Stage 2 scale points must be finite x,y,z triples")
    return point.tolist()


def _stage2_scale_record(params: dict):
    _stage2_import_path()
    from stage2.contracts import ScaleMethod, ScaleRecord
    distance = params.get("stage2_known_distance_mm")
    point_a = _parse_stage2_point(params.get("stage2_scale_point_a"))
    point_b = _parse_stage2_point(params.get("stage2_scale_point_b"))
    if distance is None and point_a is None and point_b is None:
        return ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN).validate()
    if distance is None or point_a is None or point_b is None:
        raise ValueError("Known scale requires distance-mm and both picked mesh points")
    return ScaleRecord(ScaleMethod.KNOWN_DIMENSION, known_distance_mm=float(distance),
                       point_a=point_a, point_b=point_b,
                       uncertainty_mm=params.get("stage2_scale_uncertainty_mm")).validate()


def _bootstrap_stage2(ctx: Ctx) -> None:
    """Create an immutable isolated run after frame selection, before geometry.

    This is deliberately a narrow hook: it reserves experiment held-outs and
    records scale/input provenance, but does not insert experimental algorithms
    into the production stage list.
    """
    run_id = ctx.params.get("stage2_run_id")
    if not run_id:
        return
    _stage2_import_path()
    from stage2.frame_selection import reserve_held_out
    from stage2.runner import Stage2Runner
    selected_dir = ctx.job_dir / "selected_frames" / "originals"
    run_root = ctx.job_dir / "stage2" / "runs" / run_id
    existing_manifest = run_root / "manifest.json"
    archived = _image_files(run_root / "heldout_frames") if (run_root / "heldout_frames").is_dir() else []
    if existing_manifest.is_file():
        held_names = json.loads(existing_manifest.read_text()).get("held_out_frames", [])
        held_out = [run_root / "heldout_frames" / name for name in held_names]
        missing = [str(path) for path in held_out if not path.is_file()]
        if missing:
            raise RuntimeError(f"Stage 2 held-out archive is incomplete: {missing}")
    elif archived:
        held_out = archived
    else:
        selected = _image_files(selected_dir)
        # A resumed Stage 2 run may reuse an already-built geometry workspace.
        # In that case the only valid held-outs are the selected frames that
        # were physically absent from that workspace; reselecting from the now
        # available pose graph would create leakage against cached geometry.
        geometry_dir = ctx.job_dir / "selected_frames" / "stage2_geometry_native"
        geometry_names = {path.name for path in _image_files(geometry_dir)} \
            if ctx.params.get("stage2_execute") and geometry_dir.is_dir() else set()
        excluded_by_workspace = [path for path in selected if path.name not in geometry_names]
        if geometry_names and 2 <= len(excluded_by_workspace) <= 4:
            chosen = excluded_by_workspace
        else:
            chosen = reserve_held_out(ctx.job_dir, selected, count=4, minimum=2)
        held_dir = run_root / "heldout_frames"
        held_dir.mkdir(parents=True, exist_ok=True)
        held_out = []
        for source in chosen:
            destination = held_dir / source.name
            shutil.copy2(source, destination)
            held_out.append(destination)
    raw_inputs = sorted(path for path in (ctx.job_dir / "raw").iterdir() if path.is_file())
    runner = Stage2Runner(
        ctx.job_dir, run_id, profile=ctx.params.get("stage2_profile", "baseline"),
        held_out_frames=[path.name for path in held_out], seeds=[0, 1, 2, 3],
        scale=_stage2_scale_record(ctx.params), input_paths=raw_inputs + held_out,
        code_paths=ctx.params.get("stage2_code_paths"),
    )
    runner.run()
    ctx.metrics["Stage2Bootstrap"] = {
        "run_id": run_id, "held_out_frames": [path.name for path in held_out],
        "manifest": f"stage2/runs/{run_id}/manifest.json",
        "note": "production control may use these frames; Stage 2 candidate DAGs must exclude them",
    }

def jwrite(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def sh(ctx: Ctx, stage: str, cmd: str, cwd=None):
    """Run a subprocess, streaming output to logs/{stage}.log (section 4 log discipline)."""
    log = ctx.d("logs") / f"{stage}.log"
    with open(log, "a") as lf:
        lf.write(f"\n$ {cmd}\n")
        lf.flush()
        p = subprocess.run(cmd, shell=True, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = "".join(open(log, errors="replace").readlines()[-30:])
        raise RuntimeError(f"command failed (rc={p.returncode}): {cmd}\n--- log tail ---\n{tail}")


# patch_match_stereo (the slow half of RunDenseReconstruction) has no progress
# signal of its own in the [pct%] stage log — it runs as one long subprocess,
# so gui/server.py sees 0% for the whole stage (often 10-20+ min). COLMAP does
# print "Processing view N / M" per-view to its own stdout though, so tail
# that here and turn it into the same [pct%] format the GUI already parses.
DENSE_VIEW_RE = re.compile(r"Processing view (\d+)\s*/\s*(\d+)")


def sh_dense_progress(ctx: Ctx, stage: str, cmd: str, cwd=None):
    """Like sh(), but also emits incremental [pct%] progress on real stdout by
    tailing COLMAP's own per-view log lines, scaled within this stage's slice
    of the overall progress bar (ctx.done_pct .. +PROGRESS[stage])."""
    log = ctx.d("logs") / f"{stage}.log"
    base_pct = ctx.done_pct
    weight = PROGRESS.get(stage, 0)
    label = USER_LABELS.get(stage, stage)
    last_shown = -1
    with open(log, "a") as lf:
        lf.write(f"\n$ {cmd}\n")
        lf.flush()
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            m = DENSE_VIEW_RE.search(line)
            if m:
                done, total = int(m.group(1)), int(m.group(2))
                pct = base_pct + weight * (done / total if total else 0)
                shown = int(pct)
                if shown != last_shown:
                    last_shown = shown
                    print(f"[{pct:5.1f}%] {stage} — {label} ({done}/{total} views) ...", flush=True)
        p.wait()
    if p.returncode != 0:
        tail = "".join(open(log, errors="replace").readlines()[-30:])
        raise RuntimeError(f"command failed (rc={p.returncode}): {cmd}\n--- log tail ---\n{tail}")


def _load_image_bgr(path: Path):
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"unreadable image: {path}")
    return img


def _record_mesh_quality(ctx: Ctx, stage: str, m, **kw):
    """Record-only mesh metrics (2026-07-07 audit Phase 0.1) into the stage
    manifest / quality.json — the section 11 geometry dimension saturates on
    point count, so these are what eval/ compares instead. Never fails the
    stage: a metric bug must not cost a paid run."""
    try:
        from mesh_metrics import mesh_quality
        return mesh_quality(m, **kw)
    except Exception as e:
        (ctx.d("logs") / f"{stage}.log").open("a").write(f"\nmesh metrics failed: {e}\n")
        return None


# --------------------------------------------------------------------------- #
# Phase A — Intake (section 2, stages 1-11)
# --------------------------------------------------------------------------- #

def validate_input(ctx: Ctx):
    raw = ctx.d("raw")
    files = [f for f in raw.rglob("*") if f.is_file() and not f.name.endswith(".json")]
    if not files:
        raise StageError("E101", "We couldn't read your upload — no input file found.")

    # Expand a photo ZIP in place.
    zips = [f for f in files if f.suffix.lower() == ".zip"]
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(raw / "photos")
        files = [f for f in raw.rglob("*") if f.is_file() and f.suffix.lower() != ".zip"]

    videos = [f for f in files if f.suffix.lower() in VIDEO_EXTS]
    photos = sorted(f for f in files if f.suffix.lower() in PHOTO_EXTS
                    and not f.name.startswith("._"))

    if videos:
        ctx.input_type, ctx.video_path = "video", videos[0]
        probe = subprocess.run(
            f'ffprobe -v error -print_format json -show_format -show_streams "{videos[0]}"',
            shell=True, capture_output=True, text=True)
        if probe.returncode != 0:
            raise StageError("E101", "We couldn't read your upload — please use MP4 (H.264/HEVC) "
                             "or JPG/HEIC/PNG.", dev=probe.stderr[-2000:])
        meta = json.loads(probe.stdout)
        duration = float(meta["format"].get("duration", 0))
        vstreams = [s for s in meta["streams"] if s.get("codec_type") == "video"]
        if not vstreams:
            raise StageError("E101", "That file doesn't contain a video stream.")
        if duration < 10:
            raise StageError("E102", "Please upload at least 20 photos or a 20+ second video "
                             "circling the subject.", dev=f"duration={duration:.1f}s")
        if duration > 600:
            raise StageError("E101", "That video is too long (max 10 minutes). Trim it to the "
                             "20-90 seconds where you circle the subject.")
        info = {"input_type": "video", "video": str(videos[0]), "duration_s": duration,
                "codec": vstreams[0].get("codec_name"),
                "resolution": [vstreams[0].get("width"), vstreams[0].get("height")]}
    elif photos:
        if len(photos) < 12:  # section 7 hard floor
            raise StageError("E102", "Please upload at least 20 photos or a 20+ second video "
                             "circling the subject.", dev=f"count={len(photos)}")
        if len(photos) > 500:
            raise StageError("E101", "Too many photos (max 500). 60-120 well-spaced shots work best.")
        ctx.input_type = "photos"
        info = {"input_type": "photos", "count": len(photos), "photos": [str(p) for p in photos]}
    else:
        raise StageError("E101", "We couldn't read your upload — please use MP4 (H.264/HEVC) "
                         "or JPG/HEIC/PNG photos (optionally zipped).")

    jwrite(ctx.job_dir / "metadata" / "validation.json", info)
    return {"outputs": ["metadata/validation.json"], **{k: v for k, v in info.items() if k != "photos"}}


def extract_video_frames(ctx: Ctx):
    frames = ctx.d("frames")
    duration = ctx.metrics["ValidateInput"]["duration_s"]
    # Section 6: 200-500 candidates at 3-5 fps adaptive.
    fps = float(np.clip(300.0 / duration, 1.0, 6.0))
    lossless = bool(ctx.params.get("stage2_lossless_frames", False))
    extension = "png" if lossless else "jpg"
    output_options = "-compression_level 3" if lossless else "-qscale:v 2"
    try:
        sh(ctx, "ExtractVideoFrames",
           f'ffmpeg -y -flags2 +export_mvs -i "{ctx.video_path}" -vf fps={fps:.3f} '
           f'-vsync 0 {output_options} "{frames}/f_%06d.{extension}"')
    except RuntimeError as e:
        raise StageError("E101", "We had trouble reading your video. Try re-recording or "
                         "exporting at standard settings.", dev=str(e)[-2000:], transient=True)
    n = len(list(frames.glob(f"f_*.{extension}")))
    if n < 20:
        raise StageError("E102", "The video was too short or unreadable — we couldn't extract "
                         "enough frames.", dev=f"extracted={n}")
    jwrite(ctx.job_dir / "metadata" / "frames_index.json",
           {"fps": fps, "candidates": n, "duration_s": duration,
            "format": extension, "lossless_after_decode": lossless})
    # ponytail: pass-2 local-best-frame re-decode (section 6) not implemented; add when
    # video texture sharpness measurably lags photo sets.
    return {"outputs": ["frames/"], "candidates": n, "fps": fps,
            "format": extension, "lossless_after_decode": lossless}


def _ingest_photos_as_frames(ctx: Ctx):
    """Copy/convert raw photos into frames/ as JPEG so downstream is input-agnostic."""
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    frames = ctx.d("frames")
    photos = [Path(p) for p in json.loads((ctx.job_dir / "metadata" / "validation.json").read_text())["photos"]]
    kept = 0
    for i, p in enumerate(sorted(photos)):
        try:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            img.save(frames / f"p_{i:06d}.jpg", quality=97)
            kept += 1
        except Exception:
            ctx.warn(f"Skipped one unreadable photo ({p.name}).")
    if kept < 12:
        raise StageError("E101", "Most photos couldn't be read. Please re-export as JPG or HEIC.")
    return kept


def score_images(ctx: Ctx):
    import cv2
    import imagehash
    from PIL import Image

    frames = ctx.d("frames")
    if ctx.input_type == "photos" and not _image_files(frames):
        _ingest_photos_as_frames(ctx)

    scores = {}
    for f in _image_files(frames):
        img = _load_image_bgr(f)
        h, w = img.shape[:2]
        scale = 1280.0 / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast_var = float(gray.var())
        scores[f.name] = {
            "sharpness": lap_var,
            # Phase 1.4 telemetry only: contrast-normalized sharpness can be A/B'd
            # later without changing today's proven frame-selection behavior.
            "sharpness_norm": float(lap_var / max(contrast_var, 1.0)),
            "tenengrad": float((gx ** 2 + gy ** 2).mean()),
            "mean_lum": float(gray.mean()),
            "clip_hi": float((gray > 250).mean()),
            "clip_lo": float((gray < 5).mean()),
            "phash": str(imagehash.phash(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))),
            "keypoints": len(cv2.ORB_create(2000).detect(gray)),
        }
    jwrite(ctx.job_dir / "metadata" / "frame_scores.json", scores)
    sharp = [s["sharpness"] for s in scores.values()]
    sharp_norm = [s["sharpness_norm"] for s in scores.values()]
    kp = [s["keypoints"] for s in scores.values()]
    return {"outputs": ["metadata/frame_scores.json"], "n_scored": len(scores),
            "median_sharpness": float(np.median(sharp)) if sharp else 0,
            "median_sharpness_norm": float(np.median(sharp_norm)) if sharp_norm else 0,
            "median_keypoints": float(np.median(kp)) if kp else 0}


def select_best_frames(ctx: Ctx):
    """Quality gate #1 (section 11): sharpness floor, dedup, cap. E201/E202."""
    import imagehash

    scores = json.loads((ctx.job_dir / "metadata" / "frame_scores.json").read_text())
    names = sorted(scores)
    sharp = np.array([scores[n]["sharpness"] for n in names])
    # Section 6: relative percentile floor with an absolute floor. The relative
    # floor is itself capped at LapVar 100: it exists to shed the soft frames of
    # blur-prone video, not to delete 35% of a uniformly sharp capture's
    # coverage (the operator-killed reference capture had median 25 — anything
    # >=100 is unambiguously sharp).
    floor = max(25.0, min(float(np.percentile(sharp, 35)), 100.0))
    ok = [n for n in names if scores[n]["sharpness"] >= floor and scores[n]["clip_hi"] < 0.10]
    blur_reject_pct = 1.0 - len(ok) / max(len(names), 1)
    if blur_reject_pct > 0.70:
        raise StageError("E201", "Your video was too blurry to use. Move slower and keep the "
                         "subject in focus.", dev=f"blur_reject={blur_reject_pct:.0%}, floor={floor:.0f}")

    # pHash dedup, Hamming < 6 (section 6).
    kept, hashes = [], []
    for n in ok:
        h = imagehash.hex_to_hash(scores[n]["phash"])
        if all(h - h2 >= 6 for h2 in hashes):
            kept.append(n)
            hashes.append(h)

    # Cap with uniform temporal thinning.
    cap = ctx.tier["max_frames"]
    if len(kept) > cap:
        idx = np.linspace(0, len(kept) - 1, cap).round().astype(int)
        kept = [kept[i] for i in sorted(set(idx))]

    min_keep = 20 if ctx.input_type == "video" else 12
    if len(kept) < min_keep:
        raise StageError("E202", "Not enough distinct viewpoints. Walk around the subject "
                         "while filming, keeping it centered.",
                         dev=f"kept={len(kept)} after dedup, min={min_keep}")
    if len(kept) < 40:
        ctx.warn("Few usable frames — the model may be incomplete. 60+ sharp, distinct "
                 "viewpoints work best.")
    # ponytail: optical-flow motion analysis (E203 pure-rotation, min-baseline) not
    # implemented; SfM registration gate (E302) catches those captures one stage later.
    coverage_selection = ctx.params.get("coverage_selection", "off")
    if coverage_selection != "off":
        ctx.warn("Coverage-aware frame selection is being recorded but is not active until "
                 "the dense-profile sweep is settled.")

    originals = ctx.d("selected_frames", "originals")
    for n in kept:
        shutil.copy2(ctx.job_dir / "frames" / n, originals / n)
    jwrite(ctx.job_dir / "metadata" / "selection_report.json",
           {"kept": len(kept), "candidates": len(names), "sharpness_floor": floor,
            "blur_reject_pct": blur_reject_pct, "coverage_selection": coverage_selection,
            "frames": kept})
    return {"outputs": ["selected_frames/originals/", "metadata/selection_report.json"],
            "kept": len(kept), "blur_reject_pct": blur_reject_pct,
            "coverage_selection": coverage_selection}


def normalize_images(ctx: Ctx):
    from PIL import Image

    originals = ctx.job_dir / "selected_frames" / "originals"
    norm = ctx.d("selected_frames", "normalized")
    geometry_native = ctx.d("selected_frames", "stage2_geometry_native")
    held_out = set()
    if ctx.params.get("stage2_execute"):
        manifest = ctx.job_dir / "stage2" / "runs" / ctx.params["stage2_run_id"] / "manifest.json"
        held_out = set(json.loads(manifest.read_text()).get("held_out_frames", []))
    res = ctx.tier["work_res"]
    for f in _image_files(originals):
        if f.name in held_out:
            continue
        img = Image.open(f)
        scale = res / max(img.size)
        if scale < 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        if f.suffix.lower() == ".png":
            img.save(norm / f.name, format="PNG", compress_level=3)
        else:
            img.save(norm / f.name, quality=95)
        if ctx.params.get("stage2_execute"):
            shutil.copy2(f, geometry_native / f.name)

    # Best-effort EXIF intrinsics prior (section 2 stage 11).
    prior = {}
    try:
        if ctx.input_type == "photos":
            src = json.loads((ctx.job_dir / "metadata" / "validation.json").read_text())["photos"][0]
            exif = Image.open(src).getexif()
            prior = {"focal_length_mm": float(exif.get(37386) or 0) or None,
                     "camera_model": str(exif.get(272) or "") or None}
    except Exception:
        pass
    jwrite(ctx.job_dir / "metadata" / "cameras_prior.json", prior)
    outputs = ["selected_frames/normalized/", "metadata/cameras_prior.json"]
    if ctx.params.get("stage2_execute"):
        outputs.append("selected_frames/stage2_geometry_native/")
    return {"outputs": outputs, "n_normalized": len(_image_files(norm)),
            "held_out_excluded": len(held_out),
            "native_geometry_frames": len(_image_files(geometry_native)) if ctx.params.get("stage2_execute") else 0}


# --------------------------------------------------------------------------- #
# Phase B — Sparse reconstruction (section 2, stages 14-19)
# --------------------------------------------------------------------------- #

def _count_registered(model_dir: Path, ctx: Ctx) -> tuple:
    """Convert a COLMAP model to TXT and count registered images / 3D points."""
    txt = model_dir.parent / f"{model_dir.name}_txt"
    txt.mkdir(exist_ok=True)
    sh(ctx, "RunSfM", f'colmap model_converter --input_path "{model_dir}" '
                      f'--output_path "{txt}" --output_type TXT')
    img_lines = [l for l in (txt / "images.txt").read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    pts = [l for l in (txt / "points3D.txt").read_text().splitlines()
           if l.strip() and not l.startswith("#")]
    return len(img_lines) // 2, len(pts)


def run_sfm(ctx: Ctx):
    sfm = ctx.d("sfm")
    norm = ctx.job_dir / "selected_frames" / "normalized"
    n_images = len(_image_files(norm))
    db = sfm / "database.db"
    single_cam = 1 if ctx.input_type == "video" else 0

    # No Sift*.max_image_size/use_gpu flags: frames are pre-resized to work_res and
    # GPU is COLMAP's default; the flag names also changed across COLMAP 3.12.
    sh(ctx, "RunSfM",
       f'colmap feature_extractor --database_path "{db}" --image_path "{norm}" '
       f'--ImageReader.camera_model OPENCV --ImageReader.single_camera {single_cam}')

    if ctx.input_type == "video":
        # ponytail: vocab-tree loop closure skipped (needs a downloaded tree); sequential
        # overlap 10 is the spec's base matcher for video.
        sh(ctx, "RunSfM", f'colmap sequential_matcher --database_path "{db}" '
                          f'--SequentialMatching.overlap 10')
    else:
        sh(ctx, "RunSfM", f'colmap exhaustive_matcher --database_path "{db}"')

    sparse = sfm / "sparse"
    sparse.mkdir(exist_ok=True)
    # Spec's GLOMAP-with-incremental-fallback: GLOMAP isn't in the image, so the
    # sanctioned fallback (colmap incremental mapper) is the MVP path.
    sh(ctx, "RunSfM", f'colmap mapper --database_path "{db}" --image_path "{norm}" '
                      f'--output_path "{sparse}"')

    models = [d for d in sparse.iterdir() if d.is_dir() and not d.name.endswith("_txt")]
    if not models:
        raise StageError("E301", "We couldn't connect your photos into one scene. Ensure each "
                         "shot overlaps the previous by ~60%.", dev="mapper produced no model")
    counts = {m: _count_registered(m, ctx) for m in models}
    best = max(counts, key=lambda m: counts[m][0])
    if best.name != "0":
        shutil.rmtree(sparse / "0", ignore_errors=True)
        shutil.copytree(best, sparse / "0")
    registered, n_points = counts[best]
    rate = registered / max(n_images, 1)
    # How much of the *registered* capture the chosen model actually holds —
    # a 55/45 split scores the same registration rate as a clean single model
    # but reconstructs barely half the object (audit Phase 0.5, record-only).
    registered_all = sum(c[0] for c in counts.values())
    chosen_share = registered / max(registered_all, 1)
    if len(models) > 1:
        ctx.warn("Your capture split into disconnected pieces; we reconstructed the largest one.")
    if chosen_share < 0.75:
        ctx.warn("The largest camera group covers only part of the capture; add more overlap "
                 "around the missing side.")
    if rate < 0.40:
        raise StageError("E302", "We couldn't determine camera positions for most of your "
                         "images. Move *around* the subject (don't just pan) with plenty of "
                         "overlap between shots.",
                         dev=f"registered {registered}/{n_images} ({rate:.0%})")
    if rate < 0.70:
        ctx.warn("Some images couldn't be matched into the scene; parts of the object may be "
                 "missing or soft.")
    return {"outputs": ["sfm/"], "registration_rate": rate, "registered": registered,
            "n_images": n_images, "n_models": len(models),
            "chosen_model_share": round(chosen_share, 4), "sparse_points": n_points}


def run_bundle_adjustment(ctx: Ctx):
    model = ctx.job_dir / "sfm" / "sparse" / "0"
    sh(ctx, "RunBundleAdjustment",
       f'colmap bundle_adjuster --input_path "{model}" --output_path "{model}"')
    out = subprocess.run(f'colmap model_analyzer --path "{model}"',
                         shell=True, capture_output=True, text=True)
    text = out.stdout + out.stderr
    m = re.search(r"reprojection error[:\s]+([\d.]+)", text, re.I)
    err = float(m.group(1)) if m else None
    (ctx.d("logs") / "RunBundleAdjustment.log").open("a").write(text)
    if err is not None and err > 4.0:
        raise StageError("E303", "Camera alignment wasn't precise enough for a quality model.",
                         dev=f"mean reprojection error {err:.2f}px")
    if err is not None and err > 1.5:
        ctx.warn("Camera alignment is imprecise; the model may look soft in places.")
    jwrite(ctx.job_dir / "metadata" / "ba_report.json", {"mean_reprojection_error_px": err})
    return {"outputs": ["sfm/sparse/0/", "metadata/ba_report.json"],
            "mean_reprojection_error_px": err}


def generate_sparse_cloud(ctx: Ctx):
    """Quality gate #2 (section 11): sparse density is the definitive capture verdict."""
    model = ctx.job_dir / "sfm" / "sparse" / "0"
    out = ctx.d("sparse") / "sparse.ply"
    sh(ctx, "GenerateSparseCloud",
       f'colmap model_converter --input_path "{model}" --output_path "{out}" --output_type PLY')
    n_points = ctx.metrics["RunSfM"]["sparse_points"]
    if n_points < 1000:
        raise StageError("E304", "The subject didn't have enough surface detail to reconstruct. "
                         "Matte, textured objects scan best; avoid glass, mirrors, and plain "
                         "surfaces.", dev=f"sparse points={n_points}")
    if n_points < 10_000:
        ctx.warn("Low surface detail — geometry may be rough.")
    jwrite(ctx.job_dir / "metadata" / "sparse_stats.json", {"points": n_points})
    return {"outputs": ["sparse/sparse.ply", "metadata/sparse_stats.json"], "points": n_points}


# --------------------------------------------------------------------------- #
# Phase C — Dense reconstruction (section 2, stages 20-22)
# --------------------------------------------------------------------------- #

def _read_colmap_dense_array(path: Path):
    """COLMAP dense arrays: ascii width&height&channels& header + float32 data."""
    with Path(path).open("rb") as f:
        header, ampersands = b"", 0
        while ampersands < 3:
            c = f.read(1)
            if not c:
                raise ValueError("truncated COLMAP dense-array header")
            header += c
            ampersands += c == b"&"
        width, height, channels = [int(v) for v in header.decode("ascii").split("&")[:3]]
        data = np.fromfile(f, dtype=np.float32)
    expected = width * height * channels
    if data.size < expected:
        raise ValueError(f"truncated COLMAP dense-array payload ({data.size}/{expected})")
    arr = data[:expected].reshape((width, height, channels), order="F")
    return np.transpose(arr, (1, 0, 2)).squeeze()


def _depth_map_stats(path: Path) -> dict:
    depth = _read_colmap_dense_array(path)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    depth = np.asarray(depth, dtype=np.float32).ravel()
    finite = np.isfinite(depth)
    valid = finite & (depth > 0)
    valid_ratio = float(valid.mean()) if depth.size else 0.0
    out = {"file": Path(path).name, "valid_pixel_ratio": valid_ratio}
    if valid.sum() < 16:
        return {**out, "depth_range_ratio": 0.0, "degenerate": True}
    vals = depth[valid]
    if len(vals) > 200_000:
        vals = vals[:: max(1, len(vals) // 200_000)]
    p05, p50, p95 = np.quantile(vals, [0.05, 0.50, 0.95])
    depth_range = float(p95 - p05)
    range_ratio = depth_range / max(abs(float(p50)), 1e-6)
    degenerate = valid_ratio < 0.01 or depth_range <= 1e-6 or range_ratio < 1e-5
    return {**out, "depth_p50": float(p50), "depth_range_ratio": float(range_ratio),
            "degenerate": bool(degenerate)}


def _validate_depth_maps(depth_files, sample_limit=24) -> dict:
    files = sorted(Path(p) for p in depth_files)
    if len(files) > sample_limit:
        idx = np.linspace(0, len(files) - 1, sample_limit, dtype=int)
        files = [files[i] for i in idx]
    stats, errors = [], []
    for p in files:
        try:
            stats.append(_depth_map_stats(p))
        except Exception as e:
            errors.append({"file": p.name, "error": str(e)})
            stats.append({"file": p.name, "valid_pixel_ratio": 0.0,
                          "depth_range_ratio": 0.0, "degenerate": True})
    valid_ratios = [s["valid_pixel_ratio"] for s in stats]
    range_ratios = [s["depth_range_ratio"] for s in stats]
    degenerate = [s for s in stats if s.get("degenerate")]
    return {
        "depth_maps_sampled": len(stats),
        "sampled_valid_depth_maps": len(stats) - len(degenerate),
        "sampled_degenerate_depth_maps": len(degenerate),
        "depth_valid_pixel_ratio_p05": float(np.quantile(valid_ratios, 0.05)) if stats else 0.0,
        "depth_valid_pixel_ratio_p50": float(np.median(valid_ratios)) if stats else 0.0,
        "depth_range_ratio_p50": float(np.median(range_ratios)) if stats else 0.0,
        **({"depth_validation_errors": errors[:5]} if errors else {}),
    }


def run_dense_reconstruction(ctx: Ctx):
    ws = ctx.d("dense") / "workspace"
    norm = ctx.job_dir / "selected_frames" / "normalized"
    model = ctx.job_dir / "sfm" / "sparse" / "0"
    dense_profile_name = ctx.params.get("dense_profile", DEFAULT_DENSE_PROFILE)
    dense_profile = DENSE_PROFILES[dense_profile_name]
    patch_flags = _profile_flags(dense_profile, "patch_match")
    try:
        if ctx.params.get("stage2_execute"):
            _stage2_import_path()
            from stage2.dense_workspace import build_native_workspace
            native = ctx.job_dir / "selected_frames" / "stage2_geometry_native"
            limit = ctx.params.get("stage2_native_max", 2400)
            build_native_workspace(model, native, ws, max_image_size=limit)
            if limit == "native":
                from PIL import Image
                ctx.tier["dense_max"] = max(
                    max(Image.open(path).size) for path in _image_files(ws / "images"))
            else:
                ctx.tier["dense_max"] = int(limit)
        else:
            sh(ctx, "RunDenseReconstruction",
               f'colmap image_undistorter --image_path "{norm}" --input_path "{model}" '
               f'--output_path "{ws}" --output_type COLMAP --max_image_size {ctx.tier["work_res"]}')
        sh_dense_progress(ctx, "RunDenseReconstruction",
           f'colmap patch_match_stereo --workspace_path "{ws}" --workspace_format COLMAP '
           f'--PatchMatchStereo.geom_consistency true '
           f'--PatchMatchStereo.max_image_size {ctx.tier["dense_max"]} {patch_flags}'.strip())
    except RuntimeError as e:
        # E901 ladder: retried once by the runner at halved resolution (section 14).
        raise StageError("E401", "We couldn't build detailed geometry from these images.",
                         dev=str(e)[-2000:], transient=True)
    depth_files = list((ws / "stereo" / "depth_maps").glob("*.bin"))
    n_depth = len(depth_files)
    depth_validation = _validate_depth_maps(depth_files)
    registered = ctx.metrics["RunSfM"]["registered"]
    if depth_validation["sampled_degenerate_depth_maps"] > 0:
        ctx.warn("Some dense depth maps looked degenerate; geometry may be incomplete.")
    if n_depth < registered:
        ctx.warn("Dense reconstruction produced fewer depth maps than registered views; "
                 "some surfaces may be weak.")
    if n_depth < 0.5 * ctx.metrics["RunSfM"]["registered"]:
        raise StageError("E401", "We couldn't build detailed geometry from these images.",
                         dev=f"valid depth maps: {n_depth}")
    return {"outputs": ["dense/workspace/stereo/"], "depth_maps": n_depth,
            "dense_profile": dense_profile_name,
            "native_workspace": bool(ctx.params.get("stage2_execute")),
            "dense_max": ctx.tier["dense_max"],
            "patch_match_flags": dense_profile.get("patch_match", {}),
            "depth_map_rate": round(n_depth / max(registered, 1), 4),
            **depth_validation}


def fuse_depth_maps(ctx: Ctx):
    ws = ctx.job_dir / "dense" / "workspace"
    fused = ctx.job_dir / "dense" / "fused.ply"
    dense_profile_name = ctx.params.get("dense_profile", DEFAULT_DENSE_PROFILE)
    dense_profile = DENSE_PROFILES[dense_profile_name]
    fusion_flags = _profile_flags(dense_profile, "fusion")
    try:
        sh(ctx, "FuseDepthMaps",
           f'colmap stereo_fusion --workspace_path "{ws}" --workspace_format COLMAP '
           f'--input_type geometric --output_path "{fused}" {fusion_flags}'.strip())
    except RuntimeError as e:
        raise StageError("E402", "We couldn't fuse the depth data into a 3D model.",
                         dev=str(e)[-2000:], transient=True)
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(fused))
    n = len(pcd.points)
    jwrite(ctx.job_dir / "dense" / "fusion_stats.json", {"points": n})
    if n < 15_000:
        raise StageError("E402", "This capture didn't have enough detail for a full 3D model.",
                         dev=f"fused points={n}")
    if n < 100_000:
        ctx.warn("This capture produced a preview-quality model. More sharp, overlapping "
                 "views will improve it.")
    return {"outputs": ["dense/fused.ply", "dense/fusion_stats.json"], "points": n,
            "dense_profile": dense_profile_name,
            "fusion_flags": dense_profile.get("fusion", {})}


def _sam2_predictor():
    """Lazy-load the SAM2 image predictor once per job. Returns None if
    unavailable (checkpoint missing, no CUDA, deps not installed) so callers
    fall back to rembg alone -- same optional-enhancement pattern as OpenMVS's
    TextureMesh fallback to vertex colors."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        ckpt = Path(__file__).parent / "checkpoints" / "sam2.1_hiera_tiny.pt"
        if not ckpt.exists():
            return None
        model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(ckpt), device="cuda")
        return SAM2ImagePredictor(model)
    except Exception:
        return None


def _sam2_refine(predictor, img_rgb, rembg_mask, pad=0.06):
    """Box-prompt SAM2 with rembg's own mask bounding box: rembg localizes the
    object roughly, SAM2 tightens the boundary. Measured (2026-07-04, phoenix
    capture): a *fixed* central box alone mis-segments ~1/3 of frames -- the
    object doesn't stay centered through an orbit -- but SAM2 prompted with
    rembg's own bbox got 0.55-0.97 IoU against rembg across all sampled
    frames, with predicted score cleanly tracking quality (the one low-IoU
    frame also scored lowest). Falls back to the raw rembg mask when SAM2's
    refinement isn't confident or diverges wildly in area -- same guard logic
    that caught the fixed-box failure mode in testing.
    """
    ys, xs = np.where(rembg_mask)
    if len(xs) == 0:
        return rembg_mask, None
    h, w = rembg_mask.shape
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0, y1 - y0
    box = np.array([max(0, x0 - pad * bw), max(0, y0 - pad * bh),
                     min(w, x1 + pad * bw), min(h, y1 + pad * bh)])
    import torch
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(img_rgb)
        masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    best_i = int(np.argmax(scores))
    best, score = masks[best_i].astype(bool), float(scores[best_i])
    area_ratio = best.mean() / max(rembg_mask.mean(), 1e-6)
    if score < 0.5 or not (0.3 < area_ratio < 3.0):
        return rembg_mask, score  # low-confidence or wildly-diverged: don't trust it
    return best, score


def generate_masks(ctx: Ctx):
    """Per-frame object masks (section 2 stage 12). rembg (isnet-general-use)
    does the per-frame subject localization the spec's MVP always used; when SAM2 is
    available (checkpoint present, CUDA up) it refines rembg's boundary per
    _sam2_refine, addressing the "blobby rembg masks" complaint the carve
    logic was deliberately never hardened against (see the ponytail comments
    in remove_artifacts/_drop_small_patches) without touching that carve code
    at all -- better masks in, same conservative carving.

    ponytail: runs on the *undistorted* dense-workspace images (after
    RunDenseReconstruction) instead of the spec's post-NormalizeImages slot — the
    undistorted frames share the PINHOLE model the carve projects with, so masks
    align exactly with no mask-undistortion step.
    """
    from PIL import Image
    from rembg import new_session, remove

    ws_images = ctx.job_dir / "dense" / "workspace" / "images"
    pixel_space = "colmap_undistorted"
    # The fast Stage 2 profile branches before COLMAP PatchMatch creates a
    # dense workspace.  Its sparse cameras were solved directly against the
    # normalized frames, so masks generated in that exact pixel space remain
    # aligned without an undistortion warp.
    if not ws_images.is_dir() or not _image_files(ws_images):
        if ctx.params.get("stage2_profile") != "hybrid_fast_hq":
            raise FileNotFoundError(f"mask image workspace missing: {ws_images}")
        ws_images = ctx.job_dir / "selected_frames" / "normalized"
        pixel_space = "sparse_normalized"
    masks = ctx.d("masks")
    # isnet-general-use: markedly cleaner silhouettes than u2net at similar cost
    # (a tighter _mask_carve for free); SAM2 (below) refines whichever rembg
    # model's mask it's given, so the two upgrades stack rather than compete.
    session = new_session("isnet-general-use")
    sam2 = _sam2_predictor()
    areas, sam2_scores = {}, []
    for f in _image_files(ws_images):
        rembg_mask = np.asarray(remove(Image.open(f), session=session, only_mask=True)) > 127
        final_mask = rembg_mask
        if sam2 is not None:
            try:
                img_rgb = np.array(Image.open(f).convert("RGB"))
                final_mask, score = _sam2_refine(sam2, img_rgb, rembg_mask)
                if score is not None:
                    sam2_scores.append(score)
            except Exception as e:
                (ctx.d("logs") / "GenerateMasks.log").open("a").write(
                    f"\nSAM2 refine failed on {f.name}, used rembg mask: {e}\n")
        Image.fromarray((final_mask * 255).astype(np.uint8)).save(masks / f"{f.stem}.png")
        areas[f.stem] = float(final_mask.mean())
    med = float(np.median(list(areas.values()))) if areas else 0.0
    usable = 0.02 < med < 0.95  # spec's subject-not-found bounds
    if not usable:
        ctx.warn("We couldn't clearly separate the object from the background; results "
                 "may include background geometry.")
    mode = "rembg+sam2" if sam2 is not None else "rembg"
    jwrite(masks / "mask_stats.json", {"median_area": med, "usable": usable, "areas": areas,
                                        "mode": mode, "pixel_space": pixel_space})
    result = {"outputs": ["masks/"], "n_masks": len(areas), "median_area": med,
              "usable": usable, "mode": mode, "pixel_space": pixel_space}
    if sam2_scores:
        result["sam2_median_score"] = float(np.median(sam2_scores))
    return result


# --------------------------------------------------------------------------- #
# Phase D — Meshing (section 2 stages 23-29, section 8)
# --------------------------------------------------------------------------- #

def _mask_carve(ctx: Ctx, pcd):
    """Section 8 mask-visibility carving, applied at the cheapest point: drop fused
    points that fall outside the object mask in most views that see them."""
    import pycolmap
    from PIL import Image

    if not ctx.metrics.get("GenerateMasks", {}).get("usable"):
        return pcd, None, {"mask_carve_active": False}
    profile_name = ctx.params.get("sam2_carve_profile", "off")
    profile = SAM2_CARVE_PROFILES[profile_name]
    mask_mode = ctx.metrics.get("GenerateMasks", {}).get("mode")
    active_profile = profile_name
    if profile.get("requires_sam2") and mask_mode != "rembg+sam2":
        # Modal and non-SAM2 local runs stay on the known-conservative carve.
        active_profile = "off"
        profile = SAM2_CARVE_PROFILES["off"]
    rec = pycolmap.Reconstruction(str(ctx.job_dir / "dense" / "workspace" / "sparse"))
    pts = np.asarray(pcd.points)
    seen = np.zeros(len(pts))
    inside = np.zeros(len(pts))
    import cv2
    for img in rec.images.values():
        mpath = ctx.job_dir / "masks" / (Path(img.name).stem + ".png")
        if not mpath.exists():
            continue
        mask = np.asarray(Image.open(mpath).convert("L")) > 127
        h, w = mask.shape
        # Dilate ~2% of frame width: forgives per-frame mask errors on thin parts
        # (tails, perches) so real surface isn't carved away.
        k = max(9, (max(h, w) // profile["dilation_divisor"]) | 1)
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        M = cfw.matrix()  # 3x4 world->cam
        Xc = pts @ M[:, :3].T + M[:, 3]
        z = Xc[:, 2]
        K = rec.cameras[img.camera_id].calibration_matrix()
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
            v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
        inb = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.where(inb)[0]
        seen[idx] += 1
        inside[idx] += mask[v[idx].astype(int), u[idx].astype(int)]
    keep = (seen >= profile["seen_min"]) & (inside >= profile["inside_frac"] * np.maximum(seen, 1))
    frac = float(keep.mean())
    stats = {"mask_carve_active": active_profile != "off",
             "sam2_carve_profile": profile_name,
             "mask_carve_profile_applied": active_profile,
             "mask_backend": mask_mode,
             "mask_carve_seen_min": profile["seen_min"],
             "mask_carve_inside_frac": profile["inside_frac"],
             "mask_carve_dilation_divisor": profile["dilation_divisor"],
             "mask_carve_kept_frac": frac}
    if frac < 0.05:  # over-carve guard (section 5 RemoveArtifacts guard, same idea)
        ctx.warn("Background removal was skipped to avoid deleting the subject.")
        return pcd, None, {**stats, "mask_carve_skipped": "over-carve guard"}
    return pcd.select_by_index(np.where(keep)[0]), frac, stats


def _poisson_depth_for(spacing: float, diag: float, tier_depth: int) -> int:
    """Data-adaptive Poisson depth: pick the octree level whose cell size
    (~diag/2^depth; Poisson cubes the bbox) matches the fused cloud's measured
    point spacing. A flat tier constant blurs resolved detail when cells are
    coarser than the points, and chases per-point MVS noise when finer. Clamped
    to [7, tier+2], hard cap 11 (RAM); degenerate spacing falls back to the tier."""
    if not spacing or spacing <= 0 or not np.isfinite(spacing) or diag <= 0:
        return tier_depth
    depth = int(round(np.log2(diag / spacing)))
    return int(np.clip(depth, 7, min(11, tier_depth + 2)))


def generate_mesh(ctx: Ctx):
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(ctx.job_dir / "dense" / "fused.ply"))
    carve_frac = None
    carve_stats = {}
    try:
        pcd, carve_frac, carve_stats = _mask_carve(ctx, pcd)
    except Exception as e:
        ctx.warn("Object isolation failed; the model may include background geometry.")
        (ctx.d("logs") / "GenerateMesh.log").open("a").write(f"\nmask carve failed: {e}\n")
    if carve_frac:
        # Strays kept by the dilated-mask vote inflate the bounding cube, and
        # Poisson resolution is relative to it — de-stray to keep the octree tight.
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        q = np.asarray(pcd.points)
        lo = np.quantile(q, 0.005, axis=0)
        hi = np.quantile(q, 0.995, axis=0)
        pad = 0.15 * (hi - lo)
        pcd = pcd.crop(o3d.geometry.AxisAlignedBoundingBox(lo - pad, hi + pad))
    if not pcd.has_normals():
        pcd.estimate_normals()
    # Median NN spacing on a 20k sample (same measurement _carve_background_color
    # uses) sizes the Poisson octree to the data instead of a tier constant.
    from scipy.spatial import cKDTree
    pts = np.asarray(pcd.points)
    rng = np.random.default_rng(0)
    sample = pts[rng.choice(len(pts), min(20_000, len(pts)), replace=False)]
    spacing = float(np.median(cKDTree(pts).query(sample, k=2)[0][:, 1]))
    diag = float(np.linalg.norm(pcd.get_max_bound() - pcd.get_min_bound()))
    depth = _poisson_depth_for(spacing, diag, ctx.tier["poisson_depth"])
    if len(pcd.points) > 15_000_000:  # section 8 RAM guard
        depth -= 1
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    dens = np.asarray(dens)
    if not carve_frac:
        # Uncarved (room-y) cloud: trim the Poisson balloon (section 8).
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.07))
    # ponytail: carved clouds skip the trim entirely — Poisson is watertight by
    # construction, the carve + de-stray crop already bound the volume, and any
    # density trim punches holes over bare (glossy/dark) patches where Poisson's
    # bridge is the honest choice. Webbing > swiss cheese.
    # Crop hallucinated surface outside the observed volume.
    aabb = pcd.get_axis_aligned_bounding_box()
    aabb = o3d.geometry.AxisAlignedBoundingBox(
        aabb.get_min_bound() - 0.03 * aabb.get_extent(),
        aabb.get_max_bound() + 0.03 * aabb.get_extent())
    mesh = mesh.crop(aabb)
    if len(mesh.triangles) == 0:
        raise StageError("E403", "Geometry reconstruction failed for this capture.",
                         dev="empty Poisson output")
    out = ctx.d("mesh") / "raw_highpoly.ply"
    o3d.io.write_triangle_mesh(str(out), mesh)
    return {"outputs": ["mesh/raw_highpoly.ply"], "tris": len(mesh.triangles),
            "poisson_depth": depth, "point_spacing_frac": spacing / diag if diag else None,
            "object_point_fraction": carve_frac, **carve_stats}


def clean_mesh(ctx: Ctx):
    import trimesh
    m = trimesh.load(ctx.job_dir / "mesh" / "raw_highpoly.ply", process=False)
    before = len(m.faces)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    m.export(ctx.job_dir / "mesh" / "clean_highpoly.ply")
    mq = _record_mesh_quality(ctx, "CleanMesh", m)
    return {"outputs": ["mesh/clean_highpoly.ply"], "tris": len(m.faces),
            "faces_removed": before - len(m.faces),
            **({"mesh_quality": mq} if mq else {})}


def _carve_fringe_faces(ctx: Ctx, m):
    """Section 8 mask-visibility carving at face level, occlusion-aware: only
    views where a face is the actually-visible surface (ray test) get a vote.
    Background chunks hiding behind/under the object project inside its
    silhouette from most views — but from the few views that truly see them,
    they're outside the mask, and those are now the only votes that count."""
    import open3d as o3d
    import pycolmap
    from PIL import Image
    rec = pycolmap.Reconstruction(str(ctx.job_dir / "dense" / "workspace" / "sparse"))
    cent = m.triangles_center
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),
                                  o3d.utility.Vector3iVector(m.faces))))
    seen = np.zeros(len(cent))
    outside = np.zeros(len(cent))
    for img in rec.images.values():
        mpath = ctx.job_dir / "masks" / (Path(img.name).stem + ".png")
        if not mpath.exists():
            continue
        mask = np.asarray(Image.open(mpath).convert("L")) > 127
        h, w = mask.shape
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        M = cfw.matrix()
        Xc = cent @ M[:, :3].T + M[:, 3]
        z = Xc[:, 2]
        K = rec.cameras[img.camera_id].calibration_matrix()
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
            v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
        inb = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        # Visibility: first ray hit from the camera must be (near) this face.
        C = -M[:, :3].T @ M[:, 3]
        d = cent - C
        dist = np.linalg.norm(d, axis=1)
        rays = o3d.core.Tensor(np.hstack([np.broadcast_to(C, cent.shape),
                                          d / dist[:, None]]).astype(np.float32))
        t_hit = scene.cast_rays(rays)["t_hit"].numpy()
        vis = np.abs(t_hit - dist) < 0.02 * dist + 1e-6
        idx = np.where(inb & vis)[0]
        seen[idx] += 1
        outside[idx] += ~mask[v[idx].astype(int), u[idx].astype(int)]
    # ponytail: conservative on purpose — the aggressive variant (seen>=3, 60%,
    # patch-wise) condemned thin rim faces in scattered micro-patches; MeshFix
    # rebuilt those into distorted geometry with scrambled textures.
    drop = (seen >= 5) & (outside >= 0.75 * seen)
    area = m.area_faces
    if area[drop].sum() > 0.30 * area.sum():
        ctx.warn("Background trimming was skipped to avoid deleting the subject.")
        return m
    m.update_faces(~drop)
    m.remove_unreferenced_vertices()
    return m


def _drop_small_patches(m, drop, max_frac=0.10):
    """Delete only *small* connected patches of condemned faces. Background
    chunks are a few % each; a subject-sized region wrongly condemned (e.g.
    rembg excluding the stand) stays intact."""
    import scipy.sparse as sp
    fa = m.face_adjacency
    both = drop[fa[:, 0]] & drop[fa[:, 1]]
    n = len(m.faces)
    g = sp.coo_matrix((np.ones(int(both.sum())), (fa[both, 0], fa[both, 1])), shape=(n, n))
    ncomp, lab = sp.csgraph.connected_components(g + g.T, directed=False)
    area = m.area_faces
    drop_area = np.bincount(lab, weights=np.where(drop, area, 0.0), minlength=ncomp)
    small_patch = drop_area <= max_frac * area.sum()
    final = drop & small_patch[lab]
    m.update_faces(~final)
    m.remove_unreferenced_vertices()
    return m


def _carve_background_color(ctx: Ctx, m):
    """Color-based background removal: learn the backdrop's color signature from
    pixels *outside* the strict masks (guaranteed background), then condemn faces
    whose observed (fused-cloud) color matches it. Catches background seen
    *through* gaps in the object that every mask-based vote calls 'inside'."""
    import open3d as o3d
    from PIL import Image
    from scipy.spatial import cKDTree

    import cv2
    ws_images = ctx.job_dir / "dense" / "workspace" / "images"
    samples = []
    frames = _image_files(ws_images)
    for f in frames[:: max(1, len(frames) // 15)]:
        mpath = ctx.job_dir / "masks" / (f.stem + ".png")
        if not mpath.exists():
            continue
        img = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32)
        mask = np.asarray(Image.open(mpath).convert("L")) > 127
        # Sample only the ring just outside the silhouette: that's the support
        # surface the object sits on — not the unrelated room behind it.
        k = max(9, (max(mask.shape) // 20) | 1)
        ring = (cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~mask
        bg = img[ring]
        if len(bg):
            samples.append(bg[:: max(1, len(bg) // 4000)])
    if not samples:
        return m
    bg = np.concatenate(samples)
    mu, sigma = np.median(bg, 0), bg.std(0) + 5.0

    pcd = o3d.io.read_point_cloud(str(ctx.job_dir / "dense" / "fused.ply"))
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors) * 255.0
    tree = cKDTree(pts)
    sample = pts[np.random.default_rng(0).choice(len(pts), min(20000, len(pts)), replace=False)]
    spacing = float(np.median(tree.query(sample, k=2)[0][:, 1]))
    dist, idx = tree.query(m.triangles_center, workers=-1)
    z = np.abs(cols[idx] - mu) / sigma
    # Condemn only faces actually observed (near a fused point) whose color sits
    # inside the background distribution on every channel.
    drop = (dist < 4 * spacing) & (z.max(1) < 2.0)
    return _drop_small_patches(m, drop)


def _manifold_base_cap(ctx: Ctx, m, n, d):
    """Optional Phase 2.4 plane cap. The dependency is deliberately optional:
    any import/API/boolean failure falls back to the current cut+MeshFix path."""
    if ctx.params.get("base_cap", "off") != "auto":
        return None, {"base_cap": "off"}
    try:
        import trimesh
        from manifold3d import Manifold, Mesh

        verts = np.asarray(m.vertices, dtype=np.float32)
        faces = np.asarray(m.faces, dtype=np.uint32)
        solid = Manifold(Mesh(vert_properties=verts, tri_verts=faces))
        clipped = solid.trim_by_plane(tuple(np.asarray(n, dtype=float)), float(d))
        mesh = clipped.to_mesh()
        out = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3],
                              np.asarray(mesh.tri_verts), process=False)
        if len(out.faces) == 0 or out.area < 0.50 * m.area:
            raise RuntimeError("manifold cap removed too much surface")
        return out, {"base_cap": "manifold3d", "base_cap_tris": len(out.faces)}
    except Exception as e:
        ctx.warn("Flat base capping was skipped; using the standard repair path.")
        (ctx.d("logs") / "RemoveArtifacts.log").open("a").write(
            f"\nbase cap failed: {e}\n")
        return None, {"base_cap": "fallback", "base_cap_error": str(e)[:200]}


def _cut_support_plane(ctx: Ctx, m):
    """Section 8 background signal #2: RANSAC the dominant plane (table/floor) in
    the full fused cloud and cut everything at/below it. Catches table fragments
    under the object that project inside its silhouette (mask votes can't see
    occlusion, so the fringe carve misses them)."""
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(ctx.job_dir / "dense" / "fused.ply"))
    diag = float(np.linalg.norm(pcd.get_max_bound() - pcd.get_min_bound()))
    plane, inliers = pcd.segment_plane(distance_threshold=0.004 * diag,
                                       ransac_n=3, num_iterations=1000)
    if len(inliers) < 0.10 * len(pcd.points):
        # No dominant support plane in view — previously a silent skip; the STL
        # then keeps its as-scanned base and orientation, which the user should know.
        ctx.warn("No flat support surface was detected; the model's base is left as scanned.")
        return m, False, {"base_cap": "no-plane"}
    n, d = np.array(plane[:3]), plane[3]
    s = m.triangles_center @ n + d
    if np.median(s) < 0:  # orient so the object sits on the positive side
        n, d, s = -n, -d, -s
    # Persist the oriented plane: GenerateExports uses it to put the STL
    # base-down (+Z up) for slicers.
    jwrite(ctx.job_dir / "metadata" / "support_plane.json",
           {"plane": [float(n[0]), float(n[1]), float(n[2]), float(d)],
            "inlier_frac": len(inliers) / len(pcd.points)})
    mdiag = float(np.linalg.norm(m.extents))
    drop = s < 0.005 * mdiag
    area = m.area_faces
    if area[drop].sum() > 0.35 * area.sum():
        ctx.warn("Support-surface removal was skipped to avoid deleting the subject.")
        return m, True, {"base_cap": "over-removal-guard"}
    capped, cap_stats = _manifold_base_cap(ctx, m, n, d)
    if capped is not None:
        return capped, True, cap_stats
    m.update_faces(~drop)
    m.remove_unreferenced_vertices()
    return m, True, cap_stats


def remove_artifacts(ctx: Ctx):
    import trimesh
    m = trimesh.load(ctx.job_dir / "mesh" / "clean_highpoly.ply", process=False)
    # ponytail: face-level mask carve disabled entirely — every variant tried
    # (plain, occlusion-aware, patch-wise, conservative) preceded scrambled
    # textures/distorted geometry after MeshFix, while no-carve runs were clean.
    # Background chunks it targeted need SAM2-quality masks, not more thresholds.
    plane_found = False
    plane_stats = {}
    try:
        m, plane_found, plane_stats = _cut_support_plane(ctx, m)
    except Exception as e:
        (ctx.d("logs") / "RemoveArtifacts.log").open("a").write(f"\nplane cut failed: {e}\n")
    # ponytail: color-based carving disabled — the ring sample includes the
    # object's own shadow, whose colors overlap the object; it punched
    # distributed micro-holes that MeshFix rebuilt into distorted geometry.
    # Revisit only with a proper illumination-invariant background model.
    # Vectorized in place of m.split(): split()/submesh() builds one Trimesh
    # Python object per connected component (plus a fill_holes() call each,
    # under submesh's repair=True default) -- fine for dozens of floaters, but
    # a noisy high-depth Poisson mesh can fragment into hundreds of thousands
    # of tiny islands, and materializing that many mesh objects measured 40GB+
    # RSS and didn't finish in 10+ minutes even with repair=False. Component
    # labels + face masking give the identical kept mesh via array ops only.
    parts = trimesh.graph.connected_components(
        m.face_adjacency, min_len=1, nodes=np.arange(len(m.faces)))
    if len(parts) > 1:
        face_areas = m.area_faces
        areas = np.array([face_areas[idx].sum() for idx in parts])
        # Section 8: keep the largest component + components >2% of its area.
        keep_idx = np.concatenate(
            [idx for idx, a in zip(parts, areas) if a >= 0.02 * areas.max()])
        keep_mask = np.zeros(len(m.faces), dtype=bool)
        keep_mask[keep_idx] = True
        if face_areas[keep_mask].sum() >= 0.60 * m.area:  # over-removal guard (section 5)
            m.update_faces(keep_mask)
            m.remove_unreferenced_vertices()
        else:
            ctx.warn("Background removal was skipped to avoid deleting the subject.")
    # ponytail: mask-visibility carving and support-plane cut (section 8) need the
    # GenerateMasks stage — not in MVP; component analysis covers floaters.
    m.export(ctx.job_dir / "mesh" / "object_highpoly.ply")
    return {"outputs": ["mesh/object_highpoly.ply"], "components": len(parts),
            "tris": len(m.faces), "support_plane_found": plane_found,
            **plane_stats}


def fill_holes(ctx: Ctx):
    import trimesh
    m = trimesh.load(ctx.job_dir / "mesh" / "object_highpoly.ply", process=False)
    n_boundary = len(m.outline().entities) if not m.is_watertight else 0
    trimesh.repair.fill_holes(m)
    if not m.is_watertight:
        # MeshFix closes what trimesh can't: the open base + carve cut-lines
        # (section 8 base-closing, generalized). Guarded against over-repair.
        try:
            import pymeshfix
            mf = pymeshfix.MeshFix(m.vertices.copy(), m.faces.copy())
            mf.repair()
            # pymeshfix is pinned (0.18.1): .points/.faces is its only array API
            m2 = trimesh.Trimesh(mf.points, mf.faces)
            if m2.area >= 0.80 * m.area and len(m2.faces) >= 0.5 * len(m.faces):
                m = m2
            else:
                ctx.warn("Some gaps couldn't be closed without distorting the model.")
        except Exception as e:
            (ctx.d("logs") / "FillHoles.log").open("a").write(f"\nmeshfix failed: {e}\n")
    # surface=smooth: user-declared smooth-material object (leather, plastic).
    # MVS noise on flat panels reads as defects, and no local geometric statistic
    # can tell it from real detail (measured 2026-07-03: shoe and phoenix have
    # near-identical roughness stats) — so the prior comes from the user.
    taubin_iters = 20 if ctx.params.get("surface") == "smooth" else 8
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=taubin_iters)
    trimesh.repair.fix_normals(m)
    m.export(ctx.job_dir / "mesh" / "filled_highpoly.ply")
    jwrite(ctx.job_dir / "mesh" / "repair_report.json",
           {"boundary_loops_before": n_boundary, "watertight_after": bool(m.is_watertight)})
    plane_file = ctx.job_dir / "metadata" / "support_plane.json"
    plane = json.loads(plane_file.read_text())["plane"] if plane_file.exists() else None
    mq = _record_mesh_quality(ctx, "FillHoles", m, plane=plane)
    return {"outputs": ["mesh/filled_highpoly.ply", "mesh/repair_report.json"],
            "watertight": bool(m.is_watertight), "taubin_iters": taubin_iters,
            **({"mesh_quality": mq} if mq else {})}


def _export_tri_target(tm, base: int) -> tuple:
    """Track A: adapt the export budget to how much fine detail the capture
    actually reconstructed, instead of one flat tier constant. Detail measure:
    area-weighted fraction of face-adjacency edges whose dihedral angle exceeds
    8 deg — flat/smooth captures stay at the tier budget, detailed ones scale up
    to 3x, always capped at the source triangle count (decimation never *adds*).
    Quadric decimation already picks *where* to cut well; this only sizes the
    budget it cuts to."""
    ang = tm.face_adjacency_angles
    if len(ang) == 0:
        return base, 0.0
    w = tm.area_faces[tm.face_adjacency].mean(axis=1)
    detail = float(np.average(ang > np.radians(8.0), weights=w))
    target = int(base * (1.0 + 2.0 * detail))
    return min(max(target, base), len(tm.faces)), detail


def _nearest_on_mesh(src_mesh, points):
    """Shared high-poly<->low-poly correspondence: nearest true-surface point on
    src_mesh for each query point. Used by the Track B detail transfer below,
    and built to be reused by the planned xatlas re-bake + normal-map bake
    (design doc section 8) — that bake needs the identical query, per-texel
    instead of per-vertex. Build it once, use it twice."""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(src_mesh))
    res = scene.compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
    return res["points"].numpy().astype(np.float64)


def _mesh_cloud_fidelity(ctx: Ctx, mesh) -> dict:
    """Record-only mesh support metric: how far final export vertices sit from
    the measured fused cloud, normalized by bbox diagonal."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    pcd = o3d.io.read_point_cloud(str(ctx.job_dir / "dense" / "fused.ply"))
    pts = np.asarray(pcd.points)
    verts = np.asarray(mesh.vertices)
    if len(pts) == 0 or len(verts) == 0:
        return {}
    rng = np.random.default_rng(0)
    sample = verts[rng.choice(len(verts), min(50_000, len(verts)), replace=False)]
    dist, _ = cKDTree(pts).query(sample, workers=-1)
    diag = float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound()))
    if diag <= 0:
        return {}
    return {
        "mesh_cloud_fidelity_mean_frac": float(dist.mean() / diag),
        "mesh_cloud_fidelity_p50_frac": float(np.quantile(dist, 0.50) / diag),
        "mesh_cloud_fidelity_p95_frac": float(np.quantile(dist, 0.95) / diag),
    }


# Track B detail source, decided by measurement on both reference jobs
# (2026-07-03): filled_highpoly is a near-no-op — quadric decimation keeps the
# surviving vertices on the source surface (mean err ~1e-8 xdiag), so there is
# nothing to pull them toward. object_highpoly (pre-Taubin) is where the real
# recoverable detail lives: phoenix mean err to the true unsmoothed surface
# halved (1.1e-4 -> 4.5e-5 xdiag), STL gate still passed on both jobs. The
# MeshFix-sealed base that exists only in filled_highpoly gets no valid
# correspondence there and is correctly left untouched by the dist guard.
DETAIL_SOURCE = "object_highpoly.ply"


def _smooth_offsets(s, tris, n_pass=2):
    """Coherence gate for the detail transfer: average the signed offsets over
    the 1-ring a few times before applying them. Real detail is spatially
    correlated across neighboring vertices and survives; per-vertex MVS noise
    is incoherent and cancels toward zero — so only coherent structure
    transfers. This is the geometric half of the detail-vs-noise split; the
    other half (same wavelength, smooth material) is not decidable from the
    mesh at all and comes from params["surface"]."""
    import scipy.sparse as sp
    e = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    n = len(s)
    w = sp.coo_matrix((np.ones(2 * len(e)),
                       (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(w.sum(1)).ravel(), 1.0)
    for _ in range(n_pass):
        s = (w @ s) / deg
    return s


def _transfer_highpoly_detail(mesh, src) -> dict:
    """Track B: displace each export vertex along its own normal to the nearest
    true surface of the high-poly source — recovers real, measured geometry that
    quadric decimation moved off-surface. Photos/colors never enter, so no
    albedo-vs-geometry ambiguity is possible. Topology is untouched, so the STL
    gate's watertight/winding checks are preserved by construction."""
    import open3d as o3d
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.vertex_normals)
    diag = float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound()))
    cap = 0.005 * diag  # bbox-relative, matching _carve_fringe_faces-style thresholds
    delta = _nearest_on_mesh(src, v) - v
    s = np.einsum("ij,ij->i", delta, n)   # signed along-normal offset
    dist = np.linalg.norm(delta, axis=1)
    # Zero (don't clamp) unreliable correspondences: offset beyond cap, or a
    # mostly-tangential nearest point (grazing match at thin parts) — displacing
    # along those invents geometry instead of recovering it.
    s = np.where((np.abs(s) <= cap) & (dist <= 2.0 * cap), s, 0.0)
    s = _smooth_offsets(s, np.asarray(mesh.triangles))
    mesh.vertices = o3d.utility.Vector3dVector(v + s[:, None] * n)
    return {"detail_moved_frac": round(float((s != 0).mean()), 4),
            "detail_mean_offset_frac": float(np.abs(s).mean() / diag),
            "detail_p95_offset_frac": float(np.quantile(np.abs(s), 0.95) / diag)}


def decimate_mesh(ctx: Ctx):
    import open3d as o3d
    import trimesh
    tm = trimesh.load(ctx.job_dir / "mesh" / "filled_highpoly.ply", process=False)
    export_target, detail_frac = _export_tri_target(tm, ctx.tier["export_tris"])
    src = o3d.io.read_triangle_mesh(str(ctx.job_dir / "mesh" / "filled_highpoly.ply"))
    out = {"export_target": export_target, "detail_frac": round(detail_frac, 4)}
    for name, target in (("export", export_target), ("preview", ctx.tier["preview_tris"])):
        mesh = src if len(src.triangles) <= target else src.simplify_quadric_decimation(target)
        if name == "export":
            if ctx.params.get("surface") == "smooth":
                # Smooth-material object: the pre-Taubin "detail" is noise by
                # the user's own declaration — don't transfer it back.
                out["detail_transfer"] = "skipped: surface=smooth"
            else:
                if mesh is src:  # undecimated: copy so preview doesn't inherit displacement
                    mesh = o3d.geometry.TriangleMesh(src)
                detail_src = src if DETAIL_SOURCE == "filled_highpoly.ply" else \
                    o3d.io.read_triangle_mesh(str(ctx.job_dir / "mesh" / DETAIL_SOURCE))
                out.update(_transfer_highpoly_detail(mesh, detail_src))
            try:
                out.update(_mesh_cloud_fidelity(ctx, mesh))
            except Exception as e:
                (ctx.d("logs") / "DecimateMesh.log").open("a").write(
                    f"\nmesh-cloud fidelity metric failed: {e}\n")
        p = ctx.job_dir / "mesh" / f"{name}.ply"
        o3d.io.write_triangle_mesh(str(p), mesh)
        out[name] = len(mesh.triangles)
    mq = _record_mesh_quality(
        ctx, "DecimateMesh",
        trimesh.load(ctx.job_dir / "mesh" / "export.ply", process=False),
        check_self_intersections=True)
    if mq:
        out["mesh_quality"] = mq
    return {"outputs": ["mesh/export.ply", "mesh/preview.ply"], **out}


# --------------------------------------------------------------------------- #
# Phase E — Texturing (section 2 stages 30-32, section 9)
# --------------------------------------------------------------------------- #

def _vertex_color_fallback(ctx: Ctx):
    """Transfer fused-cloud colors to the export mesh (spec's 'we still gave you something')."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree
    pcd = o3d.io.read_point_cloud(str(ctx.job_dir / "dense" / "fused.ply"))
    pts, cols = np.asarray(pcd.points), (np.asarray(pcd.colors) * 255).astype(np.uint8)
    m = trimesh.load(ctx.job_dir / "mesh" / "export.ply", process=False)
    _, idx = cKDTree(pts).query(m.vertices, workers=-1)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=cols[idx])
    m.export(ctx.job_dir / "mesh" / "textured_vertexcolor.ply")
    ctx.texture_mode = "vertex"
    ctx.warn("Photo-projected textures were unavailable for this run; colors were baked "
             "per-vertex instead.")


def _fullres_texture_workspace(ctx: Ctx):
    """Section 9's #1 rule: texture from the original-resolution frames, not the
    work-res SfM copies — poses transfer, resolution doesn't have to. Scales the
    solved intrinsics up to each original's true size, undistorts the originals
    with them, and returns (sparse_dir, images_dir) for TextureMesh. Returns
    None when there's nothing to gain or anything looks off (caller falls back
    to the work-res workspace)."""
    import pycolmap
    from PIL import Image

    originals = ctx.job_dir / "selected_frames" / "originals"
    rec = pycolmap.Reconstruction(str(ctx.job_dir / "sfm" / "sparse" / "0"))
    # fx, fy, cx, cy lead the params for the OPENCV model we solve with; the
    # distortion coefficients (k1 k2 p1 p2) are dimensionless.
    rescaled, gained = {}, False
    for img in rec.images.values():
        src = originals / img.name
        if not src.exists():
            return None
        with Image.open(src) as im:
            ow, oh = im.size
        cam = rec.cameras[img.camera_id]
        prev = rescaled.get(img.camera_id)
        if prev is not None and prev != (ow, oh):
            # one shared camera, mixed original sizes — don't guess
            ctx.warn("Textures were built from reduced-resolution frames (your originals "
                     "had mixed sizes).")
            return None
        if prev is None:
            sx, sy = ow / cam.width, oh / cam.height
            if abs(sx - sy) > 0.01 * max(sx, sy):
                # aspect mismatch — don't guess
                ctx.warn("Textures were built from reduced-resolution frames (your originals "
                         "had mixed aspect ratios).")
                return None
            if sx > 1.01:  # only rescale cameras that actually gain resolution
                p = np.asarray(cam.params, dtype=float).copy()
                p[[0, 2]] *= sx  # fx, cx
                p[[1, 3]] *= sy  # fy, cy (exact even with rounding asymmetry)
                cam.params = p
                cam.width, cam.height = ow, oh
                gained = True
            rescaled[img.camera_id] = (ow, oh)
    if not gained:
        return None  # originals are no bigger than the work-res copies
    full_ws = ctx.job_dir / "dense" / "texws_full"
    shutil.rmtree(full_ws, ignore_errors=True)
    scaled_model = full_ws / "sparse_scaled"
    scaled_model.mkdir(parents=True)
    rec.write(str(scaled_model))
    sh(ctx, "GenerateTextures",
       f'colmap image_undistorter --image_path "{originals}" '
       f'--input_path "{scaled_model}" --output_path "{full_ws}" --output_type COLMAP')
    return full_ws / "sparse", full_ws / "images"


def generate_textures(ctx: Ctx):
    """OpenMVS TextureMesh (Waechter MRF, section 9); vertex-color fallback otherwise."""
    dense = ctx.job_dir / "dense"
    ws = dense / "workspace"
    mesh_file = ctx.job_dir / "mesh" / "export.ply"
    if shutil.which("InterfaceCOLMAP") and shutil.which("TextureMesh") \
            and not Path("/opt/OPENMVS_BUILD_FAILED").exists():
        try:
            # Prefer original-resolution sources (section 9 #1 rule); any failure
            # in that path falls back to the proven work-res dense workspace.
            sparse_src, image_dir, tex_source = ws / "sparse", ws / "images", "workres"
            try:
                full = _fullres_texture_workspace(ctx)
                if full:
                    sparse_src, image_dir, tex_source = full[0], full[1], "fullres"
            except Exception as e:
                (ctx.d("logs") / "GenerateTextures.log").open("a").write(
                    f"\nfull-res texture workspace failed, using work-res: {e}\n")
            # Slim workspace with only sparse/: InterfaceCOLMAP v2.3.0 buffer-overflows
            # reading COLMAP 4.x stereo/ depth maps, which TextureMesh doesn't need.
            texws = dense / "texws"
            shutil.rmtree(texws, ignore_errors=True)
            shutil.copytree(sparse_src, texws / "sparse")
            sh(ctx, "GenerateTextures",
               f'InterfaceCOLMAP -i "{texws}" -o "{dense}/scene.mvs" '
               f'--image-folder "{image_dir}" -w "{dense}"')
            sh(ctx, "GenerateTextures",
               f'TextureMesh "{dense}/scene.mvs" --mesh-file "{mesh_file}" '
               f'--export-type obj -o "{dense}/textured.mvs" -w "{dense}"')
            objs = list(dense.glob("*.obj"))
            if not objs:
                raise RuntimeError("TextureMesh produced no OBJ")
            mesh_dir = ctx.job_dir / "mesh"
            for f in list(dense.glob("textured*")):
                if f.suffix.lower() in (".obj", ".mtl", ".png", ".jpg", ".jpeg"):
                    shutil.move(str(f), mesh_dir / f"textured{f.suffix.lower()}"
                                if f.suffix.lower() in (".obj", ".mtl") else mesh_dir / f.name)
            ctx.texture_mode = "mrf"
            # Record-only coverage telemetry (audit Phase 0.2): the blotchy-patch
            # investigation stalled for lack of exactly these numbers.
            cov = None
            try:
                from mesh_metrics import texture_coverage
                cov = texture_coverage(ctx.job_dir / "mesh" / "textured.obj")
            except Exception as e:
                (ctx.d("logs") / "GenerateTextures.log").open("a").write(
                    f"\ntexture coverage metrics failed: {e}\n")
            return {"outputs": ["mesh/textured.obj"], "mode": "mrf",
                    "texture_source": tex_source,
                    **({"coverage": cov} if cov else {})}
        except Exception as e:
            (ctx.d("logs") / "GenerateTextures.log").open("a").write(f"\nfallback: {e}\n")
    _vertex_color_fallback(ctx)
    return {"outputs": ["mesh/textured_vertexcolor.ply"], "mode": "vertex"}


def generate_texture_atlas(ctx: Ctx):
    """Atlas tiers (section 9). MVP: downscale the TextureMesh atlas; no xatlas re-bake."""
    from PIL import Image
    if ctx.texture_mode != "mrf":
        return {"outputs": [], "skipped": "no MRF texture"}
    tex_dir = ctx.d("textures")
    mesh_dir = ctx.job_dir / "mesh"
    sources = [f for f in mesh_dir.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")]
    if not sources:
        return {"outputs": [], "skipped": "no atlas image found"}
    img = Image.open(sources[0]).convert("RGB")
    tiers = {}
    for name, size in (("atlas_4k", 4096), ("atlas_2k", 2048), ("atlas_1k", 1024)):
        if size > max(img.size):
            continue  # don't fabricate a tier above the source resolution
        s = size / max(img.size)
        t = img if s == 1 else img.resize(
            (round(img.width * s), round(img.height * s)), Image.LANCZOS)
        t.save(tex_dir / f"{name}.png")
        tiers[name] = t.size
    return {"outputs": ["textures/"], "source": sources[0].name,
            "source_size": list(img.size), "tiers": tiers}


# --------------------------------------------------------------------------- #
# Phase F — Outputs (section 2 stages 33-38, section 13)
# --------------------------------------------------------------------------- #

def _load_deliverable_mesh(ctx: Ctx):
    import trimesh
    if ctx.texture_mode == "mrf":
        return trimesh.load(ctx.job_dir / "mesh" / "textured.obj", force="mesh")
    return trimesh.load(ctx.job_dir / "mesh" / "textured_vertexcolor.ply", process=False)


def generate_preview_glb(ctx: Ctx):
    from PIL import Image
    m = _load_deliverable_mesh(ctx)
    # Web tier: 2K atlas (section 13).
    if ctx.texture_mode == "mrf":
        atlas2k = ctx.job_dir / "textures" / "atlas_2k.png"
        if atlas2k.exists() and getattr(m.visual, "material", None) is not None:
            m.visual.material.image = Image.open(atlas2k)
    out = ctx.d("preview") / "model.glb"
    data = m.export(file_type="glb")
    if len(data) > 25 * 2**20 and ctx.texture_mode == "mrf":  # hard cap, section 13
        m.visual.material.image = m.visual.material.image.resize((1024, 1024))
        data = m.export(file_type="glb")
    if len(data) > 25 * 2**20:
        raise StageError("E601", "Preview generation failed — downloads are still available.",
                         dev=f"GLB {len(data)/2**20:.0f}MB exceeds 25MB cap")
    out.write_bytes(data)
    # ponytail: meshopt/KTX2 compression (gltfpack) and thumbnail render skipped — plain
    # GLB previews fine in <model-viewer>; add gltfpack when preview load time matters.
    return {"outputs": ["preview/model.glb"], "glb_mb": round(len(data) / 2**20, 2)}


def render_turntable(ctx: Ctx):
    """Viewer-independent texture proof (spec section 13 thumbnail): flat-shaded
    views sampled from the deliverable's own UVs/texture. macOS Quick Look has
    both dropped and scrambled GLB textures in preview (two false alarms) —
    this PNG ships with the job as ground truth."""
    from render_glb import render_views
    m = _load_deliverable_mesh(ctx)
    out = ctx.d("preview") / "turntable.png"
    render_views(m, out, title=ctx.job_dir.name)
    return {"outputs": ["preview/turntable.png"]}


def _minimal_rotation_to_z(n):
    """4x4 minimal (Rodrigues) rotation taking unit vector n to +Z — minimal so
    no arbitrary twist about Z distorts the axis-aligned footprint."""
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(n, z), float(n @ z)
    s = np.linalg.norm(v)
    T = np.eye(4)
    if s < 1e-12:
        if c < 0:  # antiparallel: flip about x
            T[1, 1] = T[2, 2] = -1.0
        return T
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    T[:3, :3] = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    return T


def _print_transform(ctx: Ctx, m) -> dict:
    """Slicer-ready placement: support-plane normal -> +Z (when RemoveArtifacts
    found one), then apply a known-distance scale or honest unit normalization,
    center in XY, and place the base at z=0. Mutates the mesh and returns the
    coordinate-frame and scale provenance used for the export report."""
    orientation = "as-scanned"
    plane_file = ctx.job_dir / "metadata" / "support_plane.json"
    if plane_file.exists():
        n = np.array(json.loads(plane_file.read_text())["plane"][:3], dtype=float)
        n /= np.linalg.norm(n)
        m.apply_transform(_minimal_rotation_to_z(n))
        orientation = "support-plane"
    record = _stage2_scale_record(ctx.params)
    if record.method.value == "known_dimension":
        target = float(max(m.extents)) * float(record.scale_factor)
        unit, frame = "mm", "OUTPUT_MM"
    else:
        target = 1.0
        unit, frame = "normalized", "OUTPUT_NORMALIZED"
    scale = target / float(max(m.extents))
    m.apply_scale(scale)
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    result = {"orientation": orientation, "scale_factor": scale,
              "scale_method": record.method.value, "output_frame": frame,
              "units": unit, "physical_scale_known": unit == "mm"}
    result["dims_mm" if unit == "mm" else "dims_normalized"] = [
        round(float(x), 4 if unit == "normalized" else 2) for x in m.extents]
    return result


def _printability(m, physical_scale_known: bool = True) -> dict:
    """Slicer-facing verification beyond is_watertight (which misses
    self-intersections and stray shells)."""
    rep = {"watertight": bool(m.is_watertight),
           "winding_consistent": bool(m.is_winding_consistent),
           "components": int(m.body_count)}
    rep["volume_mm3" if physical_scale_known else "volume_normalized3"] = round(float(m.volume), 6)
    if not physical_scale_known:
        rep["disabled_physical_checks"] = ["minimum_wall_mm", "minimum_feature_mm"]
    # ponytail: open3d is_self_intersecting is O(n^2) — only affordable below
    # ~150k tris; larger exports record "unchecked". Upgrade path: BVH pair test.
    if len(m.faces) <= 150_000:
        try:
            import open3d as o3d
            o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),
                                          o3d.utility.Vector3iVector(m.faces))
            rep["self_intersecting"] = bool(o.is_self_intersecting())
        except Exception:
            rep["self_intersecting"] = "unchecked"
    else:
        rep["self_intersecting"] = "unchecked"
    return rep


def _export_stl(ctx: Ctx, exports: Path):
    """STL gate: cleanup + repair ladder (trimesh fill_holes, then the same
    guarded MeshFix pattern as the FillHoles stage) + print normalization.
    Fails closed — returns (None, report) rather than ship a broken STL."""
    import trimesh
    m = trimesh.load(ctx.job_dir / "mesh" / "export.ply", process=False)
    faces_before = len(m.faces)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    degen_removed = faces_before - len(m.faces)
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    if not m.is_watertight:
        try:
            import pymeshfix
            mf = pymeshfix.MeshFix(m.vertices.copy(), m.faces.copy())
            mf.repair()
            m2 = trimesh.Trimesh(mf.points, mf.faces)
            if m2.area >= 0.80 * m.area and len(m2.faces) >= 0.5 * len(m.faces):
                m = m2
        except Exception as e:
            (ctx.d("logs") / "GenerateExports.log").open("a").write(f"\nmeshfix: {e}\n")
    trimesh.repair.fix_normals(m)
    report = {"degenerate_faces_removed": degen_removed}
    if not (m.is_watertight and m.is_winding_consistent):
        report.update({"watertight": bool(m.is_watertight),
                       "winding_consistent": bool(m.is_winding_consistent)})
        return None, report
    report.update(_print_transform(ctx, m))
    report.update(_printability(m, report["physical_scale_known"]))
    # _print_transform puts the base at z=0 in every orientation branch, so the
    # base-planarity band is measured against the z=0 plane here.
    mq = _record_mesh_quality(ctx, "GenerateExports", m, plane=[0.0, 0.0, 1.0, 0.0],
                              check_self_intersections=True)
    if mq:
        report["mesh_quality"] = mq
    filename = "model.stl" if report["physical_scale_known"] else "model_normalized.stl"
    m.export(exports / filename)
    report["stl_file"] = filename
    return m, report


def generate_exports(ctx: Ctx):
    """Per-format fan-out; single-format failure = badge, not job failure (section 13)."""
    import trimesh
    exports = ctx.d("exports")
    status = {}

    try:  # HQ GLB — job fails without any GLB (section 11)
        data = _load_deliverable_mesh(ctx).export(file_type="glb")
        (exports / "model_hq.glb").write_bytes(data)
        status["glb_hq"] = "ok"
    except Exception as e:
        status["glb_hq"] = f"failed: {e}"
        if not (ctx.job_dir / "preview" / "model.glb").exists():
            raise StageError("E601", "Something went wrong preparing your model.",
                             dev=str(e)[-1500:])

    try:  # OBJ package
        zpath = exports / "zips" / "obj_package.zip"
        zpath.parent.mkdir(exist_ok=True)
        if ctx.texture_mode == "mrf":
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                for f in (ctx.job_dir / "mesh").iterdir():
                    if f.name.startswith("textured") and f.suffix.lower() in \
                            (".obj", ".mtl", ".png", ".jpg", ".jpeg"):
                        z.write(f, f.name)
            status["obj"] = "ok"
        else:
            status["obj"] = "unavailable: no photo-projected texture"
    except Exception as e:
        status["obj"] = f"failed: {e}"

    printability = {}
    try:  # STL: repair ladder + print normalization (section 8) — never ship broken
        m, printability = _export_stl(ctx, exports)
        if m is not None:
            status["stl"] = ("ok" if printability.get("physical_scale_known") else
                             "available: normalized scale unknown")
        else:
            status["stl"] = "unavailable: this scan isn't sealed enough for 3D printing (E602)"
    except Exception as e:
        status["stl"] = f"failed: {e}"

    try:  # dense point cloud PLY — the "we still gave you something" artifact
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(str(ctx.job_dir / "dense" / "fused.ply"))
        if len(pcd.points) > 10_000_000:
            pcd = pcd.random_down_sample(10_000_000 / len(pcd.points))
        o3d.io.write_point_cloud(str(exports / "pointcloud.ply"), pcd)
        status["ply"] = "ok"
    except Exception as e:
        status["ply"] = f"failed: {e}"

    # ponytail: FBX/USDZ need Blender-headless / OpenUSD toolchains (section 13) —
    # badge as unavailable; add on first user request, generated from mesh/export.ply.
    status["fbx"] = status["usdz"] = "not implemented in MVP"
    jwrite(exports / "export_manifest.json",
           {**status, "printability": printability})
    for fmt, s in status.items():
        if s != "ok" and "not implemented" not in s:
            ctx.warn(f"{fmt.upper()} export: {s}")
    return {"outputs": ["exports/"], "formats": status, "printability": printability}


def package_results(ctx: Ctx):
    exports = ctx.job_dir / "exports"
    zdir = ctx.d("exports", "zips")
    bundle = zdir / "all_formats.zip"
    checksums = {}
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for f in list(exports.glob("*")) + [ctx.job_dir / "preview" / "model.glb",
                                            ctx.job_dir / "preview" / "turntable.png"]:
            if f.is_file() and f.suffix != ".zip":
                z.write(f, f.name)
                checksums[f.name] = sha256(f.read_bytes()).hexdigest()[:16]
    jwrite(zdir / "manifest.json", {"checksums": checksums})
    return {"outputs": ["exports/zips/"], "bundle_mb": round(bundle.stat().st_size / 2**20, 2)}


# --------------------------------------------------------------------------- #
# Quality report (section 11) — always written, even on failure
# --------------------------------------------------------------------------- #

def _lin(x, lo, hi):
    """Map metric to a [0.5, 1.0] dimension subscore (section 11 clamping)."""
    if x is None:
        return 0.5
    return float(np.clip(0.5 + 0.5 * (x - lo) / (hi - lo), 0.5, 1.0))


def _inv_lin(x, lo, hi):
    """Inverse of _lin: lower metric values score better."""
    if x is None:
        return 0.5
    return float(np.clip(1.0 - 0.5 * (x - lo) / (hi - lo), 0.5, 1.0))


def _badge(score):
    return ("Excellent" if score >= 85 else "Good" if score >= 70
            else "Fair" if score >= 50 else "Poor")


def _score_from_dims(dims):
    return round(100 * float(np.prod([np.clip(v, 0.5, 1.0) for v in dims.values()])))


def _quality_dims_v1(M, texture_mode):
    return {
        "capture": min(_lin(M.get("SelectBestFrames", {}).get("kept"), 20, 60),
                       _lin(M.get("ScoreImages", {}).get("median_sharpness"), 25, 100)),
        "alignment": min(_lin(M.get("RunSfM", {}).get("registration_rate"), 0.40, 0.90),
                         _lin(4.0 - (M.get("RunBundleAdjustment", {})
                                     .get("mean_reprojection_error_px") or 4.0), 0, 2.5)),
        "geometry": _lin(M.get("FuseDepthMaps", {}).get("points"), 15_000, 500_000),
        "texture": {"mrf": 1.0, "vertex": 0.7}.get(texture_mode, 0.5),
    }


def _latest_mesh_quality(M):
    for stage in ("DecimateMesh", "FillHoles", "CleanMesh"):
        mq = M.get(stage, {}).get("mesh_quality")
        if mq:
            return mq
    return {}


def _mesh_integrity_score(M):
    mq = _latest_mesh_quality(M)
    if not mq:
        return 1.0
    score = 1.0
    if not mq.get("watertight", True):
        score = min(score, 0.82)
    if not mq.get("winding_consistent", True):
        score = min(score, 0.85)
    if mq.get("components", 1) > 1:
        score = min(score, _inv_lin(mq.get("components"), 1, 8))
    if mq.get("boundary_edges", 0) > 0:
        score = min(score, _inv_lin(mq.get("boundary_edges"), 0, 500))
    if mq.get("nonmanifold_edges", 0) > 0:
        score = min(score, _inv_lin(mq.get("nonmanifold_edges"), 0, 100))
    if mq.get("degenerate_faces", 0) > 0:
        score = min(score, _inv_lin(mq.get("degenerate_faces"), 0, 1000))
    if mq.get("self_intersecting_pairs", 0) > 0:
        score = min(score, _inv_lin(mq.get("self_intersecting_pairs"), 0, 2000))
    if mq.get("edge_aspect_p95") is not None:
        score = min(score, _inv_lin(mq.get("edge_aspect_p95"), 8, 40))
    if mq.get("min_angle_deg_p05") is not None:
        score = min(score, _lin(mq.get("min_angle_deg_p05"), 1, 12))
    if mq.get("base_planarity_permille_diag") is not None:
        score = min(score, _inv_lin(mq.get("base_planarity_permille_diag"), 0.5, 10))
    return float(np.clip(score, 0.5, 1.0))


def _geometry_dims_v2(M):
    stage2 = M.get("RunStage2Core", {}).get("evaluation", {})
    held_out = stage2.get("held_out", {})
    if held_out:
        ious = [value.get("silhouette_iou") for value in held_out.values()
                if value.get("silhouette_iou") is not None]
        boundaries = [value.get("boundary_distance_px") for value in held_out.values()
                      if value.get("boundary_distance_px") is not None]
        silhouette = _lin(float(np.mean(ious)) if ious else None, 0.55, 0.85)
        boundary = _inv_lin(float(np.mean(boundaries)) if boundaries else None, 2.0, 12.0)
        integrity_data = stage2.get("print_integrity", {})
        integrity = 1.0
        if not integrity_data.get("watertight", False):
            integrity = min(integrity, 0.75)
        if not integrity_data.get("winding_consistent", False):
            integrity = min(integrity, 0.80)
        if integrity_data.get("components", 1) > 1:
            integrity = min(integrity, _inv_lin(integrity_data["components"], 1, 8))
        return {
            "held_out_silhouette": silhouette,
            "held_out_boundary": boundary,
            "mesh_integrity": integrity,
            "geometry": min(silhouette, boundary, integrity),
            "scoring_basis": "stage2_held_out_geometry",
        }
    v1_geom = _lin(M.get("FuseDepthMaps", {}).get("points"), 15_000, 500_000)
    spacing = M.get("GenerateMesh", {}).get("point_spacing_frac")
    point_support = min(v1_geom, _inv_lin(spacing, 0.0015, 0.007)) if spacing else v1_geom
    mesh_integrity = _mesh_integrity_score(M)
    fidelity = _inv_lin(M.get("DecimateMesh", {}).get("mesh_cloud_fidelity_p95_frac"),
                        0.0015, 0.015)
    if M.get("DecimateMesh", {}).get("mesh_cloud_fidelity_p95_frac") is None:
        fidelity = 1.0
    return {
        "point_support": point_support,
        "mesh_integrity": mesh_integrity,
        "mesh_cloud_fidelity": fidelity,
        "geometry": min(point_support, mesh_integrity, fidelity),
    }


def _texture_dim_v2(M, texture_mode):
    mode_score = {"mrf": 1.0, "vertex": 0.7}.get(texture_mode, 0.5)
    coverage = M.get("GenerateTextures", {}).get("coverage", {})
    face_ratio = coverage.get("textured_face_ratio")
    coverage_score = _lin(face_ratio, 0.85, 0.99) if face_ratio is not None else 1.0
    return float(np.clip(mode_score * coverage_score, 0.5, 1.0))


def _quality_dims_v2(M, texture_mode):
    dims = _quality_dims_v1(M, texture_mode)
    geom = _geometry_dims_v2(M)
    dims["geometry"] = geom["geometry"]
    # hybrid_fast_hq is an STL/geometry profile.  Its untextured diagnostic
    # GLB must not be scored as a failed photo-texture stage that never ran.
    dims["texture"] = (1.0 if M.get("RunStage2Core", {}).get("evaluation")
                       else _texture_dim_v2(M, texture_mode))
    return dims, {k: v for k, v in geom.items() if k != "geometry"}


def _attach_stage2_evaluation(ctx: Ctx) -> None:
    stage = ctx.metrics.get("RunStage2Core", {})
    if stage.get("evaluation") or not stage.get("candidate_id"):
        return
    run_id, candidate_id = stage.get("run_id"), stage.get("candidate_id")
    path = ctx.job_dir / "stage2" / "runs" / str(run_id) / "metrics" / f"{candidate_id}.json"
    if path.is_file():
        value = json.loads(path.read_text())
        stage["evaluation"] = value.get("metrics", {})
        stage["evaluation_mode"] = value.get("mode")


def _environment():
    """Runtime provenance: which image/library versions produced this output.
    Unpinned deps changing across image rebuilds made bisecting output
    regressions guesswork once — never again."""
    from importlib.metadata import version
    env = {}
    for pkg in ("numpy", "opencv-python-headless", "open3d", "trimesh", "scipy",
                "pymeshfix", "pycolmap", "rembg", "pillow", "imagehash"):
        try:
            env[pkg] = version(pkg)
        except Exception:
            env[pkg] = None
    try:
        out = subprocess.run("colmap help", shell=True, capture_output=True, text=True)
        env["colmap"] = (out.stdout + out.stderr).strip().splitlines()[0]
    except Exception:
        env["colmap"] = None
    env["texturemesh_available"] = bool(shutil.which("TextureMesh"))
    return env


def generate_quality_report(ctx: Ctx, status: str, error: dict | None):
    M = ctx.metrics
    _attach_stage2_evaluation(ctx)
    dims_v1 = _quality_dims_v1(M, ctx.texture_mode)
    score_v1 = _score_from_dims(dims_v1)
    dims_v2, geometry_detail = _quality_dims_v2(M, ctx.texture_mode)
    score = _score_from_dims(dims_v2)
    badge = _badge(score)
    gpu_stages = {"RunSfM", "RunDenseReconstruction", "FuseDepthMaps"}
    wall_seconds = round(sum(ctx.timings.values()), 1)
    gpu_seconds = sum(v for k, v in ctx.timings.items() if k in gpu_stages)
    stage2_timings = {}
    run_id = M.get("RunStage2Core", {}).get("run_id")
    if run_id:
        steps = ctx.job_dir / "stage2" / "runs" / str(run_id) / "steps"
        for path in steps.glob("*/step.json") if steps.is_dir() else []:
            try:
                stage2_timings[path.parent.name] = float(
                    json.loads(path.read_text()).get("duration_s", 0.0))
            except (OSError, ValueError, TypeError):
                continue
        gpu_seconds += sum(stage2_timings.get(name, 0.0) for name in
                           ("da3_depth", "vggt_envelope", "cumvs_patches",
                            "casdiff_patches"))
    evaluation_seconds = stage2_timings.get("record_only_evaluation", 0.0)
    report = {
        "job_id": ctx.job_dir.name, "status": status, "input_type": ctx.input_type,
        "tier": ctx.params.get("tier", "preview"), "score_version": 3,
        "score": score, "badge": badge, "dimensions": dims_v2,
        "score_v1": score_v1, "badge_v1": _badge(score_v1),
        "dimensions_v1": dims_v1, "dimensions_v2": dims_v2,
        "dimension_details": {"geometry": geometry_detail},
        "stage_status": ctx.stage_status, "timings_s": ctx.timings,
        "metrics": M, "warnings": ctx.warnings, "errors": ctx.errors, "error": error,
        "profiles": _active_profiles(ctx.params),
        "cost": {"wall_seconds": wall_seconds,
                 "customer_path_seconds": round(max(wall_seconds - evaluation_seconds, 0), 1),
                 "record_only_evaluation_seconds": round(evaluation_seconds, 1),
                 "gpu_seconds": round(gpu_seconds, 1),
                 "stage2_step_seconds": stage2_timings},
        "environment": _environment(),
    }
    jwrite(ctx.job_dir / "reports" / "quality.json", report)
    jwrite(ctx.job_dir / "reports" / "quality_user.json",
           {"status": status, "score": score, "badge": badge, "score_version": 3,
            "warnings": ctx.warnings,
            # Surfaced since the vertex-color fallback shipped a 91->64 texture
            # regression that only a human eyeball caught (audit Phase 0.5).
            "texture_mode": ctx.texture_mode,
            "error": (error or {}).get("user_message")})
    jwrite(ctx.job_dir / "reports" / "timing.json", ctx.timings)
    return report


# --------------------------------------------------------------------------- #
# Runner — sequential MVP of the section 5 job graph, boundaries intact
# --------------------------------------------------------------------------- #

STAGES = [
    ("ValidateInput", validate_input),
    ("ExtractVideoFrames", extract_video_frames),   # video only
    ("ScoreImages", score_images),
    ("SelectBestFrames", select_best_frames),
    ("NormalizeImages", normalize_images),
    # GenerateMasks: optional per spec, not in MVP (section 2 stage 12)
    ("RunSfM", run_sfm),
    ("RunBundleAdjustment", run_bundle_adjustment),
    ("GenerateSparseCloud", generate_sparse_cloud),
    # GenerateGaussianSplat: spec says v1.x, don't block MVP (section 10)
    ("RunDenseReconstruction", run_dense_reconstruction),
    ("GenerateMasks", generate_masks),
    ("FuseDepthMaps", fuse_depth_maps),
    ("GenerateMesh", generate_mesh),
    ("CleanMesh", clean_mesh),
    ("RemoveArtifacts", remove_artifacts),
    ("FillHoles", fill_holes),
    ("DecimateMesh", decimate_mesh),
    ("GenerateTextures", generate_textures),
    ("GenerateTextureAtlas", generate_texture_atlas),
    ("GeneratePreviewGLB", generate_preview_glb),
    ("RenderTurntable", render_turntable),
    ("GenerateExports", generate_exports),
    ("PackageResults", package_results),
]


def active_stage_graph(params: dict):
    """Resolve the parent graph before execution so profile timing is honest."""
    if params.get("stage2_execute") and params.get("stage2_profile") == "hybrid_fast_hq":
        sparse_end = next(index for index, item in enumerate(STAGES)
                          if item[0] == "GenerateSparseCloud") + 1
        return [*STAGES[:sparse_end], ("GenerateMasks", generate_masks),
                ("RunStage2Core", run_stage2_core)]
    result = list(STAGES)
    if params.get("stage2_execute"):
        result.append(("RunStage2Core", run_stage2_core))
    return result


def run_stage2_core(ctx: Ctx):
    """Execute the selected leakage-free Stage 2 candidate DAG."""
    _stage2_import_path()
    if ctx.params.get("stage2_profile") == "hybrid_fast_hq":
        from stage2.backends.da3 import DA3Config
        from stage2.backends.vggt_envelope import VGGTEnvelopeConfig
        from stage2.hybrid_stack import HybridStackConfig, run_hybrid_stack

        config = HybridStackConfig(
            da3=DA3Config(
                checkpoint=ctx.params.get("stage2_da3_checkpoint", "depth-anything/DA3-BASE"),
                process_resolution=int(ctx.params.get("stage2_da3_resolution", 504)),
                window_size=int(ctx.params.get("stage2_da3_window", 16)),
                overlap=int(ctx.params.get("stage2_da3_overlap", 4)),
            ),
            use_vggt_envelope=bool(ctx.params.get("stage2_use_vggt_envelope", True)),
            vggt=VGGTEnvelopeConfig(
                checkpoint=ctx.params.get(
                    "stage2_vggt_checkpoint", "facebook/VGGT-1B-Commercial"),
                max_frames=int(ctx.params.get("stage2_vggt_frames", 12)),
                confidence_threshold=float(ctx.params.get(
                    "stage2_vggt_confidence_threshold", 5.0)),
                min_valid_ratio=float(ctx.params.get(
                    "stage2_vggt_min_valid_ratio", 0.015)),
            ),
            target_triangles=int(ctx.params.get("stage2_target_triangles", 500_000)),
            sdf_resolution=int(ctx.params.get("stage2_sdf_resolution", 256)),
            samples_per_observation=int(ctx.params.get("stage2_evidence_per_view", 25_000)),
            maximum_cumvs_patches=int(ctx.params.get("stage2_cumvs_patches", 8)),
            maximum_casdiff_patches=int(ctx.params.get("stage2_casdiff_patches", 4)),
            maximum_patch_views=int(ctx.params.get("stage2_patch_views", 7)),
            minimum_cumvs_crop_pixels=int(ctx.params.get(
                "stage2_cumvs_min_crop", 768)),
            cumvs_executable=ctx.params.get("stage2_cumvs_executable"),
            cumvs_max_image_size=int(ctx.params.get("stage2_cumvs_max_image_size", 2400)),
            casdiff_repository=ctx.params.get("stage2_casdiff_repository"),
            casdiff_checkpoint=ctx.params.get("stage2_casdiff_checkpoint"),
            casdiff_checkpoint_license=ctx.params.get("stage2_casdiff_checkpoint_license"),
            casdiff_python=ctx.params.get("stage2_casdiff_python"),
            gluemap_executable=ctx.params.get("stage2_gluemap_executable"),
            gluemap_config=ctx.params.get("stage2_gluemap_config"),
            gluemap_backbone=ctx.params.get("stage2_gluemap_backbone", "ALIKED_LIGHTGLUE"),
            gluemap_checkpoint_licenses=ctx.params.get("stage2_gluemap_checkpoint_licenses") or {},
        ).validate()
        result = run_hybrid_stack(ctx.job_dir, ctx.params["stage2_run_id"], config,
                                  _stage2_scale_record(ctx.params))
    else:
        from stage2.classical_stack import ClassicalStackConfig, run_classical_stack

        config = ClassicalStackConfig(
            base_triangles=int(ctx.params.get("stage2_base_triangles", 80_000)),
            target_triangles=int(ctx.params.get("stage2_target_triangles", 120_000)),
            evidence_per_view=int(ctx.params.get("stage2_evidence_per_view", 12_000)),
            sdf_resolution=int(ctx.params.get("stage2_sdf_resolution", 256)),
            evaluation_max_size=int(ctx.params.get("stage2_evaluation_max_size", 512)),
            temporal_restore=bool(ctx.params.get("stage2_temporal_restore", False)),
        ).validate()
        result = run_classical_stack(
            ctx.job_dir, ctx.params["stage2_run_id"], config,
            _stage2_scale_record(ctx.params),
            code_paths=ctx.params.get("stage2_code_paths"))
    summary = result["summary"]
    return {"outputs": [f"stage2/runs/{ctx.params['stage2_run_id']}/summary.json"],
            "run_id": result["run_id"], "steps": result["steps"],
            "candidate_id": summary["candidate_id"], "geometry": summary["geometry"],
            "exports": summary["exports"], "held_out_views": summary["held_out_views"]}

# Masks are warn-only per spec (section 5 GenerateMasks): a failure must not kill the job.
NONFATAL = {"GenerateMasks", "GenerateTextureAtlas", "GeneratePreviewGLB", "RenderTurntable"}


def _degrade(ctx: Ctx, stage: str):
    """Section 14 degradation ladder — there is no bigger instance, only smaller settings."""
    if stage in ("RunDenseReconstruction", "FuseDepthMaps"):
        ctx.tier["dense_max"] = max(ctx.tier["dense_max"] // 2, 500)
        print(f"    degrading: dense resolution -> {ctx.tier['dense_max']}px")
    elif stage == "GenerateMesh":
        ctx.tier["poisson_depth"] = max(ctx.tier["poisson_depth"] - 1, 7)


def run_job(job_dir, params: dict, checkpoint=None) -> dict:
    """checkpoint: called after each stage's manifest write (e.g. Modal volume
    commit) so a preempted container resumes at the right stage."""
    ctx = Ctx(job_dir, params)
    manifests = ctx.d("metadata", "manifests")
    done_pct, status, error = 0.0, "complete", None
    dirty = False  # once any stage re-runs, downstream caches are stale
    t_job = time.time()

    # hybrid_fast_hq deliberately omits the parent PatchMatch/Poisson/export
    # chain: Stage 2 owns the final conforming surface and exports.
    active_stages = active_stage_graph(ctx.params)

    for name, fn in active_stages:
        if name == "ExtractVideoFrames" and ctx.input_type != "video":
            ctx.stage_status[name] = "skipped"
            continue

        # Manifest-based resume (section 4 / M1): skip stages whose outputs survive
        # — unless an upstream stage re-ran this run (its outputs supersede the cache).
        mpath = manifests / f"{name}.json"
        if mpath.exists() and not dirty:
            man = json.loads(mpath.read_text())
            if all((ctx.job_dir / o).exists() for o in man.get("outputs", [])):
                ctx.stage_status[name] = "cached"
                ctx.metrics[name] = man.get("metrics", {})
                # A resume is not a new zero-cost benchmark.  Preserve the
                # original stage duration so regenerated reports retain honest
                # video-to-model timing from the producing run.
                ctx.timings[name] = float(man.get("duration_s", 0.0))
                if name == "ValidateInput":
                    ctx.input_type = ctx.metrics[name].get("input_type")
                    v = json.loads((ctx.job_dir / "metadata" / "validation.json").read_text())
                    ctx.video_path = Path(v["video"]) if v.get("video") else None
                if name == "GenerateTextures":
                    ctx.texture_mode = ctx.metrics[name].get("mode")
                if name == "SelectBestFrames":
                    _bootstrap_stage2(ctx)
                done_pct += PROGRESS.get(name, 0)
                print(f"[{done_pct:5.1f}%] {name}: cached, skipping")
                continue

        print(f"[{done_pct:5.1f}%] {name} — {USER_LABELS.get(name, name)} ...")
        ctx.done_pct = done_pct
        t0, attempt, max_attempts = time.time(), 0, 2
        while True:
            try:
                result = fn(ctx) or {}
                break
            except StageError as e:
                attempt += 1
                if e.transient and attempt < max_attempts:
                    print(f"    transient failure ({e.code}), retrying with reduced settings")
                    _degrade(ctx, name)
                    continue
                result = e
                break
            except Exception as e:
                result = StageError("E999", "Something went wrong processing your capture.",
                                    dev=traceback.format_exc()[-3000:])
                (ctx.d("logs") / f"{name}.log").open("a").write(f"\n{result.dev}\n")
                break

        ctx.timings[name] = round(time.time() - t0, 1)

        if isinstance(result, StageError):
            ctx.errors.append({"stage": name, "code": result.code,
                               "user_message": result.user_message, "dev": result.dev})
            if name in NONFATAL:
                ctx.stage_status[name] = "failed_nonfatal"
                ctx.warn(result.user_message)
                print(f"    non-fatal failure in {name}: {result.code}")
                continue
            ctx.stage_status[name] = "failed"
            status, error = "failed", {"stage": name, "code": result.code,
                                       "user_message": result.user_message}
            print(f"    FAILED {name} [{result.code}]: {result.user_message}")
            break

        ctx.stage_status[name] = "succeeded"
        dirty = True
        ctx.metrics[name] = {k: v for k, v in result.items() if k != "outputs"}
        jwrite(mpath, {"stage": name, "status": "succeeded", "outputs": result.get("outputs", []),
                       "metrics": ctx.metrics[name], "duration_s": ctx.timings[name]})
        if name == "SelectBestFrames":
            _bootstrap_stage2(ctx)
        if checkpoint:
            try:
                checkpoint()
            except Exception:
                pass
        done_pct += PROGRESS.get(name, 0)
        brief = {k: v for k, v in ctx.metrics[name].items() if not isinstance(v, (dict, list))}
        print(f"[{done_pct:5.1f}%] {name}: done in {ctx.timings[name]}s {brief}")

    if status == "complete" and ctx.warnings:
        status = "complete_with_warnings"
    report = generate_quality_report(ctx, status, error)
    jwrite(ctx.job_dir / "reports" / "job.json",
           {"status": status, "error": error, "total_wall_s": round(time.time() - t_job, 1)})
    print(f"[100.0%] job {ctx.job_dir.name}: {status} — score {report['score']} ({report['badge']})")
    return report


if __name__ == "__main__":
    # Local dev runner (needs colmap/ffmpeg + python deps installed locally).
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--tier", default="preview", choices=list(TIERS))
    ap.add_argument("--surface", default="auto", choices=["auto", "smooth", "detailed"],
                    help="smooth: heavy Taubin + no detail transfer (leather/plastic); "
                         "detailed/auto: current behavior")
    ap.add_argument("--target-size-mm", type=float, default=100.0,
                    help="deprecated: physical scale now requires Stage 2 picked points")
    ap.add_argument("--dense-profile", default=DEFAULT_DENSE_PROFILE,
                    choices=list(DENSE_PROFILES),
                    help="Phase 2 dense reconstruction experiment profile")
    ap.add_argument("--sam2-carve-profile", default="off", choices=list(SAM2_CARVE_PROFILES),
                    help="Phase 2 SAM2 carve experiment profile")
    ap.add_argument("--base-cap", default="off", choices=sorted(BASE_CAP_MODES),
                    help="Phase 2 flat-base cap experiment")
    ap.add_argument("--coverage-selection", default="off", choices=sorted(COVERAGE_SELECTION_MODES),
                    help="Phase 2 coverage-aware selection experiment")
    ap.add_argument("--stage2-lossless-frames", action="store_true",
                    help="opt-in Stage 2 geometry path: decode video candidates as PNG")
    ap.add_argument("--stage2-run-id", default="", help="bootstrap an isolated Stage 2 run")
    ap.add_argument("--stage2-profile", default="baseline")
    ap.add_argument("--stage2-execute", action="store_true",
                    help="run the wired classical Stage 2 candidate DAG")
    ap.add_argument("--stage2-native-max", default="2400",
                    help="native dense-workspace limit in pixels, or 'native'")
    ap.add_argument("--stage2-base-triangles", type=int, default=80_000)
    ap.add_argument("--stage2-target-triangles", type=int, default=120_000)
    ap.add_argument("--stage2-evidence-per-view", type=int, default=12_000)
    ap.add_argument("--stage2-sdf-resolution", type=int, default=256)
    ap.add_argument("--stage2-evaluation-max-size", type=int, default=512)
    ap.add_argument("--stage2-known-distance-mm", type=float)
    ap.add_argument("--stage2-scale-point-a", help="picked mesh point x,y,z")
    ap.add_argument("--stage2-scale-point-b", help="picked mesh point x,y,z")
    ap.add_argument("--stage2-scale-uncertainty-mm", type=float)
    a = ap.parse_args()
    if a.stage2_execute and not a.stage2_run_id:
        a.stage2_run_id = "stage2-core"
    if a.stage2_native_max != "native":
        a.stage2_native_max = int(a.stage2_native_max)
    jd = Path(a.job_dir)
    (jd / "raw").mkdir(parents=True, exist_ok=True)
    src = Path(a.input)
    shutil.copy2(src, jd / "raw" / src.name)
    run_job(jd, {"tier": a.tier, "surface": a.surface, "target_size_mm": a.target_size_mm,
                 "dense_profile": a.dense_profile,
                 "sam2_carve_profile": a.sam2_carve_profile,
                 "base_cap": a.base_cap,
                 "coverage_selection": a.coverage_selection,
                 "stage2_lossless_frames": a.stage2_lossless_frames,
                 "stage2_run_id": a.stage2_run_id, "stage2_profile": a.stage2_profile,
                 "stage2_execute": a.stage2_execute, "stage2_native_max": a.stage2_native_max,
                 "stage2_base_triangles": a.stage2_base_triangles,
                 "stage2_target_triangles": a.stage2_target_triangles,
                 "stage2_evidence_per_view": a.stage2_evidence_per_view,
                 "stage2_sdf_resolution": a.stage2_sdf_resolution,
                 "stage2_evaluation_max_size": a.stage2_evaluation_max_size,
                 "stage2_known_distance_mm": a.stage2_known_distance_mm,
                 "stage2_scale_point_a": a.stage2_scale_point_a,
                 "stage2_scale_point_b": a.stage2_scale_point_b,
                 "stage2_scale_uncertainty_mm": a.stage2_scale_uncertainty_mm})
